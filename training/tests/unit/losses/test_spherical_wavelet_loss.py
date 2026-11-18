# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import copy
import math
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import DictConfig
from omegaconf import OmegaConf
from pydantic import TypeAdapter
from pydantic import ValidationError
from pytest_mock import MockerFixture

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.layers.spherical_wavelets import ComplexDirectionalSphericalWaveletTransform
from anemoi.models.utils.compile import mark_for_compilation
from anemoi.training.losses import SphericalWaveletAMSELoss
from anemoi.training.losses import SphericalWaveletJointEnergyScore
from anemoi.training.losses import SphericalWaveletPerScaleEnergyScore
from anemoi.training.losses import get_loss_function
from anemoi.training.losses.base import BaseLoss
from anemoi.training.schemas.training import LossSchemas
from anemoi.training.utils.index_space import IndexSpace

LOSSES = (SphericalWaveletAMSELoss, SphericalWaveletJointEnergyScore, SphericalWaveletPerScaleEnergyScore)
GRID_OPTIONS = {"nlat": 16, "truncation": 7, "scale_weights": [0.0, 1.0, 1.0, 1.0]}


def reference_amse(loss: SphericalWaveletAMSELoss, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Explicit orientation maps and a separate second-longitude synthesis, without a notebook."""

    def maps(fields: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = loss.sht(fields)
        bands = coefficients.unsqueeze(-3) * loss.kernels[..., None]
        scalar = loss.inverse(bands * loss.eta[0, :, None])
        a = bands * loss.eta[1, :, None] * loss.spin_normalisation[:, None]
        gradients = loss.gradient(torch.stack((a, a * (1j * loss.orders)), dim=-3))
        inverses = loss.inverse(
            torch.stack((a * (-loss.ell * (loss.ell + 1))[:, None], a * (-loss.orders.square())), dim=-3),
        )
        spin = torch.complex(
            inverses[..., 0, :]
            + 2 * loss.cot_theta * gradients[..., 0, 1, :]
            - 2 * inverses[..., 1, :] / loss.sin_theta.square(),
            2 * gradients[..., 1, 1, :] / loss.sin_theta + 2 * loss.cot_theta * gradients[..., 0, 0, :],
        )
        orientations = torch.stack(
            [
                (scalar + complex(math.cos(2 * angle), math.sin(2 * angle)) * spin) / math.sqrt(2 * math.pi)
                for angle in (2 * math.pi * o / 5 for o in range(5))
            ],
            dim=-2,
        )
        return orientations, loss.inverse(coefficients * loss.phi[:, None])

    p, lp = maps(prediction)
    with torch.no_grad():
        t, lt = maps(target)
    prediction_power, target_power = ((x.abs().square() * loss.area).sum(-1) for x in (p, t))
    cross_power = ((p * t.conj()).real * loss.area).sum(-1)
    a, b = (x + loss.eps for x in (prediction_power, target_power))
    a, b = a.sqrt(), b.sqrt()
    bands = (a - b).square() + 2 * torch.maximum(prediction_power, target_power) * (
        1 - cross_power / (a * b + loss.eps)
    )
    return (bands * loss.weights[:, None]).sum((-2, -1)) * (2 * math.pi / 5) + loss.lowpass_weight * (
        (lp - lt).square() * loss.area
    ).sum(-1)


@pytest.mark.parametrize(("nlat", "truncation", "j_min"), [(32, 15, 0), (32, 15, 1), (32, 15, 4), (192, 95, 4)])
def test_amse_values_and_gradients_against_explicit_maps(nlat: int, truncation: int, j_min: int) -> None:
    weights = [0.0] * j_min + [1.0] * (math.ceil(math.log2(truncation)) + 1 - j_min)
    loss = SphericalWaveletAMSELoss(nlat=nlat, truncation=truncation, scale_weights=weights)
    pred = torch.randn(1, 2, 1, loss.n_grid_points, 2, requires_grad=True)
    target = torch.randn_like(pred, requires_grad=True)
    actual = loss(pred, target, squash=False)
    expected = reference_amse(loss, pred.squeeze(2).movedim(-1, -2), target.detach().squeeze(2).movedim(-1, -2))
    expected = expected.sum(1).mean(0)
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-7)
    actual_gradient = torch.autograd.grad(actual.mean(), pred)[0]
    expected_gradient = torch.autograd.grad(expected.mean(), pred)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-4, atol=2e-7)
    assert target.grad is None


@pytest.mark.parametrize("lowpass_weight", [0.0, 0.5, 1.0, 2.0])
def test_constant_offset_is_lowpass_mse(lowpass_weight: float) -> None:
    loss = SphericalWaveletAMSELoss(**GRID_OPTIONS, lowpass_weight=lowpass_weight)
    target = torch.zeros(1, 1, 1, loss.n_grid_points, 1)
    pred = (target + 2).requires_grad_()
    value = loss(pred, target)
    expected = torch.tensor(4.0 * lowpass_weight)
    torch.testing.assert_close(value, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(torch.autograd.grad(value, pred)[0].sum(), expected, rtol=1e-5, atol=1e-6)


def _band_limited_fields(loss: SphericalWaveletAMSELoss, shape: tuple[int, ...], seed: int) -> torch.Tensor:
    """Random fields ``[*shape, grid]`` that the loss's truncation keeps whole, so the frame loses nothing."""
    generator = torch.Generator().manual_seed(seed)
    size = loss.truncation + 1
    coefficients = torch.randn(*shape, size, size, dtype=torch.complex64, generator=generator).tril()
    coefficients[..., 0] = coefficients[..., 0].real
    return loss.inverse(coefficients)


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
def test_a_rescaled_target_is_a_pure_amplitude_error(scale: float) -> None:
    """With target = c * prediction (c > 0) every orientation map is perfectly coherent: only the amplitude is wrong.

    With all weights 1 the tight frame then gives (1 - c)^2 times the power of the retained field.
    """
    options = {"nlat": 32, "truncation": 15, "scale_weights": [1.0] * 5}
    loss = SphericalWaveletAMSELoss(**options)
    fields = _band_limited_fields(loss, (1, 1, 1), seed=3)
    pred = fields.reshape(1, 1, 1, -1, 1)
    value = loss(pred, scale * pred)
    expected = (1 - scale) ** 2 * (fields.square() * loss.area).sum()
    torch.testing.assert_close(value, expected, rtol=1e-4, atol=5e-6)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_amse_is_never_below_the_mse_of_the_retained_fields(seed: int) -> None:
    """The max in the coherence term is at least the product of the amplitudes, so AMSE bounds the frame's MSE."""
    loss = SphericalWaveletAMSELoss(nlat=32, truncation=15, scale_weights=[1.0] * 5)
    pred = _band_limited_fields(loss, (1, 1, 1), seed=seed).reshape(1, 1, 1, -1, 1)
    target = 3 * _band_limited_fields(loss, (1, 1, 1), seed=seed + 10).reshape(1, 1, 1, -1, 1)
    amse = loss(pred, target)
    mse = ((pred - target).square().reshape(-1) * loss.area).sum()
    assert amse >= mse * (1 - 1e-4)
    assert amse > 1.1 * mse  # Unequal powers in every band make the bound strict.


@pytest.mark.parametrize("loss_class", LOSSES)
@pytest.mark.parametrize(
    "options",
    [{"checkpoint_scales": True}, {"checkpoint_scales": True, "variables_per_checkpoint": 1}],
)
def test_checkpointing_scales_gives_the_same_values_and_gradients(loss_class: type[BaseLoss], options: dict) -> None:
    grid = {**GRID_OPTIONS, "scale_weights": [0.0, 1.0, 0.0, 2.0]}
    eager, checkpointed = loss_class(**grid), loss_class(**grid, **options)
    members = 1 if loss_class is SphericalWaveletAMSELoss else 3
    generator = torch.Generator().manual_seed(11)
    pred = torch.randn(1, 2, members, eager.n_grid_points, 2, generator=generator, requires_grad=True)
    target = torch.randn(1, 2, 1, eager.n_grid_points, 2, generator=generator)
    expected = eager(pred, target)
    actual = checkpointed(pred, target)
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=1e-6)
    torch.testing.assert_close(
        torch.autograd.grad(actual, pred)[0],
        torch.autograd.grad(expected, pred)[0],
        rtol=2e-4,
        atol=1e-6,
    )
    TypeAdapter(LossSchemas).validate_python(
        {"_target_": f"anemoi.training.losses.{loss_class.__name__}", **grid, **options},
    )


def _compiled_kernel_name(loss_class: type[BaseLoss]) -> str:
    return "_amse_terms" if loss_class is SphericalWaveletAMSELoss else "_scale_statistics"


@pytest.mark.parametrize("loss_class", LOSSES)
def test_compile_config_compiles_the_statistics(loss_class: type[BaseLoss], mocker: MockerFixture) -> None:
    mocker.patch("anemoi.models.utils.compile._meets_library_versions_for_compile", return_value=True)
    compile_mock = mocker.patch("torch.compile", side_effect=lambda kernel, **_options: kernel)
    loss = loss_class(**GRID_OPTIONS)
    kernel = getattr(loss, _compiled_kernel_name(loss_class))
    model = torch.nn.Module()
    model.add_module("loss", torch.nn.ModuleDict({"data": loss}))

    mark_for_compilation(
        model,
        OmegaConf.create([{"module": f"{loss_class.__module__}.{loss_class.__name__}", "options": {"dynamic": False}}]),
    )

    # Only the grid-point work is compiled: the transforms go through RingFFT's custom autograd functions.
    assert [call.args[0] for call in compile_mock.call_args_list] == [kernel]
    assert compile_mock.call_args.kwargs == {"dynamic": False}


@pytest.mark.parametrize("loss_class", LOSSES)
@pytest.mark.parametrize("options", [{}, {"checkpoint_scales": True, "variables_per_checkpoint": 1}])
def test_compiled_statistics_give_the_same_values_and_gradients(loss_class: type[BaseLoss], options: dict) -> None:
    """The kernel traces without graph breaks. ``aot_eager`` needs no C++ compiler, and runs the traced graphs."""
    eager, compiled = loss_class(**GRID_OPTIONS, **options), loss_class(**GRID_OPTIONS, **options)
    compiled.compile_for_training(backend="aot_eager", fullgraph=True, dynamic=False)
    members = 1 if loss_class is SphericalWaveletAMSELoss else 3
    generator = torch.Generator().manual_seed(13)
    pred = torch.randn(1, 2, members, eager.n_grid_points, 2, generator=generator, requires_grad=True)
    target = torch.randn(1, 2, 1, eager.n_grid_points, 2, generator=generator)
    expected, actual = eager(pred, target), compiled(pred, target)
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=1e-6)
    torch.testing.assert_close(
        torch.autograd.grad(actual, pred)[0],
        torch.autograd.grad(expected, pred)[0],
        rtol=2e-4,
        atol=1e-6,
    )


@pytest.mark.parametrize("loss_class", LOSSES)
def test_a_copy_of_a_compiled_loss_runs_eagerly(loss_class: type[BaseLoss]) -> None:
    """The loss plots copy the loss. A compiled kernel is tied to the original loss, so the copy must not keep it."""
    name = _compiled_kernel_name(loss_class)
    loss = loss_class(**GRID_OPTIONS)
    loss.compile_for_training(backend="aot_eager", dynamic=False)
    duplicate = copy.deepcopy(loss)

    assert name in vars(loss)
    assert name not in vars(duplicate)  # the copy uses the method of the class
    if hasattr(loss, "fused_statistics"):
        assert loss.fused_statistics
        assert not duplicate.fused_statistics  # the fused sums are for compiled code only
    members = 1 if loss_class is SphericalWaveletAMSELoss else 3
    generator = torch.Generator().manual_seed(17)
    pred = torch.randn(1, 2, members, loss.n_grid_points, 2, generator=generator)
    target = torch.randn(1, 2, 1, loss.n_grid_points, 2, generator=generator)
    torch.testing.assert_close(duplicate(pred, target), loss(pred, target), rtol=3e-5, atol=1e-6)


@pytest.mark.parametrize("loss_class", LOSSES)
def test_bands_with_zero_weight_are_not_analysed(loss_class: type[BaseLoss], monkeypatch: pytest.MonkeyPatch) -> None:
    loss = loss_class(**{**GRID_OPTIONS, "scale_weights": [0.0, 1.0, 0.0, 2.0]})
    analysed = []
    original = loss._analysis_scale
    monkeypatch.setattr(
        loss,
        "_analysis_scale",
        lambda coefficients, k: analysed.append(k) or original(coefficients, k),
    )
    members = 1 if loss_class is SphericalWaveletAMSELoss else 3
    loss(torch.randn(1, 1, members, loss.n_grid_points, 1), torch.randn(1, 1, 1, loss.n_grid_points, 1))
    assert sorted(set(analysed)) == [0, 2]  # Bands j = 1 and j = 3; j = 2 has no weight.


@pytest.mark.parametrize("loss_class", LOSSES)
def test_checkpointing_precision_and_flat_state(loss_class: type[BaseLoss]) -> None:
    eager = loss_class(**GRID_OPTIONS)
    chunked = loss_class(**GRID_OPTIONS, variables_per_checkpoint=1)
    state = eager.state_dict()
    assert "kernels" in state and "weights" in state
    assert not any(key.startswith("transform.") for key in state)
    chunked.load_state_dict(state, strict=True)
    members = 1 if loss_class is SphericalWaveletAMSELoss else 3
    pred = torch.randn(1, 2, members, eager.n_grid_points, 3, requires_grad=True)
    target = torch.randn(1, 2, 1, eager.n_grid_points, 3, requires_grad=True)
    expected = eager(pred, target)
    expected_gradient = torch.autograd.grad(expected, pred)[0]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = chunked(pred, target)
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=1e-6)
    torch.testing.assert_close(torch.autograd.grad(actual, pred)[0], expected_gradient, rtol=2e-4, atol=1e-6)
    assert actual.dtype == torch.float32
    assert chunked.orientation_phases.dtype == chunked.longitude_multiplier.dtype == torch.complex64
    low_precision = pred.detach().bfloat16().requires_grad_()
    output = chunked(low_precision, target.bfloat16())
    assert output.dtype == torch.float32
    assert torch.isfinite(torch.autograd.grad(output, low_precision)[0]).all()
    with torch.no_grad():
        torch.testing.assert_close(chunked(pred, target), expected)
    assert target.grad is None


@pytest.mark.parametrize("loss_class", LOSSES)
def test_scalers_subset_and_reduction(loss_class: type[BaseLoss]) -> None:
    loss = loss_class(**GRID_OPTIONS)
    members = 1 if loss_class is SphericalWaveletAMSELoss else 3
    pred = torch.randn(1, 2, members, loss.n_grid_points, 2)
    target = torch.randn(1, 2, 1, loss.n_grid_points, 2)
    raw = torch.stack([loss(pred[:, i : i + 1], target[:, i : i + 1], squash=False) for i in range(2)])
    time, variables = torch.tensor([0.25, 0.75]), torch.tensor([2.0, 3.0])
    loss.add_scaler(1, time, name="time")
    loss.add_scaler(-1, variables, name="variables")
    expected = (raw * time[:, None]).sum(0) * variables
    torch.testing.assert_close(loss(pred, target, squash=False), expected)
    loss.add_scaler(-2, torch.zeros(loss.n_grid_points), name="nodes")
    torch.testing.assert_close(loss(pred, target, squash=False), expected)
    torch.testing.assert_close(loss(pred, target, squash_mode="avg"), expected.mean())
    torch.testing.assert_close(loss(pred, target, squash_mode="sum"), expected.sum())
    default = expected.mean() if members == 1 else expected.sum()
    torch.testing.assert_close(loss(pred, target), default)
    for without in (["variables"], [-1]):
        torch.testing.assert_close(
            loss(pred, target, without_scalers=without, squash=False),
            expected / variables,
        )
    torch.testing.assert_close(loss(pred, target, scaler_indices=(..., [1]), squash=False), expected[1:])
    if members > 1:
        torch.testing.assert_close(loss(pred, target.squeeze(2)), default)


@pytest.mark.parametrize("loss_class", LOSSES)
def test_validated_factory_and_combined_loss(loss_class: type[BaseLoss]) -> None:
    config = {"_target_": f"anemoi.training.losses.{loss_class.__name__}", **GRID_OPTIONS, "scalers": ["variables"]}
    validated = TypeAdapter(LossSchemas).validate_python(config)
    scalers = {"variables": ((4,), torch.tensor([2.0, 3.0]))}
    loss = get_loss_function(OmegaConf.create(validated.model_dump(by_alias=True)), scalers=scalers)
    pred = torch.randn(1, 1, 1 if loss_class is SphericalWaveletAMSELoss else 3, loss.n_grid_points, 2)
    target = torch.randn(1, 1, 1, loss.n_grid_points, 2)
    combined_config = {
        "_target_": "anemoi.training.losses.combined.CombinedLoss",
        "losses": [config, config],
        "loss_weights": [0.25, 0.75],
    }
    combined_schema = TypeAdapter(LossSchemas).validate_python(combined_config)
    combined = get_loss_function(OmegaConf.create(combined_schema.model_dump(by_alias=True)), scalers=scalers)
    assert combined.needs_shard_layout_info
    torch.testing.assert_close(combined(pred, target), loss(pred, target))


@pytest.mark.parametrize("loss_class", LOSSES)
def test_factory_variable_mapping_preserves_scalers_and_shard_metadata(loss_class: type[BaseLoss]) -> None:
    indices = IndexCollection(DictConfig({"forcing": ["forcing"], "diagnostic": []}), {"a": 0, "forcing": 1, "b": 2})
    config = {
        "_target_": f"anemoi.training.losses.{loss_class.__name__}",
        **GRID_OPTIONS,
        "predicted_variables": ["b"],
        "target_variables": ["a"],
        "scalers": ["variables"],
    }
    mapped = get_loss_function(
        OmegaConf.create(config),
        data_indices=indices,
        scalers={"variables": ((4,), torch.tensor([2.0, 3.0]))},
    )
    plain = loss_class(**GRID_OPTIONS)
    pred = torch.randn(1, 1, 1 if loss_class is SphericalWaveletAMSELoss else 3, plain.n_grid_points, 2)
    target = torch.randn(1, 1, 1, plain.n_grid_points, 3)
    assert mapped.needs_shard_layout_info
    actual = mapped(
        pred,
        target,
        pred_layout=IndexSpace.MODEL_OUTPUT,
        target_layout=IndexSpace.DATA_FULL,
        grid_dim=-2,
        grid_shard_slice=None,
        grid_shard_sizes=None,
    )
    torch.testing.assert_close(actual, 3.0 * plain(pred[..., 1:], target[..., :1]))


@pytest.mark.parametrize("loss_class", LOSSES)
@pytest.mark.parametrize(
    ("weights", "j_min"),
    [
        ([1.0, 0.0, 1.0, 0.0], 0),
        ([0.0, 1.0, 0.0, 1.0], 1),
        ([0.0, 0.0, 1.0, 0.0], 2),
        ([0.0, 0.0, 0.0, 1.0], 3),
    ],
)
def test_full_scale_weights_infer_cutoff_and_fold_only_leading_zeros(
    loss_class: type[BaseLoss],
    weights: list[float],
    j_min: int,
) -> None:
    options = {**GRID_OPTIONS, "scale_weights": weights}
    loss = loss_class(**options)
    schema = TypeAdapter(LossSchemas).validate_python(
        {"_target_": f"anemoi.training.losses.{loss_class.__name__}", **options},
    )
    configured = get_loss_function(OmegaConf.create(schema.model_dump(by_alias=True)))
    assert configured.J_min == loss.J_min == j_min
    assert configured.scales == loss.scales == tuple(range(j_min, 4))
    expected_weights = torch.tensor(weights[j_min:])
    torch.testing.assert_close(loss.weights, expected_weights)
    torch.testing.assert_close(configured.weights, expected_weights)
    all_bands = ComplexDirectionalSphericalWaveletTransform(nlat=16, truncation=7, J_min=0)
    torch.testing.assert_close(loss.kernels, all_bands.kernels[j_min:])
    torch.testing.assert_close(
        loss.phi.square(),
        all_bands.phi.square() + all_bands.kernels[:j_min].square().sum(0),
    )


@pytest.mark.parametrize("loss_class", LOSSES)
def test_nine_full_scale_weights_infer_cutoff_four(loss_class: type[BaseLoss]) -> None:
    weights = [0, 0, 0, 0, 1, 1, 1, 1, 1]
    loss = loss_class(nlat=512, truncation=255, scale_weights=weights)
    assert loss.J_min == 4
    assert loss.scales == (4, 5, 6, 7, 8)
    torch.testing.assert_close(loss.weights, torch.ones(5))


@pytest.mark.parametrize("loss_class", LOSSES)
def test_leading_zero_bands_contribute_to_lowpass_values_and_gradients(loss_class: type[BaseLoss]) -> None:
    options = {} if loss_class is SphericalWaveletAMSELoss else {"amp_weight": 0.0, "coh_weight": 0.0}
    loss = loss_class(**{**GRID_OPTIONS, "scale_weights": [0, 0, 1, 0]}, lowpass_weight=0.7, **options)
    members = 1 if loss_class is SphericalWaveletAMSELoss else 3
    dipole = loss.cot_theta * loss.sin_theta
    amplitudes = torch.arange(1, members + 1)
    pred = (dipole[None, None, None, :, None] * amplitudes[None, None, :, None, None]).requires_grad_()
    target = torch.zeros_like(pred[:, :, :1])
    features = pred[..., 0] * loss.area.sqrt()
    if members == 1:
        expected = 0.7 * features.square().sum(-1).mean()
    else:
        spread = sum(
            (features[..., i, :] - features[..., j, :]).norm(dim=-1).mean()
            for i in range(members)
            for j in range(i + 1, members)
        )
        coefficient = (1 - (1 - loss.alpha) / members) / (members * (members - 1))
        expected = 0.7 * (features.norm(dim=-1).mean() - coefficient * spread)
    actual = loss(pred, target)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)
    torch.testing.assert_close(
        torch.autograd.grad(actual, pred)[0],
        torch.autograd.grad(expected, pred)[0],
        rtol=2e-4,
        atol=1e-6,
    )


@pytest.mark.parametrize("loss_class", LOSSES)
def test_scale_weight_validation_and_zero_weight_configurations(loss_class: type[BaseLoss]) -> None:
    target = f"anemoi.training.losses.{loss_class.__name__}"
    for weights in ([], [1.0], [1.0] * 5, [0.0] * 4, [1.0, -1.0, 1.0, 1.0], [1.0, float("nan"), 1.0, 1.0]):
        with pytest.raises(ValueError, match="scale_weights"):
            loss_class(**{**GRID_OPTIONS, "scale_weights": weights})
        with pytest.raises(ValidationError):
            TypeAdapter(LossSchemas).validate_python({"_target_": target, **GRID_OPTIONS, "scale_weights": weights})
    with pytest.raises(ValidationError):
        TypeAdapter(LossSchemas).validate_python({"_target_": target, **GRID_OPTIONS, "unknown_option": 1})


@pytest.mark.parametrize("loss_class", LOSSES)
def test_full_scale_weights_are_required(loss_class: type[BaseLoss]) -> None:
    with pytest.raises(TypeError, match="scale_weights"):
        loss_class(nlat=16, truncation=7)
    with pytest.raises(ValidationError):
        TypeAdapter(LossSchemas).validate_python(
            {"_target_": f"anemoi.training.losses.{loss_class.__name__}", "nlat": 16, "truncation": 7},
        )


@pytest.mark.parametrize("loss_class", LOSSES)
@pytest.mark.parametrize("option", [{"J_min": 1}, {"scale_score_weights": [1.0, 1.0, 1.0]}])
def test_obsolete_scale_options_are_rejected(loss_class: type[BaseLoss], option: dict) -> None:
    with pytest.raises(TypeError, match=next(iter(option))):
        loss_class(**GRID_OPTIONS, **option)
    with pytest.raises(ValidationError):
        TypeAdapter(LossSchemas).validate_python(
            {"_target_": f"anemoi.training.losses.{loss_class.__name__}", **GRID_OPTIONS, **option},
        )


@pytest.mark.parametrize("eps", [0.0, float("nan")])
def test_amse_rejects_invalid_epsilon(eps: float) -> None:
    with pytest.raises(ValueError, match="eps"):
        SphericalWaveletAMSELoss(**GRID_OPTIONS, eps=eps)
    with pytest.raises(ValidationError):
        TypeAdapter(LossSchemas).validate_python(
            {"_target_": "anemoi.training.losses.SphericalWaveletAMSELoss", **GRID_OPTIONS, "eps": eps},
        )


def test_amse_optimizer_step() -> None:
    loss = SphericalWaveletAMSELoss(**GRID_OPTIONS)
    target = torch.randn(1, 1, 1, loss.n_grid_points, 2)
    pred = torch.nn.Parameter(0.8 * target)
    optimizer = torch.optim.Adam([pred], lr=0.01)
    initial = loss(pred, target).detach()
    for _ in range(3):
        optimizer.zero_grad()
        loss(pred, target).backward()
        assert torch.isfinite(pred.grad).all()
        optimizer.step()
    assert loss(pred, target) < initial


@pytest.mark.parametrize("loss_class", LOSSES)
@pytest.mark.parametrize(
    "options",
    [
        {"ignore_nans": True},
        {"no_autocast": False},
        {"variables_per_checkpoint": 0},
        {"variables_per_checkpoint": True},
        {"truncation": 2},
        {"nlat": 15},
        {"lowpass_weight": -1},
        {"lowpass_weight": float("inf")},
        {"transform": "invalid"},
        {"transform": "reduced_sht"},
    ],
)
def test_invalid_configs_rejected_by_schema_and_constructor(loss_class: type[BaseLoss], options: dict) -> None:
    kwargs = {**GRID_OPTIONS, **options}
    message = "requires grid" if options.get("transform") == "reduced_sht" else next(iter(options))
    with pytest.raises(ValueError, match=message):
        loss_class(**kwargs)
    with pytest.raises(ValidationError):
        TypeAdapter(LossSchemas).validate_python(
            {"_target_": f"anemoi.training.losses.{loss_class.__name__}", **kwargs},
        )


@pytest.mark.parametrize("loss_class", LOSSES)
def test_invalid_inputs_and_shard_metadata(loss_class: type[BaseLoss]) -> None:
    loss = loss_class(**GRID_OPTIONS)
    members = 1 if loss_class is SphericalWaveletAMSELoss else 3
    pred = torch.zeros(1, 1, members, loss.n_grid_points, 1)
    target = pred[:, :, :1]
    for kwargs, message in (
        ({"grid_dim": -1}, "grid axis"),
        ({"grid_shard_slice": slice(None)}, "together"),
        ({"grid_shard_slice": slice(None), "grid_shard_sizes": [loss.n_grid_points]}, "process group"),
    ):
        with pytest.raises(ValueError, match=message):
            loss(pred, target, **kwargs)
    with pytest.raises(TypeError, match="floating-point"):
        loss(pred.long(), target)
    with pytest.raises(ValueError, match="native grid"):
        loss(pred[..., :-1, :], target[..., :-1, :])
    for grid_dim in (3, -2):
        torch.testing.assert_close(loss(pred, target, grid_dim=grid_dim), torch.tensor(0.0), atol=1e-6, rtol=0)
    if members == 1:
        with pytest.raises(ValueError, match="finite"):
            loss(pred + float("nan"), target)
    else:
        with pytest.raises(ValueError, match="two ensemble members"):
            loss(pred[:, :, :1], target)


@pytest.mark.parametrize("loss_class", LOSSES)
def test_n320_native_grid_constant_fields(loss_class: type[BaseLoss]) -> None:
    options = {} if loss_class is SphericalWaveletAMSELoss else {"alpha": 1.0}
    loss = loss_class(
        transform="reduced_sht",
        grid="n320",
        truncation=3,
        scale_weights=[0.0, 1.0, 0.0],
        **options,
    )
    assert loss.n_grid_points == 542080
    members = 1 if loss_class is SphericalWaveletAMSELoss else 2
    pred = torch.ones(1, 1, members, loss.n_grid_points, 1)
    if members == 2:
        pred[:, :, 1] = 2
    with torch.no_grad():
        torch.testing.assert_close(
            loss(pred, torch.zeros_like(pred[:, :, :1])),
            torch.tensor(1.0),
            rtol=2e-5,
            atol=1e-6,
        )


def _distributed_worker(rank: int, init_method: str, variables: int, loss_index: int) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=init_method, timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(7)
        loss = LOSSES[loss_index](**GRID_OPTIONS, variables_per_checkpoint=1)
        pred = torch.randn(1, 2, 1 if loss_index == 0 else 3, loss.n_grid_points, variables, requires_grad=True)
        target = torch.randn(1, 2, 1, loss.n_grid_points, variables)
        expected = loss(pred, target)
        expected_gradient = torch.autograd.grad(expected, pred)[0]
        sizes = [loss.n_grid_points // 2 + 1, loss.n_grid_points // 2 - 1]
        start, stop = sum(sizes[:rank]), sum(sizes[: rank + 1])
        local = pred.detach()[..., start:stop, :].contiguous().requires_grad_()
        actual = loss(
            local,
            target[..., start:stop, :].contiguous(),
            group=dist.group.WORLD,
            grid_shard_slice=slice(start, stop),
            grid_shard_sizes=sizes,
            grid_dim=-2,
        )
        gradient = torch.autograd.grad(actual, local)[0]
        torch.testing.assert_close(actual, expected, rtol=3e-5, atol=1e-6)
        torch.testing.assert_close(gradient, expected_gradient[..., start:stop, :], rtol=2e-4, atol=1e-6)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("variables", [1, 3])
@pytest.mark.parametrize("loss_index", range(3))
def test_distributed_values_and_gradients(tmp_path: Path, variables: int, loss_index: int) -> None:
    mp.spawn(_distributed_worker, args=((tmp_path / "rendezvous").as_uri(), variables, loss_index), nprocs=2, join=True)
