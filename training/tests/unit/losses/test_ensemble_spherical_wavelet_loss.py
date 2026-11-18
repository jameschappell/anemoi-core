# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import math

import pytest
import torch
from pydantic import TypeAdapter
from pydantic import ValidationError

from anemoi.training.losses import SphericalWaveletJointEnergyScore
from anemoi.training.losses import SphericalWaveletPerScaleEnergyScore
from anemoi.training.losses.ensemble_wavelet import _TINY
from anemoi.training.losses.ensemble_wavelet import _EnergyScoreStatistics
from anemoi.training.losses.ensemble_wavelet import _fused_statistics
from anemoi.training.losses.ensemble_wavelet import _safe_sqrt
from anemoi.training.losses.ensemble_wavelet import _statistics
from anemoi.training.schemas.training import LossSchemas

LOSSES = (SphericalWaveletJointEnergyScore, SphericalWaveletPerScaleEnergyScore)
GRID_OPTIONS = {"nlat": 16, "truncation": 7, "scale_weights": [0.0, 1.0, 1.0, 1.0]}


def _inputs(loss: SphericalWaveletJointEnergyScore) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    pred = torch.randn(2, 2, 3, loss.n_grid_points, 2, generator=generator, requires_grad=True)
    target = torch.randn(2, 2, 1, loss.n_grid_points, 2, generator=generator, requires_grad=True)
    return pred, target


def _reference_blocks(
    loss: SphericalWaveletJointEnergyScore,
    pred: torch.Tensor,
    target: torch.Tensor,
) -> list[torch.Tensor]:
    """Build explicit features independently of the optimized Gram contractions."""
    fields = torch.cat((pred, target.detach()), dim=2).permute(0, 1, 4, 2, 3)
    channels, lowpass = loss._analysis(fields)
    blocks = [loss.lowpass_weight * lowpass * loss.area.sqrt()]
    for j in range(len(loss.scales)):
        maps = torch.stack(
            [
                channels[..., j, 0, :] + complex(math.cos(2 * angle), math.sin(2 * angle)) * channels[..., j, 1, :]
                for angle in (2 * math.pi * o / 5 for o in range(5))
            ],
            dim=-2,
        )
        power = maps.abs().square()
        amplitude = loss.amp_weight * (power * loss.area).sum(-1).sqrt()
        gate = 1 - torch.exp(-power / loss.tau**2)
        coherence = loss.coh_weight * gate * maps / maps.abs().clamp_min(_TINY)
        local = torch.view_as_real(coherence * loss.area.sqrt()).flatten(-3)
        blocks.append(math.sqrt(2 * math.pi / 5) * torch.cat((amplitude, local), dim=-1))
    return blocks


def _explicit_score(features: torch.Tensor, alpha: float) -> torch.Tensor:
    members, target = features[..., :-1, :], features[..., -1, :]
    count = members.shape[-2]
    cross = (members - target.unsqueeze(-2)).norm(dim=-1).mean(-1)
    spread = sum(
        (members[..., i, :] - members[..., j, :]).norm(dim=-1) for i in range(count) for j in range(count) if i != j
    )
    return cross - (1 - (1 - alpha) / count) * spread / (2 * count * (count - 1))


def test_safe_sqrt_preserves_values_and_bounds_near_zero_gradients() -> None:
    values = torch.tensor([0.0, 1e-14, 1e-12, 1e-10, 1.0], dtype=torch.float64, requires_grad=True)
    roots = _safe_sqrt(values)
    torch.testing.assert_close(roots, values.detach().sqrt(), rtol=0, atol=0)
    gradient = torch.autograd.grad(roots.sum(), values)[0]
    expected = values.new_tensor([5e5, 5e5, 5e5, 5e4, 0.5])
    torch.testing.assert_close(gradient, expected)


@pytest.mark.parametrize("coefficient", [1e-13, 1e-8])
def test_coherence_normalization_for_small_coefficients(coefficient: float) -> None:
    loss = SphericalWaveletJointEnergyScore(**GRID_OPTIONS, amp_weight=0.0, tau=1e-10)
    channels = torch.zeros(2, 2, loss.n_grid_points, dtype=torch.complex64)
    channels[:, 0] = coefficient
    target_channels = torch.zeros(2, loss.n_grid_points, dtype=torch.complex64)
    stats = loss._scale_statistics(channels, target_channels, loss.area.sqrt())
    gate = -math.expm1(-((coefficient / loss.tau) ** 2))
    expected = 2 * math.pi * (gate * coefficient / max(coefficient, 1e-12)) ** 2
    torch.testing.assert_close(stats.norm_sq_pred, torch.full_like(stats.norm_sq_pred, expected), rtol=1e-5, atol=0)


@pytest.mark.parametrize("loss_class", LOSSES)
@pytest.mark.parametrize("alpha", [0.0, 0.95, 1.0])
@pytest.mark.parametrize(("amp_weight", "coh_weight"), [(0.4, 1.2), (0.0, 1.2), (0.4, 0.0)])
def test_explicit_embedding_values_and_gradients(
    loss_class: type[SphericalWaveletJointEnergyScore],
    alpha: float,
    amp_weight: float,
    coh_weight: float,
) -> None:
    weights = [0.6, 0.0, 1.3]
    separated = loss_class is SphericalWaveletPerScaleEnergyScore
    options = {"lowpass_score_weight": 0.7} if separated else {}
    loss = loss_class(
        **{**GRID_OPTIONS, "scale_weights": [0.0, *weights]},
        **options,
        alpha=alpha,
        lowpass_weight=0.8,
        amp_weight=amp_weight,
        coh_weight=coh_weight,
    )
    pred, target = _inputs(loss)
    blocks = _reference_blocks(loss, pred, target)
    if separated:
        expected = 0.7 * _explicit_score(blocks[0], alpha) + sum(
            weight * _explicit_score(block, alpha) for weight, block in zip(weights, blocks[1:], strict=True)
        )
    else:
        embedding = torch.cat(
            [blocks[0]] + [math.sqrt(w) * block for w, block in zip(weights, blocks[1:], strict=True)],
            dim=-1,
        )
        expected = _explicit_score(embedding, alpha)
    expected = expected.sum(1).mean(0)
    actual = loss(pred, target, squash=False)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)
    actual_gradient = torch.autograd.grad(actual.sum(), pred)[0]
    expected_gradient = torch.autograd.grad(expected.sum(), pred)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=2e-4, atol=1e-6)
    assert target.grad is None


@pytest.mark.parametrize("coefficient_scale", [0.0, 1e-8, 1.0])
def test_statistics_preserve_values_gradients_and_saved_storage(coefficient_scale: float) -> None:
    loss = SphericalWaveletJointEnergyScore(**GRID_OPTIONS, amp_weight=0.4, coh_weight=1.2)
    generator = torch.Generator().manual_seed(7)
    channels = coefficient_scale * torch.randn(2, 4, 2, loss.n_grid_points, dtype=torch.complex64, generator=generator)
    target_channels = coefficient_scale * torch.randn(
        2,
        2,
        loss.n_grid_points,
        dtype=torch.complex64,
        generator=generator,
    )

    def dense_statistics(pred: torch.Tensor, target: torch.Tensor) -> _EnergyScoreStatistics:
        def features(w: torch.Tensor) -> torch.Tensor:
            power = w.real.square() + w.imag.square()
            amplitude = loss.amp_weight * _safe_sqrt((power * loss.area).sum(-1))
            magnitude = _safe_sqrt(power).clamp_min(_TINY)
            gate = -torch.expm1(-(power / loss.tau**2))
            coherence = loss.coh_weight * gate * (w / magnitude)
            local = torch.view_as_real(coherence * loss.area.sqrt()).flatten(-3)
            return math.sqrt(2 * math.pi / 5) * torch.cat((amplitude, local), dim=-1)

        p = features(torch.einsum("...mcp,oc->...mop", pred, loss.orientation_phases))
        t = features(torch.einsum("...cp,oc->...op", target, loss.orientation_phases))
        return _EnergyScoreStatistics(
            p.square().sum(-1),
            t.square().sum(-1),
            p @ p.transpose(-1, -2),
            (p * t.unsqueeze(-2)).sum(-1),
        )

    def evaluate(dense: bool) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, int]:
        pred = channels.clone().requires_grad_()
        saved = {}

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            storage = tensor.untyped_storage()
            saved[storage.data_ptr()] = storage.nbytes()
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            result = (
                dense_statistics(pred, target_channels)
                if dense
                else loss._scale_statistics(pred, target_channels, loss.area.sqrt())
            )
            values = (result.norm_sq_pred, result.norm_sq_tgt, result.gram_mm, result.cross_mt)
            total = sum(value.sum() for value in values)
        return values, torch.autograd.grad(total, pred)[0], sum(saved.values())

    expected, expected_gradient, dense_bytes = evaluate(True)
    actual, gradient, optimized_bytes = evaluate(False)
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference, rtol=3e-5, atol=1e-6)
    torch.testing.assert_close(gradient, expected_gradient, rtol=2e-4, atol=1e-6)
    assert torch.isfinite(gradient).all()
    assert optimized_bytes < 0.95 * dense_bytes


@pytest.mark.parametrize("loss_class", LOSSES)
def test_the_fair_score_is_lowest_for_ensembles_as_spread_as_the_truth(
    loss_class: type[SphericalWaveletJointEnergyScore],
) -> None:
    """Truth and members share a signal and have independent noise. Too little or too much spread scores worse.

    Both scores are energy scores in a fixed feature space, so the fair one is minimised in expectation by members
    drawn from the distribution of the truth. The same noise is scaled for the members, to keep the comparison tight.
    """
    loss = loss_class(**GRID_OPTIONS, alpha=1.0)
    generator = torch.Generator().manual_seed(0)
    shape = (64, 1, 1, loss.n_grid_points, 1)
    signal, truth = torch.randn(shape, generator=generator), torch.randn(shape, generator=generator)
    noise = torch.randn(64, 1, 6, loss.n_grid_points, 1, generator=generator)
    scores = {spread: loss(signal + spread * noise, signal + truth).item() for spread in (0.5, 1.0, 2.0)}
    assert scores[1.0] < 0.95 * scores[0.5]
    assert scores[1.0] < 0.95 * scores[2.0]


def test_fused_statistics_match_the_matrix_products() -> None:
    """The multiply-and-sum form used in compiled code gives the same Gram matrices, norms and gradients."""
    generator = torch.Generator().manual_seed(2)
    pred = torch.randn(2, 4, 500, generator=generator, requires_grad=True)
    target = torch.randn(2, 500, generator=generator)
    expected, actual = _statistics(pred, target), _fused_statistics(pred, target)
    for name in ("norm_sq_pred", "norm_sq_tgt", "gram_mm", "cross_mt"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=1e-5, atol=1e-5)
    weights = torch.randn(4, 4, generator=generator)
    expected_gradient = torch.autograd.grad((expected.gram_mm * weights).sum() + expected.cross_mt.sum(), pred)[0]
    actual_gradient = torch.autograd.grad((actual.gram_mm * weights).sum() + actual.cross_mt.sum(), pred)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("loss_class", LOSSES)
@pytest.mark.parametrize("constant", [0.0, 1.0])
def test_identical_and_duplicate_members_have_finite_gradients(
    loss_class: type[SphericalWaveletJointEnergyScore],
    constant: float,
) -> None:
    loss = loss_class(**GRID_OPTIONS)
    target = torch.full((1, 1, 1, loss.n_grid_points, 1), constant, requires_grad=True)
    pred = target.detach().expand(-1, -1, 3, -1, -1).clone().requires_grad_()
    result = loss(pred, target)
    torch.testing.assert_close(result, torch.tensor(0.0), atol=1e-3, rtol=0)
    assert torch.isfinite(torch.autograd.grad(result, pred)[0]).all()
    assert target.grad is None
    varied = pred.detach().clone()
    varied[:, :, 2] += torch.randn_like(varied[:, :, 2])
    varied.requires_grad_()
    assert torch.isfinite(torch.autograd.grad(loss(varied, target), varied)[0]).all()


@pytest.mark.parametrize("loss_class", LOSSES)
@pytest.mark.parametrize(
    "options",
    [{"alpha": -0.1}, {"alpha": float("nan")}, {"tau": 0.0}, {"amp_weight": float("inf")}, {"coh_weight": -1.0}],
)
def test_invalid_ensemble_options(loss_class: type[SphericalWaveletJointEnergyScore], options: dict) -> None:
    with pytest.raises(ValueError, match=next(iter(options))):
        loss_class(**GRID_OPTIONS, **options)
    with pytest.raises(ValidationError):
        TypeAdapter(LossSchemas).validate_python(
            {"_target_": f"anemoi.training.losses.{loss_class.__name__}", **GRID_OPTIONS, **options},
        )


@pytest.mark.parametrize("loss_class", LOSSES)
@pytest.mark.parametrize("weights", [[1.0], [1.0, -1.0, 1.0], [1.0, float("nan"), 1.0]])
def test_invalid_scale_weights(loss_class: type[SphericalWaveletJointEnergyScore], weights: list[float]) -> None:
    with pytest.raises(ValueError, match="scale_weights"):
        loss_class(**{**GRID_OPTIONS, "scale_weights": weights})
    with pytest.raises(ValidationError):
        TypeAdapter(LossSchemas).validate_python(
            {"_target_": f"anemoi.training.losses.{loss_class.__name__}", **GRID_OPTIONS, "scale_weights": weights},
        )


@pytest.mark.parametrize("loss_class", LOSSES)
@pytest.mark.parametrize("invalid_input", ["prediction", "target"])
def test_nonfinite_fields_propagate_into_score(
    loss_class: type[SphericalWaveletJointEnergyScore],
    invalid_input: str,
) -> None:
    loss = loss_class(**GRID_OPTIONS)
    pred, target = _inputs(loss)
    if invalid_input == "prediction":
        pred = pred + float("nan")
    else:
        target = target + float("inf")
    assert not torch.isfinite(loss(pred, target))


@pytest.mark.parametrize("loss_class", LOSSES)
@pytest.mark.parametrize("variables_per_checkpoint", [None, 1])
def test_fullgraph_score_matches_eager_with_traceable_analysis(
    monkeypatch: pytest.MonkeyPatch,
    loss_class: type[SphericalWaveletJointEnergyScore],
    variables_per_checkpoint: int | None,
) -> None:
    loss = loss_class(**GRID_OPTIONS, variables_per_checkpoint=variables_per_checkpoint)

    def traceable_scale(fields: torch.Tensor, _k: int) -> torch.Tensor:
        scalar = torch.complex(fields, torch.zeros_like(fields))
        return torch.stack((scalar, torch.complex(0.5 * fields, fields.roll(1, dims=-1))), dim=-2)

    # Isolate score capture from RingFFT's custom-autograd/cache barrier: the "coefficients" are the fields.
    monkeypatch.setattr(loss.sht, "forward", lambda fields: fields)
    monkeypatch.setattr(loss, "_analysis_scale", traceable_scale)
    monkeypatch.setattr(loss, "_lowpass", lambda fields: 0.5 * fields)
    pred, target = _inputs(loss)
    expected = loss(pred, target)
    expected_gradient = torch.autograd.grad(expected, pred)[0]
    compiled = torch.compile(loss, backend="aot_eager", fullgraph=True, dynamic=False)
    actual = compiled(pred, target)
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=1e-6)
    torch.testing.assert_close(torch.autograd.grad(actual, pred)[0], expected_gradient, rtol=2e-4, atol=1e-6)
    assert target.grad is None
