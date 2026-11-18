# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Deterministic directional spherical-wavelet losses on native Gaussian grids."""

import logging
import math
from collections.abc import Sequence
from typing import Any
from typing import Literal

import torch
from torch.distributed.distributed_c10d import ProcessGroup
from torch.utils.checkpoint import checkpoint

from anemoi.models.distributed.graph import all_to_all_transpose
from anemoi.models.distributed.graph import gather_tensor
from anemoi.models.distributed.shapes import ShardSizes
from anemoi.models.distributed.shapes import get_shard_sizes
from anemoi.models.layers.spherical_wavelets import ComplexDirectionalSphericalWaveletTransform
from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.base import Squash_mode
from anemoi.training.utils.enums import TensorDim

LOGGER = logging.getLogger(__name__)


def _wavelet_scale_weights(scale_weights: Sequence[float]) -> tuple[int, torch.Tensor]:
    """Validate full dyadic weights and find the first scale outside the low pass."""
    weights = torch.as_tensor(scale_weights, dtype=torch.float32)
    if weights.ndim != 1 or not torch.isfinite(weights).all() or (weights < 0).any():
        msg = "scale_weights must be a one-dimensional sequence of finite nonnegative weights"
        raise ValueError(msg)
    active = torch.nonzero(weights > 0).flatten()
    if not active.numel():
        msg = "scale_weights must contain at least one positive weight"
        raise ValueError(msg)
    return int(active[0]), weights


def _scale_global_scores(
    loss: BaseLoss,
    values: torch.Tensor,
    scaler_indices: tuple[int, ...] | None,
    without_scalers: list[str] | list[int] | None,
) -> torch.Tensor:
    """Apply non-grid scalers to scores that already include spatial integration."""
    scalers = loss.scaler.resolve(values.ndim)
    if without_scalers and isinstance(without_scalers[0], int):
        excluded_dimensions = [int(TensorDim.GRID)]
        for dimension in without_scalers:
            if not isinstance(dimension, int):
                msg = "without_scalers must contain only names or dimensions, not both"
                raise TypeError(msg)
            excluded_dimensions.append(dimension + values.ndim if dimension < 0 else dimension)
        remaining = scalers.without(excluded_dimensions)
    else:
        excluded_names: list[str] = [name for name, (dims, _) in scalers.tensors.items() if TensorDim.GRID in dims]
        for name in without_scalers or []:
            if not isinstance(name, str):
                msg = "without_scalers must contain only names or dimensions, not both"
                raise TypeError(msg)
            excluded_names.append(name)
        remaining = scalers.without(excluded_names) if excluded_names else scalers
    return remaining.scale_iteratively(values, subset_indices=scaler_indices)


class SphericalWaveletAMSELoss(ComplexDirectionalSphericalWaveletTransform, BaseLoss):
    """Global N=3 directional AMSE with complementary low-pass MSE.

    This is the amplitude-and-coherence ("AMSE") distance of Subich et al. (2025), applied to the oriented band
    maps w_j(p, gamma_o) of ``ComplexDirectionalSphericalWaveletTransform`` instead of to spherical-harmonic
    coefficients. For a prediction w and a target v, with area-weighted ``<.>`` over the sphere, each band j and
    orientation o has::

        P_w = <|w|**2>,   P_v = <|v|**2>,   C = <Re(w * conj(v))>
        a = sqrt(P_w + eps),   b = sqrt(P_v + eps)
        AMSE_jo = (a - b)**2 + 2 * max(P_w, P_v) * (1 - C / (a * b + eps))
        loss = lowpass_weight * MSE(s_w, s_v) + (2*pi/5) * sum_jo scale_weights[j] * AMSE_jo

    - With max(P_w, P_v) replaced by a * b, AMSE_jo would be the mean squared error of the oriented band map.
      Since max(P_w, P_v) >= a * b, AMSE is at least the MSE of the retained fields when all weights are 1, and
      equal to it for equal powers. The difference penalises blur: it stays large when the powers differ.
    - A target c times the prediction, for c > 0, is perfectly coherent: only the amplitude term is left, and the
      loss is (1 - c)**2 times the power of the retained field.
    - The amplitude term depends only on the power of each band and orientation, so it does not change when
      structures move. The coherence term is a global correlation of the maps. It stays sensitive to shifts, so
      AMSE reduces the double penalty without removing it.
    - eps adds a bias of order eps to the loss of a perfect match, and the loss at c = 0 is not the limit c -> 0.

    Inputs are normalized deterministic fields ``[B, T, 1, grid, V]``. Computation
    is float32/complex64, including under mixed precision. Gaussian quadrature
    replaces grid scalers; variable/time scalers apply to the integrated scores.
    No epsilon debiasing is applied.

    Parameters
    ----------
    transform : {"octahedral_sht", "reduced_sht"}
        Native Gaussian grid layout.
    nlat : int
        Octahedral latitude count. Default 192 (O96).
    grid : str, optional
        Reduced Gaussian grid name, currently "n320".
    truncation : int, optional
        Highest degree. Defaults to half the ring count minus one.
    scale_weights : sequence of float
        One finite nonnegative weight for every dyadic band from j=0 through
        ceil(log2(truncation)). At least one must be positive. Leading zero
        bands enter the low pass; subsequent zero weights disable bands without
        moving their content into the low pass.
    lowpass_weight : float
        Nonnegative multiplier of low-pass MSE. Default 1.
    eps : float
        Positive amplitude/coherence regularization. Default 1e-8.
    variables_per_checkpoint : int, optional
        Recompute transforms in variable chunks during backward.
    checkpoint_scales : bool
        Recompute each scale during backward, keeping one scale of the transforms in memory at a time. Lowers the
        peak memory and takes longer. Default False.
    ignore_nans : bool
        Must be False; the transforms require complete finite fields.
    no_autocast : bool
        Must be True; computation always uses float32.

    References
    ----------
    Subich, Husain, Separovic & Yang (2025), "Fixing the Double Penalty in Data-Driven Weather Forecasting Through
    a Modified Spherical Harmonic Loss Function", ICML 2025. arXiv:2501.19374
    """

    name = "spherical_wavelet_amse"

    def __init__(
        self,
        *,
        scale_weights: Sequence[float],
        transform: Literal["octahedral_sht", "reduced_sht"] = "octahedral_sht",
        nlat: int = 192,
        grid: str | None = None,
        truncation: int | None = None,
        lowpass_weight: float = 1.0,
        eps: float = 1e-8,
        variables_per_checkpoint: int | None = None,
        checkpoint_scales: bool = False,
        ignore_nans: bool = False,
        no_autocast: bool = True,
    ) -> None:
        if ignore_nans:
            msg = "SphericalWaveletAMSELoss requires complete finite fields; ignore_nans must be False"
            raise ValueError(msg)
        if not no_autocast:
            msg = "SphericalWaveletAMSELoss always computes in float32; no_autocast must be True"
            raise ValueError(msg)
        if not math.isfinite(eps) or eps <= 0:
            msg = "eps must be finite and positive"
            raise ValueError(msg)
        if not math.isfinite(lowpass_weight) or lowpass_weight < 0:
            msg = "lowpass_weight must be finite and nonnegative"
            raise ValueError(msg)
        if variables_per_checkpoint is not None and (
            isinstance(variables_per_checkpoint, bool)
            or not isinstance(variables_per_checkpoint, int)
            or variables_per_checkpoint < 1
        ):
            msg = "variables_per_checkpoint must be a positive integer or None"
            raise ValueError(msg)
        j_min, weights = _wavelet_scale_weights(scale_weights)
        super().__init__(transform=transform, nlat=nlat, grid=grid, truncation=truncation, J_min=j_min)
        count = j_min + len(self.scales)
        if weights.numel() != count:
            msg = f"scale_weights requires one weight per dyadic scale from j=0 ({count})"
            raise ValueError(msg)
        self.eps = eps
        self.lowpass_weight = lowpass_weight
        self.variables_per_checkpoint = variables_per_checkpoint
        self.checkpoint_scales = checkpoint_scales
        weights = weights[j_min:]
        self.register_buffer("weights", weights)
        # Bands with weight 0 do not contribute, so they are not analysed.
        self.active_scales = [k for k, weight in enumerate(weights.tolist()) if weight > 0.0]
        self.register_buffer("orientation_factors", (2 * math.pi / 5) * weights[:, None], persistent=False)
        LOGGER.info(
            "Spherical AMSE: T=%d, scales=%s, float32; Gaussian quadrature replaces grid scalers",
            self.truncation,
            self.scales,
        )

    def __getstate__(self) -> dict[str, Any]:
        """State for copies: a compiled kernel stays tied to the loss it was made for, so copies run eagerly."""
        state = self.__dict__.copy()
        state.pop("_amse_terms", None)
        return state

    @property
    def needs_shard_layout_info(self) -> bool:
        return True

    def _amse_terms(self, a: torch.Tensor, t: torch.Tensor, factors: torch.Tensor) -> torch.Tensor:
        """Weighted amplitude and coherence terms ``[..., 5]`` from channels ``[..., 2, grid]`` of one scale.

        Written in real arithmetic over the orientation maps, so that a compiler can fuse it.
        """
        (a_re, a_im), (t_re, t_im) = self.orientation_maps(a), self.orientation_maps(t)

        def average(x: torch.Tensor) -> torch.Tensor:
            return x @ self.area

        prediction_power = average(a_re.square() + a_im.square())
        target_power = average(t_re.square() + t_im.square())
        cross_power = average(a_re * t_re + a_im * t_im)
        amplitude_a, amplitude_b = torch.sqrt(prediction_power + self.eps), torch.sqrt(target_power + self.eps)
        amplitude = (amplitude_a - amplitude_b).square()
        coherence = (
            2
            * torch.maximum(prediction_power, target_power)
            * (1 - cross_power / (amplitude_a * amplitude_b + self.eps))
        )
        return (amplitude + coherence) * factors

    def compile_for_training(self, **options) -> None:
        """Compile the grid-point work of the loss; the spectral transforms run as they are.

        The transforms go through ``RingFFT``'s custom autograd functions and caches, which the compiler cannot
        trace, whereas the statistics are plain real arithmetic.
        """
        self._amse_terms = torch.compile(self._amse_terms, **options)

    def _orientation_scores(
        self,
        coefficients: torch.Tensor,
        target_coefficients: torch.Tensor,
        k: int,
    ) -> torch.Tensor:
        """Amplitude and coherence terms ``[..., 5]`` of the k-th selected scale, weighted over the orientations."""
        a = self._analysis_scale(coefficients, k)
        with torch.no_grad():
            t = self._analysis_scale(target_coefficients, k)
        return self._amse_terms(a, t, self.orientation_factors[k])

    def _loss_fields(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute global AMSE per leading field index for inputs ``[..., grid]``."""
        coefficients = self.sht(prediction)
        with torch.no_grad():
            target_coefficients = self.sht(target)
            target_scaling = self._lowpass(target_coefficients)
        scaling = self.lowpass_weight * ((self._lowpass(coefficients) - target_scaling).square() * self.area).sum(-1)
        total = scaling
        for k in self.active_scales:
            if self.checkpoint_scales and torch.is_grad_enabled():
                scores = checkpoint(self._orientation_scores, coefficients, target_coefficients, k, use_reentrant=False)
            else:
                scores = self._orientation_scores(coefficients, target_coefficients, k)
            total = total + scores.sum(-1)
        return total

    @staticmethod
    def _validate_inputs(pred: torch.Tensor, target: torch.Tensor, grid_dim: int | None) -> None:
        if pred.ndim != 5 or pred.shape != target.shape or pred.shape[2] != 1:
            msg = "Spherical AMSE requires matching deterministic [batch, time, 1, grid, variables] fields"
            raise ValueError(msg)
        if not pred.is_floating_point() or not target.is_floating_point():
            msg = "Spherical AMSE requires real floating-point fields"
            raise TypeError(msg)
        if not pred.shape[0] or not pred.shape[1] or not pred.shape[-1]:
            msg = "Batch, time and variable dimensions must be nonempty"
            raise ValueError(msg)
        if pred.device != target.device:
            msg = "Prediction and target must be on the same device"
            raise ValueError(msg)
        if grid_dim is not None and (not -pred.ndim <= grid_dim < pred.ndim or grid_dim % pred.ndim != TensorDim.GRID):
            msg = "Spherical AMSE requires grid_dim to select the grid axis (3 or -2)"
            raise ValueError(msg)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        squash: bool = True,
        *,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,
        grid_shard_sizes: ShardSizes = None,
        grid_dim: int | None = None,
        squash_mode: Squash_mode = "avg",
    ) -> torch.Tensor:
        """Score matching ``[B,T,1,grid,V]`` fields, redistributing grid shards.

        Time is summed (or normalized by time scalers) and batches are averaged.
        ``squash=False`` returns V scores; otherwise variables are averaged by
        default, or summed with ``squash_mode="sum"``. Spatial scalers are excluded.
        """
        self._validate_inputs(pred, target, grid_dim)
        is_sharded = grid_shard_slice is not None
        if is_sharded != (grid_shard_sizes is not None):
            msg = "grid_shard_slice and grid_shard_sizes must be provided together"
            raise ValueError(msg)
        variable_sizes = None
        if is_sharded:
            if group is None:
                msg = "Sharded spherical AMSE requires a process group"
                raise ValueError(msg)
            variable_sizes = get_shard_sizes(pred, TensorDim.VARIABLE, group)
            pred, target = (
                all_to_all_transpose(x, TensorDim.VARIABLE, variable_sizes, TensorDim.GRID, grid_shard_sizes, group)
                for x in (pred, target)
            )
        if pred.shape[3] != self.n_grid_points:
            msg = f"Expected {self.n_grid_points} native grid points, got {pred.shape[3]}"
            raise ValueError(msg)
        if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
            msg = "Spherical AMSE requires finite prediction and target fields"
            raise ValueError(msg)
        with torch.autocast(device_type=pred.device.type, enabled=False):
            p = pred.float().squeeze(2).movedim(-1, -2)
            t = target.detach().float().squeeze(2).movedim(-1, -2)
            if p.shape[-2] == 0:
                # Empty variable ranks must still join the backward collectives.
                values = pred.float().sum(dim=3, keepdim=True)
            else:
                size = self.variables_per_checkpoint or p.shape[-2]
                chunks = []
                for pc, tc in zip(p.split(size, dim=-2), t.split(size, dim=-2), strict=True):
                    if self.variables_per_checkpoint is not None and torch.is_grad_enabled():
                        value = checkpoint(self._loss_fields, pc, tc, use_reentrant=False)
                    else:
                        value = self._loss_fields(pc, tc)
                    chunks.append(value)
                values = torch.cat(chunks, dim=-1).unsqueeze(2).unsqueeze(3)
        if variable_sizes is not None:
            values = gather_tensor(values, TensorDim.VARIABLE, variable_sizes, group)
        values = _scale_global_scores(self, values, scaler_indices, without_scalers)
        # Every rank now holds complete scores; another group reduction would double-count them.
        return self.reduce(values, squash=squash, squash_mode=squash_mode, group=None)
