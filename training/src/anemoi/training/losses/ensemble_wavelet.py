# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Local Riesz and global directional spherical-wavelet energy scores."""

import math
from abc import ABC
from abc import abstractmethod
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any
from typing import Literal

import einops
import torch
from torch.distributed.distributed_c10d import ProcessGroup
from torch.utils.checkpoint import checkpoint

from anemoi.models.distributed.graph import all_to_all_transpose
from anemoi.models.distributed.graph import gather_tensor
from anemoi.models.distributed.shapes import ShardSizes
from anemoi.models.distributed.shapes import get_shard_sizes
from anemoi.models.layers.spectral_transforms import octahedral_lons_per_lat
from anemoi.models.layers.spectral_transforms import reduced_gaussian_lons_per_lat
from anemoi.models.layers.spherical_wavelets import ComplexDirectionalSphericalWaveletTransform
from anemoi.models.layers.spherical_wavelets import RieszStructureTensor
from anemoi.models.layers.spherical_wavelets import scale_degree_ranges
from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.base import Squash_mode
from anemoi.training.losses.deterministic_wavelet import _scale_global_scores
from anemoi.training.losses.deterministic_wavelet import _wavelet_scale_weights
from anemoi.training.utils.enums import TensorDim

# Stabilize Riesz square roots and bound directional coherence denominators and square-root gradients.
_TINY = 1e-12


def _grid_lons_per_lat(transform: str, grid: str | None, nlat: int | None, nlon: int | None) -> list[int]:
    """Number of points on each latitude ring of the data grid, from pole to pole."""
    if transform == "reduced_sht":
        if grid is None:
            msg = "The 'reduced_sht' transform needs the name of the grid, e.g. grid: n320."
            raise ValueError(msg)
        return reduced_gaussian_lons_per_lat(grid)
    if nlat is None:
        msg = f"The '{transform}' transform needs the number of latitudes, nlat."
        raise ValueError(msg)
    if transform == "octahedral_sht":
        return octahedral_lons_per_lat(nlat)
    if transform == "regular_sht":
        return [2 * nlat if nlon is None else nlon] * nlat
    msg = f"Unknown transform '{transform}'; use 'reduced_sht', 'octahedral_sht' or 'regular_sht'."
    raise ValueError(msg)


def _grid_to_variable_fields(
    pred: torch.Tensor,
    target: torch.Tensor,
    grid_dim: int,
    grid_shard_sizes: list[int],
    group: ProcessGroup,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Redistribute grid shards so each rank holds whole fields for some variables."""
    variable_sizes = get_shard_sizes(pred, TensorDim.VARIABLE, group)
    pred, target = (
        all_to_all_transpose(tensor, TensorDim.VARIABLE, variable_sizes, grid_dim, grid_shard_sizes, group)
        for tensor in (pred, target)
    )
    return pred, target, variable_sizes


def _apply_variable_chunks(
    score: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    pred: torch.Tensor,
    target: torch.Tensor,
    size: int,
) -> torch.Tensor:
    """Apply a local score, optionally wrapped in checkpointing, to variable groups."""
    groups = zip(pred.split(size, dim=2), target.split(size, dim=2), strict=True)
    return torch.cat([score(p, t) for p, t in groups], dim=2)


class SphericalWaveletRieszEnergyScore(BaseLoss):
    """Energy score of the local amount and direction of structure at wavelet scales.

    At each chosen scale and grid point, ``RieszStructureTensor`` gives J_ee, J_nn and J_en: the structure
    tensor of the scale's Riesz pair, smoothed over a few wavelengths. From them

        v = ( sqrt(E), (J_ee - J_nn) / sqrt(E + floor), 2 J_en / sqrt(E + floor) ),   E = J_ee + J_nn.

    - sqrt(E) is the amount of structure at that scale around the point.
    - The other two entries point along twice the angle of the prevailing direction across the crests. Their
      length is sqrt(E) times how strongly the crests line up (0 to 1).
    - The floor is ``direction_floor`` times the field's area-weighted mean E, so very weak structure has
      little say in the direction. Each member and the target use their own floor. It is the same function of
      the field for all of them, so the score stays proper.

    The loss is the energy score of v over the members at each point, added over the scales with their
    weights, then scaled and reduced like the CRPS. It rewards the right amount of structure at each scale,
    lined up the right way, and tolerates small shifts in the position of each crest. The transforms need the
    whole grid: on a sharded grid the fields are spread over the variables for the transforms and back
    afterwards.

    Each point has its own energy score, over the vector v, so the score is proper for the distribution of
    the structure statistics at each point (Gneiting & Raftery 2007). It does not score how those statistics
    are correlated between points, nor the phase of the crests, which is what the structure tensor discards.
    The smoothing is what gives it the tolerance to shifts. The tensor of the Riesz pair follows the monogenic
    signal of Felsberg & Sommer (2001).

    The finest scale lies mostly beyond the truncation; give it weight 0.

    For best results, train with ``training.float32_matmul_precision: highest``.

    - With TF32 matrix products (the default "high") the transforms keep only about three digits. On real fields
      at O640 the gradient is then about 1 % off, and 13 % for precipitation.
    - Full float32 keeps it within about 1e-5 for most fields. For smooth fields such as z500 the finest scales
      come close to what float32 itself resolves (0.5 %).
    """

    def __init__(
        self,
        transform: Literal["reduced_sht", "octahedral_sht", "regular_sht"],
        scale_weights: list[float],
        *,
        truncation: int | None = None,
        smoothing_octaves: int = 3,
        direction_floor: float = 0.01,
        fair: bool = True,
        grid: Literal["n320", "N320"] | None = None,
        nlat: int | None = None,
        nlon: int | None = None,
        checkpoint_scales: bool = False,
        variables_per_checkpoint: int | None = None,
        ignore_nans: bool = False,
        no_autocast: bool = True,
    ) -> None:
        """Initialise the wavelet energy score.

        Parameters
        ----------
        transform : {"reduced_sht", "octahedral_sht", "regular_sht"}
            Layout of the data grid. All three use Gaussian latitudes, ordered ring by ring from north to south.
        scale_weights : list[float]
            Weight of each wavelet scale, from the largest; scale j covers 2^(j - 1) < l < 2^(j + 1). Scales with
            weight 0 are not computed.
        truncation : int, optional
            Highest total wavenumber. Defaults to nlat // 2 - 1.
        smoothing_octaves : int
            How many octaves below its own scale each structure tensor is smoothed. Default 3.
        direction_floor : float
            Floor under E in the direction entries, relative to the field's mean E. Default 0.01.
        fair : bool
            Use the fair (unbiased) energy score. Default True.
        grid : str, optional
            Name of the reduced Gaussian grid, for ``reduced_sht`` (only "n320").
        nlat : int, optional
            Number of latitudes, for ``octahedral_sht`` and ``regular_sht``.
        nlon : int, optional
            Number of longitudes, for ``regular_sht``. Defaults to 2 * nlat.
        checkpoint_scales : bool
            Recompute each scale in the backward pass, keeping the values of one scale in memory at a time. Lowers
            the peak memory and takes longer. Default False.
        variables_per_checkpoint : int, optional
            Split the variables into groups of this size and recompute each group of each scale in the backward
            pass. This includes what ``checkpoint_scales`` does and lowers the peak memory further. Each group adds
            a fixed time, so very small groups are slow with many variables. Default None: no groups.
        ignore_nans : bool
            Must be False: the transforms cannot handle missing values.
        no_autocast : bool
            Must be True: the transforms and the score always run in float32.
        """
        if ignore_nans:
            msg = "SphericalWaveletRieszEnergyScore cannot handle missing values; ignore_nans must be False."
            raise ValueError(msg)
        if not no_autocast:
            msg = "SphericalWaveletRieszEnergyScore always runs in float32; no_autocast must be True."
            raise ValueError(msg)
        if direction_floor <= 0.0:
            msg = f"direction_floor must be positive, got {direction_floor}."
            raise ValueError(msg)
        if variables_per_checkpoint is not None and variables_per_checkpoint < 1:
            msg = f"variables_per_checkpoint must be at least 1, got {variables_per_checkpoint}."
            raise ValueError(msg)
        super().__init__(ignore_nans=ignore_nans)

        lons_per_lat = _grid_lons_per_lat(transform, grid, nlat, nlon)
        truncation = len(lons_per_lat) // 2 - 1 if truncation is None else truncation
        ranges = scale_degree_ranges(truncation)
        if len(scale_weights) != len(ranges):
            msg = (
                f"scale_weights needs one weight per wavelet scale: {len(ranges)} scales at T{truncation}, "
                f"covering degrees {ranges} from the largest; got {len(scale_weights)}."
            )
            raise ValueError(msg)
        if any(weight < 0.0 for weight in scale_weights) or not any(weight > 0.0 for weight in scale_weights):
            msg = f"scale_weights must be at least 0, with at least one above 0; got {scale_weights}."
            raise ValueError(msg)

        scales = [j for j, weight in enumerate(scale_weights) if weight > 0.0]
        self.structure = RieszStructureTensor(lons_per_lat, truncation, scales, smoothing_octaves=smoothing_octaves)
        self.weights = [float(scale_weights[j]) for j in scales]
        self.direction_floor = direction_floor
        self.checkpoint_scales = checkpoint_scales
        self.variables_per_checkpoint = variables_per_checkpoint
        self.fair = fair

    @property
    def needs_shard_layout_info(self) -> bool:
        return True

    @property
    def name(self) -> str:
        prefix = "f" if self.fair else ""
        return f"{prefix}wavelet_energy_score"

    def structure_vectors(self, tensor: torch.Tensor) -> torch.Tensor:
        """Vectors v ``[..., 3, grid]`` from J_ee, J_nn and J_en ``[..., 3, grid]``, see the class description."""
        j_ee, j_nn, j_en = tensor.unbind(-2)
        energy = (j_ee + j_nn).clamp_min(0.0)
        floor = self.direction_floor * (energy * self.structure.area.to(energy.dtype)).sum(-1, keepdim=True)
        direction_scale = (energy + floor + _TINY).rsqrt()
        return torch.stack(
            [(energy + _TINY).sqrt(), (j_ee - j_nn) * direction_scale, 2.0 * j_en * direction_scale],
            dim=-2,
        )

    def energy_score(self, members: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Energy score ``[..., grid]`` of member vectors ``[..., e, 3, grid]`` against ``[..., 1, 3, grid]``."""

        def length(x: torch.Tensor) -> torch.Tensor:
            return (x.square().sum(-2) + _TINY).sqrt()

        ensemble_size = members.shape[-3]
        skill = length(members - target).mean(-2)
        spread = torch.zeros_like(skill)
        for member in range(ensemble_size - 1):
            spread = spread + length(members[..., member : member + 1, :, :] - members[..., member + 1 :, :, :]).sum(-2)
        pair_coefficient = 1.0 / (ensemble_size * (ensemble_size - 1)) if self.fair else 1.0 / ensemble_size**2
        return skill - pair_coefficient * spread

    def compile_for_training(self, **options) -> None:
        """Compile the grid-point work of the loss; the spectral transforms run as they are."""
        self._products = torch.compile(self._products, **options)
        self._score_from_smoothed = torch.compile(self._score_from_smoothed, **options)

    def _products(self, pair: torch.Tensor, east: torch.Tensor, north: torch.Tensor) -> torch.Tensor:
        return self.structure.products(pair, east, north)

    def _score_from_smoothed(
        self,
        smoothed: torch.Tensor,
        target_vectors: torch.Tensor,
        east: torch.Tensor,
        north: torch.Tensor,
    ) -> torch.Tensor:
        vectors = self.structure_vectors(self.structure.read_tensor(smoothed, east, north))
        return self.energy_score(vectors, target_vectors)

    def _score_of_scale(self, coeffs: torch.Tensor, target_vectors: torch.Tensor, k: int) -> torch.Tensor:
        """Energy scores ``[..., grid]`` at the k-th chosen scale, from the members' coefficients."""
        dtype = coeffs.real.dtype
        east, north = self.structure.east.to(dtype), self.structure.north.to(dtype)
        products = self._products(self.structure.riesz_pair(coeffs, k), east, north)
        return self._score_from_smoothed(self.structure.smooth(products, k), target_vectors, east, north)

    def _checkpointed_score_of_scale(self, coeffs: torch.Tensor, target_vectors: torch.Tensor, k: int) -> torch.Tensor:
        return checkpoint(
            self._score_of_scale,
            coeffs,
            target_vectors,
            k,
            use_reentrant=False,
            preserve_rng_state=False,
        )

    def _arranged_score_of_scale(self, coeffs: torch.Tensor, target_vectors: torch.Tensor, k: int) -> torch.Tensor:
        """Energy scores ``[b, t, v, grid]`` at the k-th chosen scale, in checkpoints if the loss is set to use them."""
        size = self.variables_per_checkpoint
        if size is not None:
            return _apply_variable_chunks(partial(self._checkpointed_score_of_scale, k=k), coeffs, target_vectors, size)
        if self.checkpoint_scales:
            return self._checkpointed_score_of_scale(coeffs, target_vectors, k)
        return self._score_of_scale(coeffs, target_vectors, k)

    def _target_vectors(self, target: torch.Tensor) -> list[torch.Tensor]:
        """Vectors of the target ``[b, t, v, 1, 3, grid]``, one tensor per chosen scale."""
        coeffs = self.structure.coefficients(target.float())
        return [self.structure_vectors(self.structure.tensor(coeffs, k)) for k in range(len(self.weights))]

    def point_scores(self, y_pred: torch.Tensor, y_target: torch.Tensor) -> torch.Tensor:
        """Weighted wavelet energy scores at each grid point, ``[b, t, 1, grid, v]``, on the full grid."""
        if self.fair and y_pred.shape[2] < 2:
            msg = "The fair SphericalWaveletRieszEnergyScore needs at least two ensemble members."
            raise ValueError(msg)
        if y_pred.shape[-1] == 0:
            # On a sharded grid a rank can end up with no variables. It still has to take part in the exchange back
            # and in the backward pass, so it returns an empty score that is a view of the prediction.
            return y_pred[:, :, :1]
        pred = einops.rearrange(y_pred, "b t e g v -> b t v e g")
        target = einops.rearrange(y_target, "b t 1 g v -> b t v 1 g")
        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            # The target goes through the transforms on its own, hence nothing about it is kept for the backward pass.
            target_vectors = self._target_vectors(target)
            coeffs = self.structure.coefficients(pred.float())
            scores = 0.0
            for k, weight in enumerate(self.weights):
                scores = scores + weight * self._arranged_score_of_scale(coeffs, target_vectors[k], k)
        return einops.rearrange(scores, "b t v g -> b t 1 g v")

    def forward(
        self,
        y_pred: torch.Tensor,
        y_target: torch.Tensor,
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
        is_sharded = grid_shard_slice is not None
        if is_sharded:
            if grid_shard_sizes is None or group is None:
                msg = "SphericalWaveletRieszEnergyScore on a sharded grid needs grid_shard_sizes and the process group."
                raise ValueError(msg)
            # Spread the fields over the variables, so each rank holds whole fields.
            grid_dim = TensorDim.GRID if grid_dim is None else grid_dim
            y_pred, y_target, variable_shard_sizes = _grid_to_variable_fields(
                y_pred,
                y_target,
                grid_dim,
                grid_shard_sizes,
                group,
            )

        n_grid_points = self.structure.sht.n_grid_points
        if y_pred.shape[TensorDim.GRID] != n_grid_points:
            msg = (
                f"SphericalWaveletRieszEnergyScore expects {n_grid_points} grid points, "
                f"got {y_pred.shape[TensorDim.GRID]}."
            )
            raise ValueError(msg)
        scores = self.point_scores(y_pred, y_target)

        if is_sharded:
            # Back to the grid layout, so the node weights of this rank's points apply.
            scores = all_to_all_transpose(
                scores,
                grid_dim,
                grid_shard_sizes,
                TensorDim.VARIABLE,
                variable_shard_sizes,
                group,
            )

        scores = self.scale(scores, scaler_indices, without_scalers=without_scalers, grid_shard_slice=grid_shard_slice)
        return self.reduce(scores, squash=squash, squash_mode=squash_mode, group=group if is_sharded else None)


# Preserve existing Python imports, YAML targets and pickled class lookups.
WaveletEnergyScoreLoss = SphericalWaveletRieszEnergyScore


def _safe_sqrt(x: torch.Tensor) -> torch.Tensor:
    """Exact square root with finite gradients below the ``_TINY`` input floor."""
    exact = torch.sqrt(torch.clamp_min(x, 0.0))
    finite_x = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
    clipped_root = torch.sqrt(torch.clamp_min(finite_x, _TINY))
    surrogate = torch.where(
        finite_x >= _TINY,
        clipped_root,
        math.sqrt(_TINY) + (finite_x - _TINY) / (2.0 * math.sqrt(_TINY)),
    )
    return exact.detach() + (surrogate - surrogate.detach())


@dataclass
class _EnergyScoreStatistics:
    """Feature-space norms and Gram matrices with arbitrary leading dimensions."""

    norm_sq_pred: torch.Tensor
    norm_sq_tgt: torch.Tensor
    gram_mm: torch.Tensor
    cross_mt: torch.Tensor


def _almost_fair_energy_score(stats: _EnergyScoreStatistics, alpha: float) -> torch.Tensor:
    """Compute an almost-fair score without spatial member-pair tensors."""
    members = stats.norm_sq_pred.shape[-1]
    if members <= 1:
        msg = f"Ensemble size must be > 1 for energy score, got M={members}."
        raise ValueError(msg)
    d2_mm = torch.clamp_min(
        stats.norm_sq_pred.unsqueeze(-1) + stats.norm_sq_pred.unsqueeze(-2) - 2.0 * stats.gram_mm,
        0.0,
    )
    d2_mt = torch.clamp_min(stats.norm_sq_pred + stats.norm_sq_tgt.unsqueeze(-1) - 2.0 * stats.cross_mt, 0.0)
    diagonal = torch.eye(members, dtype=torch.bool, device=d2_mm.device)
    d_mm = _safe_sqrt(d2_mm).masked_fill(diagonal, 0.0)
    d_mt = _safe_sqrt(d2_mt)
    epsilon = (1.0 - alpha) / members
    coefficient = 1.0 / (2.0 * members * (members - 1))
    return coefficient * (2.0 * (members - 1) * d_mt.sum(-1) - (1.0 - epsilon) * d_mm.sum((-2, -1)))


def _statistics(pred: torch.Tensor, target: torch.Tensor) -> _EnergyScoreStatistics:
    """Contract features ``[..., members, features]`` and ``[..., features]``."""
    gram_mm = pred @ pred.transpose(-1, -2)
    return _EnergyScoreStatistics(
        norm_sq_pred=gram_mm.diagonal(dim1=-2, dim2=-1),
        norm_sq_tgt=(target.unsqueeze(-2) @ target.unsqueeze(-1)).squeeze(-1).squeeze(-1),
        gram_mm=gram_mm,
        cross_mt=(pred @ target.unsqueeze(-1)).squeeze(-1),
    )


def _fused_statistics(pred: torch.Tensor, target: torch.Tensor) -> _EnergyScoreStatistics:
    """The same contractions as ``_statistics``, written as products and sums for a compiler to fuse.

    The features are millions long and there are only a few members, which is the shape cuBLAS handles with
    small-N GEMV kernels that run far below memory bandwidth. As one fused reduction, the features are read once.
    Run eagerly this would build a ``[..., members, members, features]`` tensor, so use it in compiled code only.
    """
    gram_mm = (pred.unsqueeze(-2) * pred.unsqueeze(-3)).sum(-1)
    return _EnergyScoreStatistics(
        norm_sq_pred=gram_mm.diagonal(dim1=-2, dim2=-1),
        norm_sq_tgt=target.square().sum(-1),
        gram_mm=gram_mm,
        cross_mt=(pred * target.unsqueeze(-2)).sum(-1),
    )


class _BaseSphericalWaveletEnergyScore(ComplexDirectionalSphericalWaveletTransform, BaseLoss, ABC):
    def __init__(
        self,
        *,
        scale_weights: Sequence[float],
        transform: Literal["octahedral_sht", "reduced_sht"] = "octahedral_sht",
        nlat: int = 192,
        grid: str | None = None,
        truncation: int | None = None,
        lowpass_weight: float = 1.0,
        amp_weight: float = 1.0,
        coh_weight: float = 1.0,
        tau: float = 0.15,
        alpha: float = 0.95,
        variables_per_checkpoint: int | None = None,
        checkpoint_scales: bool = False,
        ignore_nans: bool = False,
        no_autocast: bool = True,
    ) -> None:
        if ignore_nans:
            msg = "Spherical ensemble losses require complete finite fields; ignore_nans must be False"
            raise ValueError(msg)
        if not no_autocast:
            msg = "Spherical ensemble losses always compute in float32; no_autocast must be True"
            raise ValueError(msg)
        for name, value in {
            "lowpass_weight": lowpass_weight,
            "amp_weight": amp_weight,
            "coh_weight": coh_weight,
        }.items():
            if not math.isfinite(value) or value < 0:
                msg = f"{name} must be finite and nonnegative"
                raise ValueError(msg)
        if not math.isfinite(tau) or tau <= 0:
            msg = "tau must be finite and positive"
            raise ValueError(msg)
        if not math.isfinite(alpha) or not 0 <= alpha <= 1:
            msg = "alpha must be finite and between 0 and 1"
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
        self.register_buffer("weights", weights[j_min:])
        # Bands with weight 0 do not contribute, so they are not analysed.
        self.active_scales = [k for k, weight in enumerate(weights[j_min:].tolist()) if weight > 0.0]
        self.register_buffer("active_weights", weights[j_min:][self.active_scales], persistent=False)
        self.lowpass_weight = float(lowpass_weight)
        self.amp_weight = float(amp_weight)
        self.coh_weight = float(coh_weight)
        self.tau = float(tau)
        self.alpha = float(alpha)
        self.no_autocast = True
        self.variables_per_checkpoint = variables_per_checkpoint
        self.checkpoint_scales = checkpoint_scales
        self.fused_statistics = False

    def __getstate__(self) -> dict[str, Any]:
        """State for copies: a compiled kernel stays tied to the loss it was made for, so copies run eagerly.

        ``copy.deepcopy`` keeps a function as it is, and the compiled ``_scale_statistics`` is bound to the original
        loss. A copy, such as the one the loss plots make, would then run the original's kernel, with its buffers
        and its compile state. Without the kernel the copy uses the method of the class, and the fused sums, which
        are for compiled code only, are switched off.
        """
        state = self.__dict__.copy()
        state.pop("_scale_statistics", None)
        state["fused_statistics"] = False
        return state

    @property
    def needs_shard_layout_info(self) -> bool:
        return True

    def _scale_statistics(
        self,
        channels: torch.Tensor,
        target_channels: torch.Tensor,
        root_area: torch.Tensor,
    ) -> _EnergyScoreStatistics:
        """Contract orientation-map embeddings without concatenating large feature tensors."""
        # The nonlinear gate acts on orientation maps, not scalar/spin channels. The maps are kept as real and
        # imaginary parts: compilers fuse real arithmetic, but run complex tensors through the eager kernels.
        orientation_weight = 2 * math.pi / self.orientation_phases.shape[0]

        def features(channels_: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            re, im = self.orientation_maps(channels_)
            power = re.square() + im.square()
            amplitude = _safe_sqrt(power @ self.area)
            magnitude = _safe_sqrt(power).clamp_min(_TINY)
            scale = -torch.expm1(-(power / self.tau**2)) / magnitude * root_area
            # Each orientation's real and imaginary maps are consecutive, as in the complex view of the maps.
            return amplitude, torch.stack((re * scale, im * scale), dim=-2).flatten(-3)

        amp_pred, coh_pred = features(channels)
        amp_target, coh_target = features(target_channels)
        statistics = _fused_statistics if self.fused_statistics else _statistics
        amplitude = statistics(amp_pred, amp_target)
        coherence = statistics(coh_pred, coh_target)
        amp_weight = orientation_weight * self.amp_weight**2
        coh_weight = orientation_weight * self.coh_weight**2
        return _EnergyScoreStatistics(
            norm_sq_pred=amp_weight * amplitude.norm_sq_pred + coh_weight * coherence.norm_sq_pred,
            norm_sq_tgt=amp_weight * amplitude.norm_sq_tgt + coh_weight * coherence.norm_sq_tgt,
            gram_mm=amp_weight * amplitude.gram_mm + coh_weight * coherence.gram_mm,
            cross_mt=amp_weight * amplitude.cross_mt + coh_weight * coherence.cross_mt,
        )

    def compile_for_training(self, **options) -> None:
        """Compile the grid-point work of the statistics; the spectral transforms run as they are.

        The transforms go through ``RingFFT``'s custom autograd functions and caches, which the compiler cannot
        trace, whereas the statistics are plain real arithmetic.
        """
        # cuBLAS runs the products of the huge feature vectors far below memory bandwidth; fused, they are one
        # reduction. Eagerly that would need a much larger tensor, so it is only switched on for compiled code.
        self.fused_statistics = True
        self._scale_statistics = torch.compile(self._scale_statistics, **options)

    def _scale_block(
        self,
        coefficients: torch.Tensor,
        target_coefficients: torch.Tensor,
        k: int,
    ) -> tuple[torch.Tensor, ...]:
        """Statistics of the k-th selected scale, from the coefficients of the members and of the target."""
        channels = self._analysis_scale(coefficients, k)
        with torch.no_grad():
            target_channels = self._analysis_scale(target_coefficients, k)
        stats = self._scale_statistics(channels, target_channels, self.area.sqrt())
        return stats.norm_sq_pred, stats.norm_sq_tgt, stats.gram_mm, stats.cross_mt

    def _loss_fields(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Score fields ``[B,T,V,M,grid]`` against ``[B,T,V,grid]``."""
        coefficients = self.sht(pred)
        with torch.no_grad():
            target_coefficients = self.sht(target)
            target_lowpass = self._lowpass(target_coefficients)
        lowpass = self._lowpass(coefficients)
        lowpass_weights = self.lowpass_weight * self.area.sqrt()
        components = [_statistics(lowpass * lowpass_weights, target_lowpass * lowpass_weights)]
        for k in self.active_scales:
            if self.checkpoint_scales and torch.is_grad_enabled():
                block = checkpoint(
                    self._scale_block,
                    coefficients,
                    target_coefficients,
                    k,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                block = self._scale_block(coefficients, target_coefficients, k)
            components.append(_EnergyScoreStatistics(*block))
        stacked = _EnergyScoreStatistics(
            norm_sq_pred=torch.stack([c.norm_sq_pred for c in components], dim=0),
            norm_sq_tgt=torch.stack([c.norm_sq_tgt for c in components], dim=0),
            gram_mm=torch.stack([c.gram_mm for c in components], dim=0),
            cross_mt=torch.stack([c.cross_mt for c in components], dim=0),
        )
        return self._score_components(stacked)

    @abstractmethod
    def _score_components(self, components: _EnergyScoreStatistics) -> torch.Tensor:
        """Combine low-pass and scale statistics into scores ``[B,T,V]``."""

    @staticmethod
    def _validate_inputs(pred: torch.Tensor, target: torch.Tensor, grid_dim: int | None) -> None:
        if pred.ndim != 5 or target.ndim != 5:
            msg = "Expected [batch, time, members, grid, variables] predictions and targets"
            raise ValueError(msg)
        if pred.shape[2] <= 1:
            msg = "Spherical ensemble energy scores require at least two ensemble members"
            raise ValueError(msg)
        if target.shape[2] != 1 or pred.shape[:2] + pred.shape[3:] != target.shape[:2] + target.shape[3:]:
            msg = "Target must match prediction batch, time, grid and variables with one member"
            raise ValueError(msg)
        if not pred.shape[0] or not pred.shape[1] or not pred.shape[-1]:
            msg = "Batch, time and variable dimensions must be nonempty"
            raise ValueError(msg)
        if not pred.is_floating_point() or not target.is_floating_point():
            msg = "Spherical ensemble losses require real floating-point fields"
            raise TypeError(msg)
        if pred.device != target.device:
            msg = "Prediction and target must be on the same device"
            raise ValueError(msg)
        if grid_dim is not None and (not -pred.ndim <= grid_dim < pred.ndim or grid_dim % pred.ndim != TensorDim.GRID):
            msg = "grid_dim must select the grid axis (3 or -2)"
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
        squash_mode: Squash_mode = "sum",
    ) -> torch.Tensor:
        """Score predictions ``[B,T,M,grid,V]`` against a singleton-member target.

        Targets may omit the member axis. Grid shards are redistributed into
        whole fields, then variable scores are gathered before applying non-grid
        scalers. Variables are summed by default, unlike AMSE's default average.
        Nonfinite fields propagate into the score; no tensor-dependent finite
        scan is performed, so callers must supply finite, complete fields.
        """
        if target.ndim == 4:
            target = target.unsqueeze(2)
        self._validate_inputs(pred, target, grid_dim)
        is_sharded = grid_shard_slice is not None
        if is_sharded != (grid_shard_sizes is not None):
            msg = "grid_shard_slice and grid_shard_sizes must be provided together"
            raise ValueError(msg)
        variable_sizes = None
        if is_sharded:
            if group is None or grid_shard_sizes is None:
                msg = "Grid-sharded spherical ensemble losses require a process group"
                raise ValueError(msg)
            pred, target, variable_sizes = _grid_to_variable_fields(
                pred,
                target.detach(),
                TensorDim.GRID,
                grid_shard_sizes,
                group,
            )
        if pred.shape[3] != self.n_grid_points:
            msg = f"Expected {self.n_grid_points} native grid points, got {pred.shape[3]}"
            raise ValueError(msg)
        with torch.autocast(device_type=pred.device.type, enabled=False):
            p = pred.float().permute(0, 1, 4, 2, 3)
            t = target.detach().float().squeeze(2).movedim(-1, -2)
            if p.shape[2] == 0:
                # Empty variable ranks must still join the backward collectives.
                values = pred.float().sum(dim=(2, 3), keepdim=True)
            else:
                size = self.variables_per_checkpoint or p.shape[2]
                score = self._loss_fields
                if self.variables_per_checkpoint is not None and torch.is_grad_enabled():
                    score = partial(checkpoint, self._loss_fields, use_reentrant=False)
                values = _apply_variable_chunks(score, p, t, size).unsqueeze(2).unsqueeze(3)
        if variable_sizes is not None:
            values = gather_tensor(values, TensorDim.VARIABLE, variable_sizes, group)
        values = _scale_global_scores(self, values, scaler_indices, without_scalers)
        return self.reduce(values, squash=squash, squash_mode=squash_mode, group=None)


class SphericalWaveletJointEnergyScore(_BaseSphericalWaveletEnergyScore):
    """Almost-fair energy score in a joint directional spherical-wavelet embedding.

    For a field f, let s_f[p] be its complementary low-pass map and w_f[j,o,p]
    its complex directional wavelet coefficient at scale j, orientation o and
    grid point p. The five orientations are sampled at angles 2*pi*o/5.
    With normalized Gaussian area weights a[p], the amplitude and coherence
    features are::

        A_f[j,o] = sqrt(sum_p a[p] * |w_f[j,o,p]|**2)
        C_f[j,o,p] = (1 - exp(-|w|**2 / tau**2)) * w / max(|w|, _TINY)

    Here w = w_f[j,o,p] and the shared numerical stabilizer ``_TINY`` is 1e-12.

    - A is the global RMS amplitude at each scale and orientation: it measures
      the amount of structure without retaining the coefficient's spatial phase.
    - C retains the complex phase and spatial arrangement. The gate suppresses
      weak coefficients and approaches one for strong coefficients; the
      denominator prevents division by zero.
    - Complex features are represented by their real and imaginary parts, so
      their Euclidean squared distance is the squared complex modulus.

    For two fields f and h, define the low-pass and per-band distances by::

        d_0(f,h)**2 = lowpass_weight**2 * sum_p a[p] * (s_f[p] - s_h[p])**2
        d_j(f,h)**2 = (2*pi/5) * sum_o (
            amp_weight**2 * (A_f[j,o] - A_h[j,o])**2
            + coh_weight**2 * sum_p a[p] * |C_f[j,o,p] - C_h[j,o,p]|**2
        )
        d_joint(f,h) = sqrt(d_0(f,h)**2 + sum_j scale_weights[j] * d_j(f,h)**2)

    Thus feature multipliers ``lowpass_weight``, ``amp_weight`` and
    ``coh_weight`` are squared inside the distance, whereas ``scale_weights``
    multiply squared band distances directly. Weights index every band from
    j=0; the first positive weight determines the internal ``J_min``.
    Leading zero bands enter s_f; later zero weights disable individual
    bands without moving them into the low pass. These are Euclidean distances
    in one fixed concatenated embedding, not the deterministic AMSE
    dissimilarity.

    For M >= 2 ensemble members f_i and observation y, the loss is
    ES_alpha(d_joint), where the second sum is over unordered member pairs::

        ES_alpha(d) = sum_i d(f_i,y) / M
                      - (1 - (1-alpha)/M) * sum_{i<k} d(f_i,f_k) / (M*(M-1))

    The first term rewards proximity to the observation; the subtracted
    member-pair term rewards ensemble spread. ``alpha=1`` gives the fair score
    and ``alpha=0`` the empirical score. Norms and Gram matrices avoid
    constructing spatial member-pair tensors. Squared distances are clamped
    nonnegative against roundoff; square-root gradients use ``_TINY`` as their
    squared-input floor without adding it to the forward distances.

    Propriety: each ES_alpha is the energy score of Gneiting & Raftery (2007) in a fixed feature space, with
    Euclidean distance. For alpha=1 it is the fair version of Ferro (2014); alpha<1 is the almost-fair
    version of Lang et al. (2024). The energy score is strictly proper on feature vectors, so it is proper
    for fields too, but only strictly so for the part of the field that the features determine. Zero-weight
    bands, ``coh_weight=0`` and harmonics above the truncation are invisible to it. Only the amplitude
    features ignore phase: the coherence features keep it, so the score is sensitive to the position of
    structures, unlike the Riesz energy score.

    "Joint" refers to bands and feature types, not variables or output times:
    each variable/time field is scored separately. Gaussian quadrature already
    integrates the grid, so grid scalers are excluded; variable/time scalers
    apply to the completed scores. Variables are summed by default.

    Geometry options match ``SphericalWaveletAMSELoss``. Computation always uses
    float32/complex64 and requires finite complete fields. Grid-sharded inputs
    are redistributed into whole fields before analysis.
    ``variables_per_checkpoint`` optionally bounds the transformed variable
    batch without changing the objective.

    Parameters
    ----------
    scale_weights : sequence of float
        Finite nonnegative squared-distance weights for every dyadic band from
        j=0 through ceil(log2(truncation)), with at least one positive weight.
        Leading zeros determine the low-pass cutoff.
    **kwargs : Any
        Geometry, feature weights, positive ``tau`` (default 0.15), ``alpha``
        (default 0.95), and checkpointing options of the shared implementation.
        ``variables_per_checkpoint`` recomputes groups of variables in the backward pass, and ``checkpoint_scales``
        recomputes each scale, so that one scale of the transforms is kept in memory at a time. Both lower the
        peak memory and take longer. Bands with weight 0 are not computed.
        ``tau`` is absolute, in the units of the normalised field: where
        |w| << tau, as in the finest bands, the coherence feature is
        w * |w| / tau**2 rather than a unit phase.

    References
    ----------
    - Gneiting & Raftery (2007), "Strictly Proper Scoring Rules, Prediction, and Estimation", J. Am. Stat.
      Assoc. 102, 359. doi:10.1198/016214506000001437
    - Ferro (2014), "Fair scores for ensemble forecasts", Q. J. R. Meteorol. Soc. 140, 1917.
      doi:10.1002/qj.2270
    - Lang et al. (2024), "AIFS-CRPS: Ensemble forecasting using a model trained with a loss function based on the
      continuous ranked probability score". arXiv:2412.15832
    - Subich et al. (2025), arXiv:2501.19374, for the amplitude and coherence split.
    """

    name = "spherical_wavelet_joint_energy_score"

    def _score_components(self, components: _EnergyScoreStatistics) -> torch.Tensor:
        weights = torch.cat((self.active_weights.new_ones(1), self.active_weights))

        def combine(x: torch.Tensor) -> torch.Tensor:
            return (x * weights.reshape((-1,) + (1,) * (x.ndim - 1))).sum(0)

        return _almost_fair_energy_score(
            _EnergyScoreStatistics(
                norm_sq_pred=combine(components.norm_sq_pred),
                norm_sq_tgt=combine(components.norm_sq_tgt),
                gram_mm=combine(components.gram_mm),
                cross_mt=combine(components.cross_mt),
            ),
            self.alpha,
        )


class SphericalWaveletPerScaleEnergyScore(_BaseSphericalWaveletEnergyScore):
    """Sum of almost-fair energy scores for the low pass and each directional band.

    Use the same amplitude/coherence features, Gaussian quadrature and
    low-pass/band distances d_0 and d_j as
    ``SphericalWaveletJointEnergyScore``. The difference is where the scales
    are combined: compute an ensemble energy score in each feature block
    first, then add those completed scores::

        loss = lowpass_score_weight * ES_alpha(d_0)
               + sum_j scale_weights[j] * ES_alpha(d_j)

    For M >= 2 members f_i and observation y, each block uses::

        ES_alpha(d) = sum_i d(f_i,y) / M
                      - (1 - (1-alpha)/M) * sum_{i<k} d(f_i,f_k) / (M*(M-1))

    The member-pair sum is unordered. ``alpha=1`` gives the fair score,
    ``alpha=0`` the empirical score, and the default 0.95 an almost-fair score.

    - ``lowpass_weight``, ``amp_weight`` and ``coh_weight`` still multiply
      features, so they act inside each block's Euclidean norm.
    - ``lowpass_score_weight`` and ``scale_weights`` multiply completed
      scores outside the square roots. They are nonnegative, with at least
      one positive band weight. Band weights start at j=0; leading zero
      bands enter the low pass and determine the internal ``J_min``.
      Subsequent zeros disable bands without moving them into the low pass.
    - Amplitude and coherence remain joint within each band. Unlike the
      joint loss, a single distance does not trade contributions across bands
      before the square root. In general, a weighted sum of energy scores
      is not the energy score of a weighted concatenated embedding.

    Each block is an energy score in its own feature space, so each is proper
    and so is their nonnegative weighted sum (Gneiting & Raftery 2007). It is
    not the energy score of any single embedding, and the blocks are weighted
    after the square root.

    Each variable/time field is scored separately; variable/time scalers apply
    after the scores are combined and variables are summed by default.
    Grid scalers are excluded because spatial integration is already included
    in the feature distances. Finite whole fields and float32/complex64
    computation, checkpointing, sharding and square-root stabilization follow
    ``SphericalWaveletJointEnergyScore``.

    Parameters
    ----------
    scale_weights : sequence of float
        Finite nonnegative completed-score weights for every dyadic band from
        j=0 through ceil(log2(truncation)), with at least one positive weight.
        Leading zeros determine the low-pass cutoff.
    lowpass_score_weight : float
        Nonnegative completed low-pass score multiplier. Default 1.
    **kwargs : Any
        Geometry, feature weighting, almost-fair scoring and checkpoint options.
    """

    name = "spherical_wavelet_per_scale_energy_score"

    def __init__(
        self,
        *,
        scale_weights: Sequence[float],
        lowpass_score_weight: float = 1.0,
        **kwargs: Any,
    ) -> None:
        if not math.isfinite(lowpass_score_weight) or lowpass_score_weight < 0:
            msg = "lowpass_score_weight must be finite and nonnegative"
            raise ValueError(msg)
        super().__init__(scale_weights=scale_weights, **kwargs)
        self.lowpass_score_weight = float(lowpass_score_weight)

    def _score_components(self, components: _EnergyScoreStatistics) -> torch.Tensor:
        scores = _almost_fair_energy_score(components, self.alpha)
        weights = torch.cat((self.active_weights.new_tensor([self.lowpass_score_weight]), self.active_weights))
        return (scores * weights.reshape((-1,) + (1,) * (scores.ndim - 1))).sum(0)
