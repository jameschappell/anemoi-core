# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Local amount and direction of structure at wavelet scales on the sphere.

Scales
------
The total wavenumbers l are split into dyadic wavelet scales with the kernels of S2LET (Wiaux et al. 2008,
Leistedt et al. 2013). A smooth step k(t), 1 for t < 1/2 and 0 for t > 1, gives

    kappa_j(l) = sqrt(k(l / 2^(j + 1)) - k(l / 2^j))

- Scale j = 0, 1, ... covers 2^(j - 1) < l < 2^(j + 1) and peaks at l = 2^j.
- The scaling function sqrt(k(l)) holds only l = 0. With it, the squared kernels add up to 1 at every degree.
- The truncation cuts the last scale or two short.

Riesz pair
----------
The band of scale j is the field with each coefficient multiplied by kappa_j(l). Its Riesz pair (Felsberg &
Sommer 2001) is the east and north gradient of the band, with each degree divided by sqrt(l (l + 1)).

- It has the same energy as the band.
- At each point it points across the band's crests, whatever their phase.
- The gradient comes from the Legendre recurrence. It needs one degree more than the band, but no table of
  derivatives.

Structure tensor
----------------
The tensor r r^T of the Riesz pair r, averaged over a few wavelengths, says how much structure there is around
each point (its trace E), and how strongly and along which direction it lines up.

- The average is a smoothing with the heat kernel exp(-l (l + 1) / (2 Ls^2)), with Ls = 2^(j - smoothing_octaves).
  It is cut at 5 Ls, where it is below 4e-6.
- On the sphere the cut kernel dips to about -3e-7 of its peak, so the tensor is positive semi-definite up to
  that.
- Scales j below smoothing_octaves have Ls < 1: their tensor is close to the global mean.
- The tensor is smoothed in three dimensions, which have no special direction at the poles, and then read off in
  the local east and north directions: J_ee, J_nn and J_en.
- The neighbours' tangent planes are tilted against the point's own. About 1 / Ls^2 of the energy ends up in the
  radial direction, which the read-off leaves out (below 1e-3 for Ls >= 32).

Directional spin wavelets
-------------------------
``ComplexDirectionalSphericalWaveletTransform`` below uses the same dyadic scales for a different local description.
Each band is split into a scalar channel and a spin -2 channel, which steer to any orientation.

References
----------
- Wiaux, McEwen, Vandergheynst & Blanc (2008), "Exact reconstruction with directional wavelets on the sphere",
  MNRAS 388, 770. doi:10.1111/j.1365-2966.2008.13448.x
- Leistedt, McEwen, Vandergheynst & Wiaux (2013), "S2LET: A code to perform fast wavelet analysis on the sphere",
  A&A 558, A128. arXiv:1211.1680
- McEwen, Leistedt, Buettner, Peiris & Wiaux (2015), "Directional spin wavelets on the sphere".
  arXiv:1509.06749
- Goldberg, Macfarlane, Newman, Rohrlich & Sudarshan (1967), "Spin-s spherical harmonics and eth",
  J. Math. Phys. 8, 2155. doi:10.1063/1.1705495
- Felsberg & Sommer (2001), "The monogenic signal", IEEE Trans. Signal Process. 49, 3136.
  doi:10.1109/78.969520
"""

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
from torch import Tensor
from torch.nn import Module
from torch.nn import ModuleList
from torch.nn import functional as F

from anemoi.models.layers.spectral_helpers import LEGENDRE_TABLES
from anemoi.models.layers.spectral_helpers import InverseSphericalHarmonicTransform
from anemoi.models.layers.spectral_helpers import SphericalHarmonicTransform
from anemoi.models.layers.spectral_helpers import latitude_quadrature
from anemoi.models.layers.spectral_transforms import octahedral_lons_per_lat
from anemoi.models.layers.spectral_transforms import reduced_gaussian_lons_per_lat

# The heat kernel is cut at this multiple of the smoothing degree Ls, where it has fallen below 4e-6.
_HEAT_KERNEL_REACH = 5.0


def _s2let_step_and_rest(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The S2LET step k(t) and 1 - k(t), each worked out directly.

    The small values near the ends of a scale are then not lost as the difference of two numbers close to 1.

    k(t) is 1 for t <= 1/2 and 0 for t >= 1. In between it is the integral of b(x) / x from t to 1, divided by the
    same integral from 1/2. The bump b(x) = exp(-2 / (1 - y^2)), with y = 4 (x - 1/2) - 1, runs over [1/2, 1].
    """
    grid = np.linspace(0.5, 1.0, 4096)
    y = 4.0 * (grid - 0.5) - 1.0
    with np.errstate(divide="ignore"):  # 1 - y^2 is 0 at both ends, where the bump is 0
        integrand = np.exp(-2.0 / (1.0 - y * y)) / grid
    # Integrals from 1/2 to each grid point and from each grid point to 1, by the trapezoid rule.
    segments = 0.5 * (integrand[1:] + integrand[:-1]) * np.diff(grid)
    total = segments.sum()
    from_start = np.concatenate([[0.0], np.cumsum(segments)]) / total
    to_end = np.concatenate([np.cumsum(segments[::-1])[::-1], [0.0]]) / total
    return np.interp(t, grid, to_end, left=1.0, right=0.0), np.interp(t, grid, from_start, left=0.0, right=1.0)


def s2let_step(t: np.ndarray) -> np.ndarray:
    """Smooth step k(t) of S2LET for dyadic scales: 1 for t <= 1/2, 0 for t >= 1."""
    return _s2let_step_and_rest(t)[0]


def scale_degree_ranges(truncation: int) -> list[tuple[int, int]]:
    """Lowest and highest degree of each dyadic scale up to the truncation, from scale 0 up.

    Scale j covers 2^(j - 1) < l < 2^(j + 1). There is one scale for each octave that starts at or below the
    truncation.
    """
    if truncation < 1:
        raise ValueError(f"truncation must be at least 1, got {truncation}")
    n_scales = math.ceil(math.log2(truncation)) + 1
    return [(2**j // 2 + 1, min(truncation, 2 ** (j + 1) - 1)) for j in range(n_scales)]


def wavelet_kernels(truncation: int) -> np.ndarray:
    """Dyadic S2LET kernels kappa_j(l), ``[n_scales, truncation + 1]``, one row per scale of ``scale_degree_ranges``.

    - A kernel is 0 outside its scale.
    - Inside, a value is 0 only where the true value is below what float64 holds (about 1e-300). A whole row is
      then 0 only when the finest scale holds just its lowest degree: at T2049, T4097 and so on.
    """
    ell = np.arange(truncation + 1, dtype=np.float64)
    rows = []
    for j in range(len(scale_degree_ranges(truncation))):
        lower, upper = ell / 2.0 ** (j + 1), ell / 2.0**j
        # kappa_j^2 = k(lower) - k(upper). At each degree one of the two steps is exactly 1 or 0, so take the
        # other one alone: a difference of two numbers close to 1 would round the small values to 0.
        k_lower, _ = _s2let_step_and_rest(lower)
        _, rest_upper = _s2let_step_and_rest(upper)
        rows.append(np.sqrt(np.where(lower <= 0.5, rest_upper, k_lower)))
    return np.stack(rows)


class SphericalGradient(Module):
    """East and north gradient, on the unit sphere, of a field given by its spectral coefficients.

    - East: each coefficient times i m, then divided by sin(colatitude) on the grid.
    - North: the Legendre recurrence writes sin(colatitude) times the latitude derivative as a mix of the degrees
      one up and one down. So the inverse transform needs one degree beyond the truncation, but no table of
      derivatives.

    ``inverse`` is that inverse transform. It accepts any smaller input, so other fields on the same grid can use it.

    Parameters
    ----------
    lons_per_lat : list[int]
        Number of longitudes on each Gaussian latitude ring, from north to south. Gaussian latitudes avoid the
        poles, where east and north are not defined.
    truncation : int
        Highest total wavenumber of the input coefficients.
    """

    def __init__(self, lons_per_lat: list[int], truncation: int) -> None:
        super().__init__()
        nlat = len(lons_per_lat)
        if truncation > nlat - 2:
            raise ValueError(
                f"The gradient needs one degree beyond the truncation, so on {nlat} Gaussian latitudes the "
                f"truncation can be at most {nlat - 2}, got {truncation}."
            )
        self.truncation = truncation
        self.inverse = InverseSphericalHarmonicTransform(lons_per_lat, truncation + 1)

        colatitude, _ = latitude_quadrature(nlat, "legendre-gauss")
        self.register_buffer(
            "sin_colat", torch.from_numpy(np.repeat(np.sin(colatitude), lons_per_lat)), persistent=False
        )

        size = truncation + 2
        ell = np.arange(size, dtype=np.float64)[:, None]
        m = np.arange(size, dtype=np.float64)[None, :]
        eps = np.sqrt(np.clip(ell**2 - m**2, 0.0, None) / (4.0 * ell**2 - 1.0))
        # For a field with coefficients a, sin(colatitude) times its derivative towards the south has the
        # coefficient (l - 1) eps_l a_(l-1) - (l + 2) eps_(l+1) a_(l+1) at degree l. The weights do not depend on
        # the truncation, so a smaller input uses the top-left corner of the tables.
        eps_above = np.concatenate([eps[1:], np.zeros((1, size))], axis=0)
        self.register_buffer("from_below", torch.from_numpy((ell - 1) * eps), persistent=False)
        self.register_buffer("from_above", torch.from_numpy(-(ell + 2) * eps_above), persistent=False)
        self.register_buffer("zonal_wavenumber", torch.arange(truncation + 1, dtype=torch.float64), persistent=False)

    def north_coefficients(self, coeffs: Tensor) -> Tensor:
        """Coefficients ``[..., n + 1, n]`` of sin(colatitude) times the north derivative of ``[..., n, n]``."""
        n = coeffs.shape[-1]
        real_dtype = coeffs.real.dtype
        padded = F.pad(coeffs, (0, 0, 1, 2))  # one zero row above, two below
        below = padded[..., 0 : n + 1, :]
        above = padded[..., 2 : n + 3, :]
        return -(
            self.from_below[: n + 1, :n].to(real_dtype) * below + self.from_above[: n + 1, :n].to(real_dtype) * above
        )

    def forward(self, coeffs: Tensor) -> Tensor:
        """East and north gradient ``[..., 2, grid]`` of the field with coefficients ``[..., n, n]``.

        n can be at most truncation + 1.
        """
        n = coeffs.shape[-1]
        if coeffs.shape[-2] != n or n > self.truncation + 1:
            raise ValueError(
                f"Expected square coefficients of size at most {self.truncation + 1}, got {tuple(coeffs.shape[-2:])}."
            )
        # Coefficients of sin(colatitude) times the east and north derivatives. North reaches one degree further.
        east = coeffs * (1j * self.zonal_wavenumber[:n].to(coeffs.real.dtype))
        components = torch.stack([F.pad(east, (0, 0, 0, 1)), self.north_coefficients(coeffs)], dim=-3)
        return self.inverse(components) / self.sin_colat.to(coeffs.real.dtype)


def _check_room_for_products(lons_per_lat: list[int], tops: list[int], smoothing_tops: list[int]) -> None:
    """Check that the grid holds the products of each Riesz pair up to its smoothing degrees.

    - The Riesz pair of a scale with top degree L reaches degree L + 1, so its products reach 2 (L + 1).
    - Their transform up to the smoothing top S is exact on Gaussian latitudes while 2 (L + 1) + S <= 2 nlat - 1.
    - On a regular grid the rings must also have more than 2 (L + 1) + S points, or high orders of the products
      fold onto the orders that are kept.
    - Reduced rings near the poles are shorter and fold some orders onto degrees near S. The heat kernel is below
      4e-6 there, so the smoothed tensor is barely affected.
    """
    needed = max(2 * (top + 1) + smoothing_top for top, smoothing_top in zip(tops, smoothing_tops))
    nlat = len(lons_per_lat)
    if needed > 2 * nlat - 1:
        raise ValueError(
            f"The products of the Riesz pair at T{max(tops)} need at least {needed // 2 + 1} latitudes, got {nlat}. "
            "Use a lower truncation."
        )
    if len(set(lons_per_lat)) == 1 and lons_per_lat[0] <= needed:
        raise ValueError(
            f"The products of the Riesz pair at T{max(tops)} need more than {needed} longitudes, got {lons_per_lat[0]}."
        )


class RieszStructureTensor(Module):
    """Smoothed structure tensor of the Riesz pair of a field, at chosen wavelet scales.

    See the module description for the scales, the Riesz pair and the smoothing.

    - The result is J_ee, J_nn and J_en at every grid point, for each chosen scale.
    - A field goes through the forward transform once. Each scale then uses only the degrees it reaches.
    - All transforms share one set of Legendre tables.

    Parameters
    ----------
    lons_per_lat : list[int]
        Number of longitudes on each Gaussian latitude ring, from north to south. The points on each ring are
        equally spaced, starting at longitude 0.
    truncation : int
        Highest total wavenumber. Let L be the top degree of the finest chosen scale, at most 2^(j + 1) - 1, and Ls
        its smoothing degree. The products of its Riesz pair reach degree 2 (L + 1) and its heat kernel 5 Ls. The
        grid must hold both: 2 (L + 1) + 5 Ls <= 2 nlat - 1, and on a regular grid more longitudes than that.
    scales : list[int]
        Wavelet scales j to return, each covering 2^(j - 1) < l < 2^(j + 1), in the order given.
    smoothing_octaves : int
        Octaves between a scale and its smoothing degree Ls = 2^(j - smoothing_octaves). The smoothing is then
        2^smoothing_octaves / (2 pi) wavelengths of the scale's peak wide, about 1.3 for the default 3. The heat
        kernel must fit below the highest degree of the transforms: with fewer octaves the finest scales are
        rejected.
    """

    def __init__(
        self,
        lons_per_lat: list[int],
        truncation: int,
        scales: list[int],
        smoothing_octaves: int = 3,
    ) -> None:
        super().__init__()
        ranges = scale_degree_ranges(truncation)
        if not scales or any(not 0 <= j < len(ranges) for j in scales):
            raise ValueError(
                f"scales must be a non-empty list of scales in [0, {len(ranges) - 1}] at T{truncation}, got {scales}."
            )
        if smoothing_octaves < 0:
            raise ValueError(f"smoothing_octaves must be at least 0, got {smoothing_octaves}.")
        kernels = wavelet_kernels(truncation)
        for j in scales:
            if not kernels[j].any():
                raise ValueError(f"Scale {j} has no degree up to T{truncation} that float64 can hold; leave it out.")
        self.scales = list(scales)
        self.tops = [ranges[j][1] for j in self.scales]

        # The forward transform only needs the degrees the finest chosen scale reaches.
        self.sht = SphericalHarmonicTransform(lons_per_lat, max(self.tops))
        self.gradient = SphericalGradient(lons_per_lat, max(self.tops))
        ell = np.arange(max(self.tops) + 1, dtype=np.float64)
        riesz_scale = np.zeros_like(ell)
        riesz_scale[1:] = 1.0 / np.sqrt(ell[1:] * (ell[1:] + 1.0))
        # Each scale's kernel with the division by sqrt(l (l + 1)), one row per chosen scale.
        windows = kernels[self.scales, : max(self.tops) + 1] * riesz_scale
        self.register_buffer("riesz_windows", torch.from_numpy(windows), persistent=False)

        # The smoothed tensor goes back through the gradient's inverse transform, so the heat kernel must have
        # fallen off before the highest degree of that transform.
        smoothing_degrees = [2.0 ** (j - smoothing_octaves) for j in self.scales]
        smoothing_tops = [math.ceil(_HEAT_KERNEL_REACH * degree) for degree in smoothing_degrees]
        reach = self.gradient.inverse.truncation
        for j, top in zip(self.scales, smoothing_tops):
            if top > reach:
                raise ValueError(
                    f"Scale {j} needs smoothing degrees up to {top}, but the transforms reach only {reach}. "
                    "Use more smoothing_octaves or leave the scale out."
                )
        _check_room_for_products(lons_per_lat, self.tops, smoothing_tops)
        self.smoothing_shts = ModuleList(SphericalHarmonicTransform(lons_per_lat, top) for top in smoothing_tops)
        degrees = np.arange(max(smoothing_tops) + 1, dtype=np.float64)
        heat_kernels = np.stack([np.exp(-degrees * (degrees + 1.0) / (2.0 * ls**2)) for ls in smoothing_degrees])
        self.register_buffer("heat_kernels", torch.from_numpy(heat_kernels), persistent=False)

        colatitude, quadrature = latitude_quadrature(len(lons_per_lat), "legendre-gauss")
        latitude = np.repeat(0.5 * np.pi - colatitude, lons_per_lat)
        longitude = np.concatenate([2.0 * np.pi * np.arange(n) / n for n in lons_per_lat])
        area = np.repeat(quadrature / np.asarray(lons_per_lat, dtype=np.float64), lons_per_lat)
        self.register_buffer("area", torch.from_numpy(area / area.sum()), persistent=False)
        east = np.stack([-np.sin(longitude), np.cos(longitude), np.zeros_like(longitude)])
        north = np.stack(
            [-np.sin(latitude) * np.cos(longitude), -np.sin(latitude) * np.sin(longitude), np.cos(latitude)]
        )
        self.register_buffer("east", torch.from_numpy(east), persistent=False)
        self.register_buffer("north", torch.from_numpy(north), persistent=False)

    @staticmethod
    def _read(entries: Tensor, u: Tensor, w: Tensor) -> Tensor:
        """u^T S w ``[..., grid]`` of symmetric tensors S given as ``[..., 6, grid]``: xx, yy, zz, xy, xz, yz."""
        diagonal = (entries[..., :3, :] * u * w).sum(-2)
        off_diagonal = (
            entries[..., 3, :] * (u[0] * w[1] + u[1] * w[0])
            + entries[..., 4, :] * (u[0] * w[2] + u[2] * w[0])
            + entries[..., 5, :] * (u[1] * w[2] + u[2] * w[1])
        )
        return diagonal + off_diagonal

    def coefficients(self, x: Tensor) -> Tensor:
        """Spectral coefficients ``[..., l, m]`` of fields ``[..., grid]`` up to the finest chosen scale's top degree."""
        # Build the Legendre tables once, at the largest size used here (the gradient's). The smaller transforms
        # then use parts of them.
        inverse = self.gradient.inverse
        LEGENDRE_TABLES.get(inverse.nlat, inverse.latitude_grid, inverse.truncation, x.dtype, x.device)
        return self.sht(x)

    def riesz_pair(self, coeffs: Tensor, k: int) -> Tensor:
        """East and north Riesz parts ``[..., 2, grid]`` of the k-th chosen scale, from coefficients ``[..., l, m]``."""
        top = self.tops[k]
        window = self.riesz_windows[k, : top + 1].to(coeffs.real.dtype)
        return self.gradient(coeffs[..., : top + 1, : top + 1] * window[:, None])

    @staticmethod
    def products(pair: Tensor, east: Tensor, north: Tensor) -> Tensor:
        """The six products ``[..., 6, grid]`` of a Riesz pair ``[..., 2, grid]``, formed in 3D: xx, yy, zz, xy, xz, yz."""
        x, y, z = (pair[..., :1, :] * east + pair[..., 1:, :] * north).unbind(-2)
        return torch.stack([x * x, y * y, z * z, x * y, x * z, y * z], dim=-2)

    def smooth(self, products: Tensor, k: int) -> Tensor:
        """Products ``[..., 6, grid]`` smoothed with the heat kernel of the k-th chosen scale."""
        smoothed = self.smoothing_shts[k](products)
        return self.gradient.inverse(smoothed * self.heat_kernels[k, : smoothed.shape[-2], None].to(products.dtype))

    @classmethod
    def read_tensor(cls, smoothed: Tensor, east: Tensor, north: Tensor) -> Tensor:
        """J_ee, J_nn and J_en ``[..., 3, grid]`` from smoothed products ``[..., 6, grid]``."""
        return torch.stack(
            [cls._read(smoothed, east, east), cls._read(smoothed, north, north), cls._read(smoothed, east, north)],
            dim=-2,
        )

    def tensor(self, coeffs: Tensor, k: int) -> Tensor:
        """J_ee, J_nn and J_en ``[..., 3, grid]`` of the k-th chosen scale, from coefficients ``[..., l, m]``."""
        dtype = coeffs.real.dtype
        east, north = self.east.to(dtype), self.north.to(dtype)
        products = self.products(self.riesz_pair(coeffs, k), east, north)
        return self.read_tensor(self.smooth(products, k), east, north)

    def forward(self, x: Tensor) -> Tensor:
        """J_ee, J_nn and J_en ``[..., scale, 3, grid]`` of fields ``[..., grid]``, for the chosen scales in order."""
        coeffs = self.coefficients(x)
        return torch.stack([self.tensor(coeffs, k) for k in range(len(self.scales))], dim=-3)


class ComplexDirectionalSphericalWaveletTransform(Module):
    """Steerable directional spin-wavelet frame, N=3, on native Gaussian grids.

    This is a Parseval (tight) frame of complex scalar and spin -2 band maps. It follows the construction of
    directional spin wavelets on the sphere (Wiaux et al. 2008, McEwen et al. 2015) with the dyadic S2LET scales
    (Leistedt et al. 2013), but it is not the S2LET directional transform: there each orientation has its own
    kernel, with a parity constraint on l + n. Here the orientation only enters through the two channels below,
    which are steered to any angle. The channels are complex because the spin -2 channel is.

    Let fhat[l,m] be the spherical-harmonic coefficients of a real field f,
    retained through degree L = ``truncation``. The smooth S2LET step k(t) is
    one for t <= 1/2 and zero for t >= 1. Selected dyadic band-pass windows
    and their complementary low-pass window are::

        kappa_j(l) = sqrt(k(l / 2**(j+1)) - k(l / 2**j))
        phi(l) = sqrt(k(l / 2**J_min))
        j = J_min, ..., ceil(log2(L))

    Each band is supported on 2**(j-1) < l < 2**(j+1), cut at L.
    The windows satisfy, at every retained degree::

        phi(l)**2 + sum_j kappa_j(l)**2 = 1

    Thus raising ``J_min`` moves omitted coarse-band content into the low pass
    rather than discarding it. Degrees above L are not represented.

    Let S_0 denote scalar harmonic synthesis and S_-2 spin-minus-two synthesis.
    For each selected band, the two returned channels and the scaling map are::

        U_j = S_0[kappa_j * eta_0 * fhat] / sqrt(2*pi)
        V_j = S_-2[kappa_j * eta_-2 * fhat] / sqrt(2*pi)
        s_f = S_0[phi * fhat]

    Here ``eta_0`` is one at degrees zero and one and 1/sqrt(2) thereafter;
    ``eta_-2`` is zero at degrees zero and one and 1/sqrt(2) thereafter.
    Their squared weights sum to one: degrees supporting both channels split
    their spectral weight equally, while the lowest degrees have no spin-two
    component.

    Spin synthesis is implemented with two successive spin-lowering
    derivatives, denoted bar_eth, of a scalar synthesis::

        S_-2[c] = bar_eth**2 S_0[r * c]
        r(l) = 1 / sqrt((l-1)*l*(l+1)*(l+2))   for l >= 2
        r(l) = 0                              for l < 2

    The factor r removes the degree-dependent gain of the derivatives, so that S_-2 of a unit harmonic is the unit
    spin -2 harmonic. With theta the colatitude, e_theta pointing south and e_phi east, bar_eth**2 f is the
    trace-free part of the Hessian H of f in that frame (Goldberg et al. 1967)::

        bar_eth**2 f = H_thetatheta - H_phiphi - 2i * H_thetaphi

    U_j is a real scalar band map, stored as complex, while V_j is a complex
    spin-minus-two map encoding directional structure in the local tangent
    frame. For a locally plane wave cos(Phi) with wavevector at angle beta from
    south, turned towards east, the Hessian gives V_j = -exp(-2i*beta) * U_j,
    to within O(1/l) corrections. An oriented response at grid point p is
    obtained by steering::

        w_j(p, gamma) = U_j(p) + exp(2i*gamma) * V_j(p)
        gamma_o = 2*pi*o/5,   o = 0, ..., 4

    Only orientation harmonics zero and two occur, giving azimuthal band-limit
    N=3 (in the S2LET sense that |n| < N). For the plane wave above,
    w_j(p, gamma) = U_j * (1 - exp(2i*(gamma - beta))): the response vanishes
    for gamma = beta, along the gradient, and is largest across it, along the
    crests. The pair (U_j, V_j) is not a quadrature pair: |w_j| oscillates with
    the wave's carrier, so amplitude, coherence and distance measures built on
    it have to supply their own tolerance to the phase. Arbitrary angles therefore need only a linear combination of the
    two channels, not another spherical transform. ``orientation_phases``
    stores the combinations for the five sampled angles; these oriented
    maps are not materialized by ``forward``.

    The 1/sqrt(2*pi) channel normalization is paired with an orientation
    integral, not an arithmetic mean. For squared coefficient magnitudes,
    the sampled integral is exact::

        integral_0^(2*pi) |w_j(p, gamma)|**2 dgamma
            = (2*pi/5) * sum_o |w_j(p, gamma_o)|**2

    Spatial integration uses ``area``: if ring r has Gaussian latitude
    quadrature weight q_r and n_r equally spaced longitudes, every point on
    that ring has normalized weight::

        a[r,k] = (q_r / n_r) / sum_t q_t
        sum_p a[p] = 1

    These weights approximate spherical area averages. They are provided
    separately rather than applied to the returned maps.

    With exact harmonic transforms and quadrature, the complete analysis A is
    a tight frame on fields band-limited through L. Writing ||f||_a for the
    spatial norm weighted by ``area``, its energy identity is::

        ||f||_a**2 = ||s_f||_a**2
                     + 2*pi * sum_j (||U_j||_a**2 + ||V_j||_a**2)

    The weighted adjoint A^* is therefore a synthesis left inverse:
    A^* A f = f on that subspace. Its coefficient-space inner product includes
    both spatial quadrature and the 2*pi channel weight. Since A^* A = I, A^*
    is also the Moore-Penrose pseudo-inverse of A, i.e. the canonical dual
    frame. The representation is redundant, so A A^* is not the identity on
    coefficient arrays: it is the orthogonal projector onto the range of A.
    Fields outside the retained subspace reconstruct only their
    retained-harmonic projection. Native-grid quadrature and floating-point
    arithmetic make these numerical, rather than bitwise, identities.

    ``synthesis(channels, lowpass)`` applies this weighted adjoint using explicit
    harmonic operations. The ``inverse`` attribute remains scalar harmonic
    synthesis, not the inverse of ``forward``. On fields, synthesis o forward
    is the retained-harmonic projection, which is the identity on band-limited
    fields. On coefficients, forward o synthesis is the projector A A^*, so
    it is idempotent up to numerical error.

    Real float32 inputs ``[..., grid]`` contain complete north-to-south
    Gaussian rings, with longitude zero first on each ring. Analysis returns
    complex64 channels ``[..., scales, 2, grid]`` in (U_j, V_j) order and a
    real float32 scaling map ``[..., grid]``. Scales run coarse to fine.
    Amplitude, coherence, and loss-specific distances are constructed by
    callers; analysis and synthesis operate on the full linear coefficients.

    References
    ----------
    - Wiaux et al. (2008), MNRAS 388, 770; Leistedt et al. (2013), A&A 558, A128; McEwen et al. (2015),
      arXiv:1509.06749: directional (spin) wavelets and S2LET scales.
    - Goldberg et al. (1967), J. Math. Phys. 8, 2155: spin-weighted harmonics and the spin-lowering derivative.

    Parameters
    ----------
    transform : {"octahedral_sht", "reduced_sht"}
        Native Gaussian grid layout.
    nlat : int
        Even number of latitude rings for the octahedral grid. Default 192 (O96).
    grid : str, optional
        Reduced Gaussian grid name, currently "n320".
    truncation : int, optional
        Highest retained degree, at least 3. Defaults to half the ring count minus one.
    J_min : int
        First selected dyadic scale, between 0 and ceil(log2(truncation)). Default 4.
        Directional losses infer this cutoff from their full scale-weight lists.
    """

    def __init__(
        self,
        *,
        transform: Literal["octahedral_sht", "reduced_sht"] = "octahedral_sht",
        nlat: int = 192,
        grid: str | None = None,
        truncation: int | None = None,
        J_min: int = 4,
    ) -> None:
        super().__init__()
        if transform == "octahedral_sht":
            if isinstance(nlat, bool) or not isinstance(nlat, int) or nlat < 8 or nlat % 2:
                msg = "nlat must be an even integer >= 8"
                raise ValueError(msg)
            lengths = octahedral_lons_per_lat(nlat)
        elif transform == "reduced_sht":
            if grid is None:
                msg = "reduced_sht requires grid, e.g. 'n320'"
                raise ValueError(msg)
            lengths = reduced_gaussian_lons_per_lat(grid)
        else:
            msg = f"Unsupported transform {transform!r}; use octahedral_sht or reduced_sht"
            raise ValueError(msg)
        truncation = len(lengths) // 2 - 1 if truncation is None else truncation
        if isinstance(truncation, bool) or not isinstance(truncation, int) or truncation < 3:
            msg = "truncation must be an integer >= 3"
            raise ValueError(msg)
        j_max = math.ceil(math.log2(truncation))
        if isinstance(J_min, bool) or not isinstance(J_min, int) or not 0 <= J_min <= j_max:
            msg = f"J_min must be an integer between 0 and {j_max}"
            raise ValueError(msg)
        self.scales = tuple(range(J_min, j_max + 1))
        kernels = torch.from_numpy(wavelet_kernels(truncation)[list(self.scales)])
        ell = np.arange(truncation + 1, dtype=np.float64)
        phi = torch.from_numpy(np.sqrt(s2let_step(ell / 2.0**J_min)))
        self.truncation = truncation
        self.J_min = J_min
        # Each band is zero above its top degree, and the low pass above 2**J_min - 1, so each needs only the
        # leading part of the coefficients.
        self.tops = [scale_degree_ranges(truncation)[j][1] for j in self.scales]
        self.lowpass_size = min(truncation + 1, 2**J_min)
        self.sht = SphericalHarmonicTransform(lengths, truncation)
        self.inverse = InverseSphericalHarmonicTransform(lengths, truncation)
        self.gradient = SphericalGradient(lengths, truncation)
        self._gradient_sht = SphericalHarmonicTransform(lengths, truncation + 1)
        self._register_grid_buffers(lengths)
        self._register_spectral_buffers(truncation, kernels, phi)
        self._register_orientation_buffers()
        self._register_cached_operators()

    def _register_grid_buffers(self, lengths: Sequence[int]) -> None:
        """Expand ring geometry into normalized pointwise integration weights."""
        ring_colatitude, quadrature = latitude_quadrature(len(lengths), "legendre-gauss")
        count = torch.tensor(lengths, dtype=torch.int64)
        theta = torch.repeat_interleave(torch.from_numpy(ring_colatitude.copy()), count)
        area = torch.repeat_interleave(torch.from_numpy(quadrature) / count, count)
        self.n_grid_points = sum(lengths)
        area = area / area.sum()
        sin_theta = theta.sin()
        # The spin synthesis applies these on the rings, before their inverse FFT.
        ring_theta = torch.from_numpy(ring_colatitude.copy())
        self.register_buffer(
            "ring_cot_over_sin", (ring_theta.cos() / ring_theta.sin().square())[:, None].float(), persistent=False
        )
        self.register_buffer(
            "ring_inverse_sin_squared", ring_theta.sin().square().reciprocal()[:, None].float(), persistent=False
        )
        for name, value in {
            "area": area,
            "sin_theta": sin_theta,
            "cot_theta": theta.cos() / sin_theta,
        }.items():
            self.register_buffer(name, value.float())

    def _register_spectral_buffers(self, truncation: int, kernels: Tensor, phi: Tensor) -> None:
        """Register windows and normalized scalar/spin channel weights."""
        ell = torch.arange(truncation + 1, dtype=torch.float64)
        normalisation = torch.zeros_like(ell)
        # Undo two spin-lowering derivatives; degrees zero and one have no spin-two component.
        normalisation[2:] = ((ell[2:] - 1) * ell[2:] * (ell[2:] + 1) * (ell[2:] + 2)).rsqrt()
        eta = torch.ones(2, truncation + 1, dtype=torch.float64)
        eta[:, 2:] = 1 / math.sqrt(2)
        eta[1, :2] = 0
        for name, value in {
            "kernels": kernels,
            "phi": phi,
            "ell": ell,
            "orders": ell.clone(),
            "laplacian_multiplier": -ell * (ell + 1),
            "spin_normalisation": normalisation,
            "eta": eta,
        }.items():
            self.register_buffer(name, value.float())

    def _register_orientation_buffers(self) -> None:
        """Register complex phases without losing imaginary parts on ``.float()``."""
        angles = 2 * math.pi * torch.arange(5, dtype=torch.float64) / 5
        phase_angles = (angles[:, None] * torch.tensor([0.0, 2.0], dtype=torch.float64)).float()
        phases = torch.polar(torch.ones_like(phase_angles), phase_angles)
        self.register_buffer("orientation_phases", phases, persistent=False)
        self.register_buffer("orientation_phases_conj", phases.conj(), persistent=False)
        # Phase of the spin channel at each orientation, as real numbers for orientation_maps.
        self.register_buffer("orientation_cos", phase_angles[:, 1, None].cos(), persistent=False)
        self.register_buffer("orientation_sin", phase_angles[:, 1, None].sin(), persistent=False)
        self.wavelet_normalisation = math.sqrt(2 * math.pi)

    def _register_cached_operators(self) -> None:
        """Cache derived constants as non-persistent, device-following buffers."""
        self.register_buffer(
            "longitude_multiplier",
            torch.complex(torch.zeros_like(self.orders), self.orders),
            persistent=False,
        )
        self.register_buffer("inverse_sin_theta", self.sin_theta.reciprocal(), persistent=False)
        self.register_buffer("complex_area", self.area.to(torch.complex64), persistent=False)

    def _synthesis(self, scalar: Tensor | None, spin: Tensor) -> tuple[Tensor | None, Tensor]:
        """Scalar synthesis of ``scalar`` (if given) and spin-minus-two synthesis of ``spin``, both ``[..., n, n]``.

        Let a be ``spin`` times r, f its scalar synthesis, N the synthesis of sin(colatitude) times the north
        derivative of f, and m the zonal wavenumber. Then, with the latitude factors on each ring,

            real part      = laplacian(f) + 2 (cot / sin) N + 2 m^2 f / sin^2
            imaginary part = i m (2 N / sin^2 + 2 (cot / sin) f)

        This is the spin synthesis written out in terms of the east and north derivatives of f and of i m f. The
        latitude factors act on rings and m on orders, so both are applied to the Fourier coefficients of the rings,
        after the Legendre transform. Three Legendre transforms (f, its Laplacian and N, plus one for ``scalar``)
        and one inverse ring FFT for each part then replace the gradients of f and of i m f, which need twice as
        many of both.
        """
        n = spin.shape[-1]
        dtype = spin.real.dtype
        a = spin * self.spin_normalisation[:n, None]
        fields = [a, a * self.laplacian_multiplier[:n, None]]
        if scalar is not None:
            fields.insert(0, scalar)
        gradient = self.gradient
        rings = gradient.inverse.legendre(torch.stack(fields, dim=-3))
        # N reaches one degree further than f. The order n it adds is empty.
        north = gradient.inverse.legendre(gradient.north_coefficients(a))[..., :n]
        *scalar_rings, f, laplacian = rings.unbind(-3)
        m = self.orders[:n].to(dtype)
        cot_over_sin, inverse_sin_squared = self.ring_cot_over_sin.to(dtype), self.ring_inverse_sin_squared.to(dtype)
        # N is the north derivative, and the spin synthesis uses the one towards the south, which has the opposite sign.
        real = laplacian + 2 * cot_over_sin * north + 2 * m.square() * inverse_sin_squared * f
        imag = 1j * m * (2 * inverse_sin_squared * north + 2 * cot_over_sin * f)
        maps = gradient.inverse.irfft_rings(torch.stack([*scalar_rings, real, imag], dim=-3)).unbind(-2)
        return (maps[0] if scalar is not None else None), torch.complex(maps[-2], maps[-1])

    def orientation_maps(self, channels: Tensor) -> tuple[Tensor, Tensor]:
        """Real and imaginary parts ``[..., orientations, grid]`` of the oriented maps of channels ``[..., 2, grid]``.

        This is ``orientation_phases`` applied to the channels, in real arithmetic. Compilers handle that better than
        complex numbers, and the result is the same.
        """
        u, v = torch.view_as_real(channels).unbind(-3)  # [..., grid, real/imaginary]
        u_re, u_im, v_re, v_im = (x.unsqueeze(-2) for x in (u[..., 0], u[..., 1], v[..., 0], v[..., 1]))
        cos, sin = self.orientation_cos.to(u_re.dtype), self.orientation_sin.to(u_re.dtype)
        return u_re + cos * v_re - sin * v_im, u_im + cos * v_im + sin * v_re

    def _spin_synthesis(self, coefficients: Tensor) -> Tensor:
        """Synthesize the spin-minus-two channel from coefficients ``[..., n, n]``, n at most truncation + 1."""
        return self._synthesis(None, coefficients)[1]

    def _analysis_scale(self, coefficients: Tensor, k: int) -> Tensor:
        """Directional channels ``[..., 2, grid]`` (U, V) of the k-th selected scale, from fields' coefficients."""
        n = self.tops[k] + 1
        band = coefficients[..., :n, :n] * (self.kernels[k, :n] / self.wavelet_normalisation)[:, None]
        scalar, spin = self._synthesis(band * self.eta[0, :n, None], band * self.eta[1, :n, None])
        return torch.stack((torch.complex(scalar, torch.zeros_like(scalar)), spin), dim=-2)

    def _lowpass(self, coefficients: Tensor) -> Tensor:
        """Scaling map ``[..., grid]`` from fields' coefficients."""
        n = self.lowpass_size
        return self.inverse(coefficients[..., :n, :n] * self.phi[:n, None])

    def _gradient_adjoint(self, fields: Tensor) -> Tensor:
        """Weighted adjoint of the east/north gradient, returning scalar harmonic coefficients."""
        n = self.truncation + 1
        east, north = self._gradient_sht(fields / self.gradient.sin_colat.to(fields.dtype)).unbind(-3)
        result = -east[..., :n, :n] * self.longitude_multiplier
        # Transpose the two degree shifts in SphericalGradient.forward.
        result = result - north[..., 1 : n + 1, :n] * self.gradient.from_below[1 : n + 1, :n].to(fields.dtype)
        return result - F.pad(
            north[..., : n - 1, :n] * self.gradient.from_above[: n - 1, :n].to(fields.dtype),
            (0, 0, 1, 0),
        )

    def _spin_analysis(self, fields: Tensor) -> Tensor:
        """Weighted adjoint of spin-minus-two synthesis for a real scalar source field."""
        real, imag = fields.real, fields.imag
        scalar_probe = torch.stack((2 * self.cot_theta * imag, 2 * self.cot_theta * real), dim=-2)
        longitude_probe = torch.stack(
            (-2 * self.inverse_sin_theta * real, 2 * self.inverse_sin_theta * imag),
            dim=-2,
        )
        gradients = self._gradient_adjoint(torch.stack((scalar_probe, longitude_probe), dim=-3))
        coefficients = (
            self.sht(real) * self.laplacian_multiplier[:, None]
            + gradients[..., 0, :, :]
            - self.longitude_multiplier * gradients[..., 1, :, :]
        )
        return coefficients * self.spin_normalisation[:, None]

    def _analysis(self, fields: Tensor) -> tuple[Tensor, Tensor]:
        """Return directional channels and the complementary scaling analysis map."""
        coefficients = self.sht(fields)
        channels = torch.stack([self._analysis_scale(coefficients, k) for k in range(len(self.scales))], dim=-3)
        return channels, self._lowpass(coefficients)

    def forward(self, fields: Tensor) -> tuple[Tensor, Tensor]:
        """Analyse real float32 fields ``[..., grid]`` into channels and a scaling map."""
        return self._analysis(fields)

    def synthesis(self, channels: Tensor, lowpass: Tensor) -> Tensor:
        """Synthesize a real field ``[..., grid]`` from directional channels and a scaling map.

        Apply the quadrature-weighted adjoint of ``forward`` using both scalar
        and spin-minus-two channels. No autograd pass is needed for evaluation;
        the harmonic operations remain differentiable with respect to the inputs.

        For coefficients returned by ``forward``, this reconstructs the retained
        harmonic projection of the original field. Repeated analysis/synthesis
        is idempotent up to quadrature and floating-point error, not bitwise.
        Arbitrary coefficient arrays need not be reproduced by re-analysis
        because the representation is redundant. The scalar channel's imaginary
        part is ignored: scalar analysis always produces a real map.

        Parameters
        ----------
        channels : Tensor
            Complex scalar/spin maps ``[..., scales, 2, grid]`` from ``forward``.
        lowpass : Tensor
            Real scaling map ``[..., grid]`` with matching leading dimensions,
            device and real precision. Use float32/complex64 or float64/complex128.

        Returns
        -------
        Tensor
            Reconstructed real field with the shape and dtype of ``lowpass``.
        """
        if lowpass.ndim < 1 or lowpass.shape[-1] != self.n_grid_points:
            msg = f"lowpass must have shape [..., {self.n_grid_points}], got {tuple(lowpass.shape)}"
            raise ValueError(msg)
        expected = (*lowpass.shape[:-1], len(self.scales), 2, self.n_grid_points)
        if channels.shape != expected:
            msg = f"channels must have shape {expected}, got {tuple(channels.shape)}"
            raise ValueError(msg)
        if (channels.dtype, lowpass.dtype) not in (
            (torch.complex64, torch.float32),
            (torch.complex128, torch.float64),
        ):
            msg = "synthesis requires matching float32/complex64 or float64/complex128 inputs"
            raise TypeError(msg)
        if channels.device != lowpass.device or lowpass.device != self.phi.device:
            msg = "channels, lowpass and the transform must be on the same device"
            raise ValueError(msg)
        scalar, spin = channels.unbind(-2)
        coefficients = self.sht(scalar.real) * self.eta[0, :, None] + self._spin_analysis(spin) * self.eta[1, :, None]
        coefficients = self.wavelet_normalisation * (coefficients * self.kernels[..., None]).sum(-3)
        coefficients = coefficients + self.sht(lowpass) * self.phi[:, None]
        return self.inverse(coefficients)


class InverseComplexDirectionalSphericalWaveletTransform(Module):
    """Standalone synthesis of native-grid complex directional spherical-wavelet coefficients.

    Construct with the same geometry, truncation and ``J_min`` as the forward
    ``ComplexDirectionalSphericalWaveletTransform``. This module owns its
    transform operators and delegates to
    ``ComplexDirectionalSphericalWaveletTransform.synthesis``, so both interfaces
    use the same scalar/spin weighted adjoint without duplicating synthesis logic.

    ``forward(channels, lowpass)`` reconstructs the retained harmonic projection,
    not frequencies discarded by truncation. Synthesis remains differentiable
    and works under ``torch.no_grad()``.

    Parameters
    ----------
    transform : {"octahedral_sht", "reduced_sht"}
        Native Gaussian grid layout.
    nlat : int
        Even octahedral latitude count. Default 192 (O96).
    grid : str, optional
        Reduced Gaussian grid name, currently "n320".
    truncation : int, optional
        Highest retained degree. Defaults to half the ring count minus one.
    J_min : int
        First selected dyadic scale. Must match the forward transform. Default 4.
    """

    def __init__(
        self,
        *,
        transform: Literal["octahedral_sht", "reduced_sht"] = "octahedral_sht",
        nlat: int = 192,
        grid: str | None = None,
        truncation: int | None = None,
        J_min: int = 4,
    ) -> None:
        super().__init__()
        self.transform = ComplexDirectionalSphericalWaveletTransform(
            transform=transform,
            nlat=nlat,
            grid=grid,
            truncation=truncation,
            J_min=J_min,
        )

    def forward(self, channels: Tensor, lowpass: Tensor) -> Tensor:
        """Synthesize fields ``[..., grid]`` from directional channels and a matching low-pass map."""
        return self.transform.synthesis(channels, lowpass)
