"""Exact analytical WGS84 unweighted global mean cell areas (A_domain / N_cells).

Provides a single source of truth for global mean cell areas across supported
DGGS and planar baselines without hardcoded per-resolution lookup tables.
"""

from __future__ import annotations

import math
from pyproj import Geod

_GEOD = Geod(ellps="WGS84")
_A, _B = _GEOD.a, _GEOD.b
_E = math.sqrt(1.0 - (_B / _A) ** 2)

# Exact WGS84 ellipsoid total surface area (510,065,621.724 km^2)
A_EARTH_WGS84_KM2: float = (
    2.0 * math.pi * _A**2
    + math.pi * (_B**2 / _E) * math.log((1.0 + _E) / (1.0 - _E))
) / 1e6

# Exact WGS84 Web Mercator domain area (+-85.05112878 deg -> 508,147,130.188 km^2)
_LAT_MERC_RAD = math.atan(math.sinh(math.pi))


def _q_func(phi: float) -> float:
    sp = math.sin(phi)
    return (1.0 - _E**2) * (
        sp / (1.0 - _E**2 * sp**2)
        - (1.0 / (2.0 * _E)) * math.log((1.0 - _E * sp) / (1.0 + _E * sp))
    )


A_MERC_WGS84_KM2: float = A_EARTH_WGS84_KM2 * (
    _q_func(_LAT_MERC_RAD) / _q_func(math.pi / 2.0)
)


def num_cells(grid_name: str, resolution: int) -> int:
    """Return exact global cell count N_cells for a supported grid and resolution."""
    r = int(resolution)
    if r < 0:
        raise ValueError(f"Resolution must be non-negative, got {r}")

    key = grid_name.strip().lower()
    if key in {"h3", "h3 (uber)"}:
        return 2 + 120 * (7**r)
    if key in {"s2", "s2 geometry (google)"}:
        return 6 * (4**r)
    if key in {"rhealpix", "rhealpix (equal area square)"}:
        return 6 * (9**r)
    if key in {"isea4h", "isea4h (aperture 4 hexagons)"}:
        return 10 * (4**r) + 2
    if key in {"isea3h", "isea3h (aperture 3 hexagons)"}:
        return 10 * (3**r) + 2
    if key in {"a5", "a5 (pentagon / dodecahedron)"}:
        return 12 if r == 0 else 60 * (4 ** (r - 1))
    if key in {"qtm", "qtm (triangles)"}:
        return 8 * (4**r)
    if key == "geohash":
        return 32**r
    if key in {"xyz", "xyz tiles (wmts / slippy map)"}:
        return 4**r
    raise ValueError(f"Unsupported grid_name: {grid_name}")


def exact_cell_area_km2(grid_name: str, resolution: int) -> float:
    """Return exact unweighted WGS84 global mean cell area (km^2) = A_domain / N_cells."""
    key = grid_name.strip().lower()
    domain = A_MERC_WGS84_KM2 if key in {"xyz", "xyz tiles (wmts / slippy map)"} else A_EARTH_WGS84_KM2
    return domain / num_cells(grid_name, resolution)
