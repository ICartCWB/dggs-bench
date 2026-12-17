from typing import List, Tuple
from shapely import from_wkt
from shapely.geometry import Polygon
from .base import BaseGrid

# Optional backend: itacart needs Python >= 3.10, while dggs-bench supports 3.9.
try:
    import itacart
except ImportError:
    itacart = None


class ITACaRTGrid(BaseGrid):
    """
    ITACaRT (ITA Cadastral Ellipsoidal Reference Tessellation), an equal-area
    parallelogram DGGS built directly on the WGS84 ellipsoid, without a base
    polyhedron: https://doi.org/10.14393/rbcv77n0a-79281

    Resolutions run from 1 (10 km cells) to 13 (1 cm cells), refining by 4 and
    by 25 in alternation. The bases of a cell follow parallels of latitude, so
    the grid belongs with the parallel-edged ones in the geometric experiment.
    The exceptions to equal area are the last cell of each row, which absorbs
    the strip left at the antimeridian, and one cap at each pole.

    Known limitation (itacart 1.2.2): from resolution 2 on, the neighbor
    functions are not reliable within about 20 km of the meridian where the
    rows of a quadrant end, nor around the poles, where that strip covers every
    longitude. That meridian is the antimeridian, except at the latitudes of
    Fiji (178 W) and Chukotka (169.5 W), where the eastern quadrants reach past
    it to keep that land in one piece. In the strip, get_k_ring may raise
    NonExistentCellError for a valid cell or return a neighbor that is one
    column off. This is a limit of the library, not of the grid: encoding,
    boundaries and centers are right there too.
    """
    def __init__(self):
        if itacart is None:
            raise RuntimeError("ITACaRT is disabled. Install the optional backend with: pip install itacart (Python >= 3.10)")

    @property
    def name(self) -> str:
        return "ITACaRT (Equal Area Parallelogram)"

    @property
    def is_equal_area(self) -> bool:
        return True

    @staticmethod
    def _wrap_lon(lon: float) -> float:
        """
        ITACaRT keeps longitudes past 180 degrees inside its extension zones;
        the benchmark expects them in [-180, 180].
        """
        if lon > 180.0 + 1e-9:
            return lon - 360.0
        return max(-180.0, min(180.0, lon))

    def encode_point(self, lat: float, lon: float, resolution: int) -> str:
        """
        Encodes a coordinate into an ITACaRT cell ID string.
        """
        return itacart.geo_to_cell(lon, lat, resolution)

    def get_cell_polygon(self, cell_id: str) -> Polygon:
        """
        Returns the cell boundary: three or four vertices, closed.
        """
        # itacart already returns (lon, lat)
        boundary = itacart.cell_to_boundary(cell_id, close=True)
        if any(abs(lat) >= 90.0 for _, lat in boundary):
            # A polar cap is bounded by a whole parallel, which its three native
            # vertices cannot express. The WKT export draws that parallel and
            # closes the ring through the pole, along the antimeridian.
            return from_wkt(itacart.cell_to_wkt(cell_id))
        return Polygon([(self._wrap_lon(lon), lat) for lon, lat in boundary])

    def get_cell_center(self, cell_id: str) -> Tuple[float, float]:
        """
        Returns the native ITACaRT cell centroid.
        """
        lon, lat = itacart.cell_to_centroid(cell_id)
        return lat, self._wrap_lon(lon)

    def get_k_ring(self, cell_id: str, k: int) -> List[str]:
        """
        Returns the cells within k edge steps, without the origin.
        Not reliable near the antimeridian and the poles: see the class docstring.
        """
        disk = itacart.grid_disk(cell_id, k, metric="manhattan")
        return [c for c in disk if c != cell_id]

    def get_covering(self, polygon: Polygon, resolution: int) -> List[str]:
        """
        Returns all cells whose center falls inside the polygon.
        """
        return itacart.decompose(itacart.polyfill(polygon, resolution, containment="center"))

    def get_parent(self, cell_id: str) -> str:
        """
        Returns the parent cell ID, which is a prefix of the child ID.
        """
        return itacart.get_parent(cell_id)
