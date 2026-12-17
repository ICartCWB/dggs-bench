import sys, os
import unittest
from pyproj import Geod
from shapely.geometry import Point, box

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from dggs_benchmark.cli import _build_registry
from dggs_benchmark.experiments.geometric_distortion import GeometricDistortionExperiment
from dggs_benchmark.grids.itacart_grid import ITACaRTGrid

GEOD = Geod(ellps="WGS84")
RES = 3  # 1 km2

# (lat, lon): ordinary cells, the prime meridian, the equator, and the land that the antimeridian crosses
POINTS = [(-23.55, -46.63), (48.86, 2.35), (-33.87, 151.21), (51.48, 0.0), (0.0, 100.0), (66.0, -179.99), (71.2, 180.0), (-16.8, 179.99)]

def _grid():
    try:
        return ITACaRTGrid()
    except RuntimeError as e:
        raise unittest.SkipTest(str(e))

def _area(grid, lat, lon):
    cell_id = grid.encode_point(lat, lon, RES)
    experiment = GeometricDistortionExperiment(grids=[grid], samples=2)
    polygon = experiment._measurement_polygon(grid, cell_id, grid.get_cell_polygon(cell_id), lat)
    return abs(GEOD.geometry_area_perimeter(polygon)[0])

def test_registry():
    assert _build_registry()["itacart"] == (ITACaRTGrid, RES)

def test_center_and_boundary():
    grid = _grid()
    for lat, lon in POINTS:
        cell_id = grid.encode_point(lat, lon, RES)
        center_lat, center_lon = grid.get_cell_center(cell_id)
        assert grid.encode_point(center_lat, center_lon, RES) == cell_id
        coords = list(grid.get_cell_polygon(cell_id).exterior.coords)
        assert len(coords) in (4, 5)
        assert all(abs(x) <= 180.0 and abs(y) <= 90.0 for x, y in coords + [(center_lon, center_lat)])

def test_equal_area():
    grid = _grid()
    for lat, lon in POINTS:
        assert abs(_area(grid, lat, lon) / 1e6 - 1.0) < 1e-4

def test_polar_caps():
    # One cell holds the pole, bounded by a whole parallel 966 m away from it
    grid = _grid()
    for lat in (90.0, -90.0):
        assert 2.92e6 < _area(grid, lat, 0.0) < 2.94e6

def test_neighbors():
    grid = _grid()
    for lat, lon in POINTS:
        cell_id = grid.encode_point(lat, lon, RES)
        ring = grid.get_k_ring(cell_id, 1)
        assert len(ring) == 4 and cell_id not in ring
        assert all(cell_id in grid.get_k_ring(n, 1) for n in ring)

def test_parent():
    grid = _grid()
    cell_id = grid.encode_point(-23.55, -46.63, RES)
    lat, lon = grid.get_cell_center(cell_id)
    assert grid.get_parent(cell_id) == grid.encode_point(lat, lon, RES - 1)

def test_covering():
    grid = _grid()
    area = box(-47.0, -24.0, -46.5, -23.5)
    cells = grid.get_covering(area, RES)
    assert len(cells) == len(set(cells))
    assert abs(len(cells) * 1e6 / abs(GEOD.geometry_area_perimeter(area)[0]) - 1.0) < 0.01
    inner = area.buffer(-0.001)
    centers = [Point(lon, lat) for lat, lon in map(grid.get_cell_center, cells)]
    assert all(area.buffer(0.001).contains(c) for c in centers) and any(inner.contains(c) for c in centers)

def main():
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                test()
                print(f"  {name}: ok")
            except unittest.SkipTest as e:
                print(f"  {name}: skipped ({e})")

if __name__ == "__main__":
    main()
