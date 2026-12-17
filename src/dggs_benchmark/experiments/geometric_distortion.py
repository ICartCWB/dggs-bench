import math
import random
import numpy as np
import pandas as pd
import geopandas as gpd
from pyproj import Geod
from typing import List, Tuple
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from shapely import segmentize
from ..grids.base import BaseGrid

class GeometricDistortionExperiment:
    """
    Experiment 1: Geometric Distortion (The "Planar Fallacy" Proof)
    
    Calculates the true geodetic area, Zone Standardized Compactness (ZSC), 
    and Angular Deviation of grid cells sampled across the globe
    using a Fibonacci sphere (golden angle method) to achieve quasi-uniform 
    coverage. This method is deterministic — the same N always produces the 
    same point positions, making the experiment inherently reproducible.
    The --seed parameter only controls the shuffle order of those points.

    Boundary measurement policy:
      - Parallel-edged grids (Geohash, XYZ Tiles, Web Mercator, ITACaRT) are
        densified in (lon, lat) via segmentize(0.005) so east-west edges
        accurately trace parallels of latitude.
      - rHEALPix uses native projected boundary densification
        (cell.boundary(n=..., plane=False)) on the WGS84 ellipsoid.
      - Geodesic-edged spherical DGGS (H3, S2, ISEA4H, ISEA3H, A5, QTM) are
        passed directly to pyproj.Geod.geometry_area_perimeter(), which
        resolves geodesics across the poles and antimeridian natively without
        planar edge bowing or antimeridian polygon splitting.
    """

    PARALLEL_EDGE_GRIDS = {
        "Geohash",
        "XYZ Tiles (WMTS / Slippy Map)",
        "Web Mercator (EPSG:3857)",
        "ITACaRT (Equal Area Parallelogram)",
    }

    def __init__(self, grids: List[BaseGrid], samples: int = 10_000, seed: int = 42):
        self.grids = grids
        self.samples = samples
        self.seed = seed
        # WGS84 Geod for true area calculation
        self.geod = Geod(ellps="WGS84")
        a, b = self.geod.a, self.geod.b
        e = math.sqrt(1.0 - (b / a) ** 2)
        self.a_earth_m2 = (
            2.0 * math.pi * a**2
            + math.pi * (b**2 / e) * math.log((1.0 + e) / (1.0 - e))
        )

    def _measurement_polygon(self, grid: BaseGrid, cell_id, raw_polygon: Polygon, lat: float) -> Polygon:
        """Return the geodetically faithful polygon for pyproj.Geod area/perimeter."""
        if grid.name in self.PARALLEL_EDGE_GRIDS:
            # Edges follow parallels of latitude -> planar (lon, lat) densification is exact.
            # Unwrap any antimeridian-straddling planar cell (e.g., 1000 m Web Mercator at +-180 deg)
            # before segmentizing so edges do not span 360 degrees around the globe. A cell that
            # spans the whole parallel (an ITACaRT polar cap) does not straddle it and stays as is.
            coords = list(raw_polygon.exterior.coords)
            lons = [c[0] for c in coords]
            if 180.0 < max(lons) - min(lons) < 360.0:
                coords = [(lon + 360.0 if lon < 0.0 else lon, y) for lon, y in coords]
                poly = Polygon(coords)
            else:
                poly = raw_polygon
            return segmentize(orient(poly, sign=1.0), max_segment_length=0.005)

        if "rHEALPix" in grid.name and hasattr(grid, "engine"):
            # Native equal-area curved boundary (high resolution on circular polar-cap cells)
            suid = tuple([cell_id[0]] + [int(x) for x in cell_id[1:]])
            n_pts = 200 if abs(lat) > 89.5 else 30
            boundary = grid.engine.cell(suid).boundary(n=n_pts, plane=False)
            if boundary[0] != boundary[-1]:
                boundary.append(boundary[0])
            return Polygon(boundary)

        # Geodesic-edged spherical DGGS: GeographicLib resolves +-180 deg and +-90 deg natively
        return raw_polygon

    def _generate_fibonacci_sphere(self) -> List[Tuple[float, float]]:
        """Generates an evenly distributed set of lat/lon points on a sphere."""
        points = []
        phi = math.pi * (3. - math.sqrt(5.))
        for i in range(self.samples):
            y = 1 - (i / float(self.samples - 1)) * 2
            radius = math.sqrt(1 - y * y)
            theta = phi * i
            
            x = math.cos(theta) * radius
            z = math.sin(theta) * radius
            
            lat = math.degrees(math.asin(y))
            lon = math.degrees(math.atan2(z, x))
            points.append((lat, lon))
            
        # Shuffle deterministically to prevent latitude ordering bias in early stops
        random.seed(self.seed)
        random.shuffle(points)
        return points

    def run(self, resolutions: dict) -> gpd.GeoDataFrame:
        """
        Executes the benchmark across all provided grids.
        resolutions dict maps Grid Name -> Native Resolution Integer
        """
        print(f"--- Running Geometric Distortion Experiment ---")
        print(f"  Method: Fibonacci sphere ({self.samples} points, seed={self.seed} controls shuffle only)")
        points = self._generate_fibonacci_sphere()
        
        results = []
        
        for grid in self.grids:
            print(f"Processing Grid: {grid.name}...")
            # For each grid we track seen cell IDs so we don't recalculate
            seen_cells = set()
            resolution = resolutions.get(grid.name)
            
            if resolution is None:
                raise ValueError(f"Must provide a resolution mapping for {grid.name}")
                
            # Allow grid implementations to pre-calculate all points in a single vectorized/subprocess call
            if hasattr(grid, "prefetch_points"):
                grid.prefetch_points(points, resolution)
                
            for lat, lon in points:
                try:
                    cell_id = grid.encode_point(lat, lon, resolution)
                except Exception as e:
                    # Skip geometries that mathematically refuse to project bounds (e.g., UTM at poles)
                    continue
                
                if cell_id not in seen_cells:
                    raw_polygon = grid.get_cell_polygon(cell_id)
                    polygon = self._measurement_polygon(grid, cell_id, raw_polygon, lat)

                    # geod geometry_area_perimeter returns (area, perimeter)
                    area, perimeter = self.geod.geometry_area_perimeter(polygon)
                    area = abs(area)
                    if area > 0.5 * self.a_earth_m2:
                        area = self.a_earth_m2 - area
                    perimeter = abs(perimeter)
                    
                    # 1. Compactness Calculations
                    # Use the WGS84 Authalic Radius (radius of a sphere with equal surface area)
                    # This ensures the $2\pi R^2(1 - \cos\theta)$ spherical cap area perfectly matches geodetic area
                    R_q = 6371007.1809
                    cos_theta = max(-1.0, min(1.0, 1 - (area / (2 * math.pi * R_q**2))))
                    sin_theta = math.sqrt(max(0.0, 1 - cos_theta**2))
                    p_cap = 2 * math.pi * R_q * sin_theta
                    
                    # Zone Standardized Compactness (Linear) - Kimerling et al.
                    zsc = (p_cap / perimeter) if perimeter > 0 else 0.0
                    
                    # Isoperimetric Quotient (Squared) - Spherical Polsby-Popper
                    ipq = (p_cap ** 2) / (perimeter ** 2) if perimeter > 0 else 0.0
                    
                    # 2. Angular Deviation Calculation
                    # CRITICAL: We MUST use the raw, undensified polygon for angles. 
                    # Segmentizing introduces hundreds of collinear points, driving the angle to 180 and destroying variance.
                    coords = list(raw_polygon.exterior.coords)
                    num_vertices = len(coords) - 1
                    
                    if num_vertices > 2:
                        interior_angles = []
                        for i in range(num_vertices):
                            # In closed rings, coords[-1] is a duplicate of coords[0]
                            prev_idx = i - 1
                            if prev_idx < 0:
                                prev_idx = num_vertices - 1
                            
                            lon1, lat1 = coords[prev_idx]
                            lon2, lat2 = coords[i]
                            lon3, lat3 = coords[(i+1) % num_vertices]
                            
                            az21, _, _ = self.geod.inv(lon2, lat2, lon1, lat1)
                            az23, _, _ = self.geod.inv(lon2, lat2, lon3, lat3)
                            
                            angle = (az23 - az21) % 360
                            # Filter out 'flat' 180-degree angles introduced by intermediate 
                            # edge densification (e.g. ISEA3H pts_per_edge=3). We strictly measure 
                            # topological shear at true convex corners (~90 to ~140 degrees).
                            if not (179.0 <= angle <= 181.0):
                                interior_angles.append(angle)
                            
                        interior_angles = np.array(interior_angles)
                        # np.std with ddof=1 produces sample standard deviation equivalent to statistics.stdev
                        angular_deviation = np.std(interior_angles, ddof=1) if len(interior_angles) > 1 else 0.0
                    else:
                        angular_deviation = 0.0
                    
                    results.append({
                        "grid_name": grid.name,
                        "cell_id": cell_id,
                        "center_lat": lat,
                        "center_lon": lon,
                        "area_m2": area,
                        "zsc": zsc,
                        "ipq": ipq,
                        "angular_deviation": angular_deviation,
                        # Store the shapely geometry for GeoParquet layout
                        "geometry": polygon 
                    })
                    seen_cells.add(cell_id)
                    
        # Convert to GeoDataFrame
        df = pd.DataFrame(results)
        gdf = gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:4326")
        return gdf
