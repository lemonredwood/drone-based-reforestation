"""
build_results_page.py
Build the web layers and data for the interactive results page (results_page/).

Run from the project root, after the main pipeline:
    python scripts/build_results_page.py

It reruns the planner (same parameters as path_planning.py) to get every mask,
then writes:
    results_page/layers/*.jpg|png   web-sized map layers (10 cm / pixel)
    results_page/data.js            headline figures, tree boxes, waypoints (pixel + lat/lon)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from pyproj import Transformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from path_planning import ReforestationPlanner  # noqa: E402

OUT = "results_page"
LAYERS = os.path.join(OUT, "layers")
SCALE = 2  # downsample factor for web layers (5 cm -> 10 cm per pixel)
CANOPY_MIN_M = 2.0  # vegetation taller than this counts as canopy

# Planner parameters, kept identical to path_planning.py __main__
PARAMS = dict(tree_buffer_px=25, road_brightness=160, road_texture=35,
              max_slope_deg=12, row_spacing_px=40, point_spacing_px=50, simplify_eps_px=10)


def small(arr, resample=Image.NEAREST):
    img = Image.fromarray(arr)
    return img.resize((img.width // SCALE, img.height // SCALE), resample)


def mask_png(mask, rgba, name):
    h, w = mask.shape
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[mask] = rgba
    small(out).save(os.path.join(LAYERS, name), optimize=True)


def chm_png(chm, valid, name):
    # transparent below 0.5 m, then pale lime -> deep green with rising opacity
    h = np.clip(np.nan_to_num(chm), 0, 15) / 15.0
    lo, hi = np.array([214, 240, 120]), np.array([6, 92, 60])
    rgb = (lo[None, None, :] * (1 - h[..., None]) + hi[None, None, :] * h[..., None]).astype(np.uint8)
    alpha = np.where(valid & (np.nan_to_num(chm) > 0.5), (120 + 135 * h).astype(np.uint8), 0).astype(np.uint8)
    small(np.dstack([rgb, alpha]), Image.BILINEAR).save(os.path.join(LAYERS, name), optimize=True)


def main():
    os.makedirs(LAYERS, exist_ok=True)
    p = PARAMS
    planner = ReforestationPlanner()
    planner.load_trees(buffer=p["tree_buffer_px"])
    planner.detect_roads(brightness_thresh=p["road_brightness"], texture_thresh=p["road_texture"])
    planner.calculate_slope(max_degrees=p["max_slope_deg"])
    planner.find_viable_area()
    drops = planner.generate_path(row_spacing=p["row_spacing_px"], point_spacing=p["point_spacing_px"])
    waypoints = planner.simplify_path(drops, epsilon=p["simplify_eps_px"])
    H, W = planner.height, planner.width

    with rasterio.open(planner.ORTHO_PATH) as src:
        transform, crs = src.transform, src.crs
        res = src.res[0]
    px_m2 = res * res
    with rasterio.open("outputs/chm.tif") as src:
        chm = src.read(1)[:H, :W].astype(np.float32)
        if src.nodata is not None:
            chm[chm == src.nodata] = np.nan

    valid = planner.ortho_mask
    ortho = planner.ortho[:, :, :3].copy()
    ortho[~valid] = 0
    small(ortho, Image.LANCZOS).convert("RGB").save(os.path.join(LAYERS, "ortho.jpg"), quality=82, optimize=True)

    # Exclusion layers, each one only where the data is valid
    trees_x = planner.forest_mask & valid
    roads_x = planner.road_mask & valid & ~trees_x
    steep_x = ~planner.slope_mask & valid & ~trees_x & ~roads_x
    zone = planner.viable_area & valid
    other = valid & ~trees_x & ~roads_x & ~steep_x & ~zone
    mask_png(trees_x, (214, 64, 69, 120), "trees_buffer.png")
    mask_png(roads_x, (40, 44, 52, 150), "roads.png")
    mask_png(steep_x, (240, 150, 40, 150), "steep.png")
    mask_png(zone, (120, 230, 110, 120), "zone.png")
    chm_png(chm, valid, "chm.png")

    # Figures
    m2 = lambda m: float(m.sum() * px_m2)
    canopy = valid & (np.nan_to_num(chm) > CANOPY_MIN_M)
    seg = np.diff(waypoints.astype(float), axis=0) if len(waypoints) > 1 else np.zeros((0, 2))
    flight_m = float(np.hypot(seg[:, 0], seg[:, 1]).sum() * res)

    trees = pd.read_csv(planner.TREE_CSV)
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    def lonlat(col, row):
        x, y = transform * (col + 0.5, row + 0.5)
        lon, lat = to_ll.transform(x, y)
        return round(lat, 7), round(lon, 7)

    centre = lonlat(W / 2, H / 2)
    data = {
        "size": [W, H],
        "scale": SCALE,
        "res_m": res,
        "crs": str(crs),
        "centre_latlon": centre,
        "params": p,
        "figures": {
            "surveyed_m2": m2(valid),
            "trees": int(len(trees)),
            "tree_score_median": float(trees["score"].median()),
            "canopy_pct": float(canopy.sum() / valid.sum() * 100),
            "canopy_max_m": float(np.nanmax(np.where(valid, chm, np.nan))),
            "zone_m2": m2(zone),
            "drops": int(len(drops)),
            "waypoints": int(len(waypoints)),
            "flight_m": flight_m,
        },
        "breakdown_m2": {
            "trees": m2(trees_x), "roads": m2(roads_x), "steep": m2(steep_x),
            "zone": m2(zone), "other": m2(other),
        },
        "trees": [[int(r.xmin), int(r.ymin), int(r.xmax - r.xmin), int(r.ymax - r.ymin), round(float(r.score), 2)]
                  for r in trees.itertuples()],
        "drops": [[int(x), int(y)] for x, y in drops],
        "waypoints": [[int(x), int(y), *lonlat(x, y)] for x, y in waypoints],
    }
    with open(os.path.join(OUT, "data.js"), "w") as f:
        f.write("window.RESULTS=" + json.dumps(data, separators=(",", ":")) + ";\n")
    print(json.dumps({k: data[k] for k in ("figures", "breakdown_m2", "centre_latlon")}, indent=1))
    print(f"Wrote {OUT}/data.js and {len(os.listdir(LAYERS))} layers")


if __name__ == "__main__":
    main()
