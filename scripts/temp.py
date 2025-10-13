"""
sim_video.py
Create a polished 2.5D reforestation simulation video using:
 - orthophoto (georeferenced TIFF preferred)
 - chm.tif OR (dsm.tif + dtm.tif)
 - path.csv (x_pixel,y_pixel or x,y or bounding boxes)
 - tree_positions.csv (optional)

Place this file in your project's scripts/ folder and run:
 python sim_video.py

Outputs (scripts/outputs/sim_video.mp4, sim_trajectory.csv, sim_snapshot.png)
"""
import os, math, time, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import rasterio
from matplotlib.patches import Circle
import imageio

# -------- CONFIG (relative to this script) ----------
BASE = os.path.dirname(os.path.abspath(__file__))   # scripts/
PROJECT = os.path.abspath(os.path.join(BASE, ".."))

ORTHO_CANDIDATES = [
    os.path.join(PROJECT, "data", "odm_orthophoto", "odm_orthophoto.tif"),
    os.path.join(PROJECT, "worlds", "odm_orthophoto.tif"),
]
ORTHO_PNG_FALLBACK = os.path.join(PROJECT, "worlds", "textures", "ground.png")

CHM_CANDIDATES = [
    os.path.join(BASE, "outputs", "chm.tif"),
    os.path.join(PROJECT, "outputs", "chm.tif"),
]
DSM_CANDIDATES = [
    os.path.join(PROJECT, "data", "odm_dem", "dsm.tif"),
    os.path.join(BASE, "outputs", "dsm.tif"),
]
DTM_CANDIDATES = [
    os.path.join(PROJECT, "data", "odm_dem", "dtm.tif"),
    os.path.join(BASE, "outputs", "dtm.tif"),
]

PATH_CSV = "outputs/path.csv"
TREE_CSV = 'outputs/tree_positions.csv'
OUT_DIR = "outputs/sim_results"
os.makedirs(OUT_DIR, exist_ok=True)

# Visualization params
FPS = 25
DURATION_SEC = 20          # final video length (approx)
VID_W = 1280               # output width
VID_H = 720                # output height
AVOID_R_PIX = 28           # avoidance radius in image pixels
DRONE_STEP_PX = 8.0        # pixels per frame move speed (visual)
VERTICAL_SCALE = 0.6       # how many pixels represent 1 meter (visual scaling)
CHM_ALPHA = 0.45           # overlay alpha

# ----- helper: find first existing path -----
def first_existing(cands):
    for p in cands:
        if p and os.path.exists(p):
            return p
    return None

# ----- load orthophoto (prefer georeferenced TIFF) -----
def load_orthophoto():
    tif = first_existing(ORTHO_CANDIDATES)
    if tif:
        src = rasterio.open(tif)
        arr = src.read([1,2,3])
        img = np.transpose(arr, (1,2,0))
        # normalize if needed
        if img.dtype != np.uint8:
            img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)
        transform = src.transform
        src.close()
        return img, transform
    # fallback PNG
    if os.path.exists(ORTHO_PNG_FALLBACK):
        import imageio
        img = imageio.imread(ORTHO_PNG_FALLBACK)
        return img, None
    raise FileNotFoundError("No orthophoto found. Put odm_orthophoto.tif in data/odm_orthophoto or ground.png in worlds/textures.")

# ----- load CHM (or compute from DSM - DTM) -----
def load_chm():
    chm_p = first_existing(CHM_CANDIDATES)
    if chm_p:
        with rasterio.open(chm_p) as s:
            return s.read(1)
    # try DSM & DTM
    dsm_p = first_existing(DSM_CANDIDATES)
    dtm_p = first_existing(DTM_CANDIDATES)
    if dsm_p and dtm_p:
        with rasterio.open(dsm_p) as s1, rasterio.open(dtm_p) as s2:
            dsm = s1.read(1); dtm = s2.read(1)
            # basic alignment assumed
            chm = dsm - dtm
            return chm
    # fallback synthetic
    return None

def load_path():
    if not os.path.exists(PATH_CSV):
        raise FileNotFoundError(f"Path CSV not found at {PATH_CSV}")
    df = pd.read_csv(PATH_CSV)
    # normalize columns to x_pixel,y_pixel
    if 'x_pixel' in df.columns and 'y_pixel' in df.columns:
        return df[['x_pixel','y_pixel']]
    if 'x' in df.columns and 'y' in df.columns:
        return df.rename(columns={'x':'x_pixel','y':'y_pixel'})[['x_pixel','y_pixel']]
    if {'xmin','ymin','xmax','ymax'}.issubset(df.columns):
        df['x_pixel'] = (df['xmin'] + df['xmax'])/2.0
        df['y_pixel'] = (df['ymin'] + df['ymax'])/2.0
        return df[['x_pixel','y_pixel']]
    raise ValueError("path.csv missing expected columns (x_pixel,y_pixel or x,y or bounding boxes)")

def load_trees():
    if not os.path.exists(TREE_CSV):
        return []
    df = pd.read_csv(TREE_CSV)
    pts = []
    for _, r in df.iterrows():
        if {'xmin','ymin','xmax','ymax'}.issubset(df.columns):
            cx = (r['xmin']+r['xmax'])/2.0; cy = (r['ymin']+r['ymax'])/2.0
        elif {'x','y'}.issubset(df.columns):
            cx,cy = r['x'], r['y']
        elif {'x_pixel','y_pixel'}.issubset(df.columns):
            cx,cy = r['x_pixel'], r['y_pixel']
        else:
            continue
        pts.append((float(cx), float(cy)))
    return pts

# ---- reactive avoidance (pixel coords) ----
def reactive_step(pos, target, trees, avoid_r=AVOID_R_PIX):
    dx = target[0] - pos[0]; dy = target[1] - pos[1]
    dist = math.hypot(dx,dy)
    if dist < 1e-8:
        return pos
    # if any tree within avoid_r, sidestep to right
    for tx,ty in trees:
        d = math.hypot(tx-pos[0], ty-pos[1])
        if d < avoid_r:
            vx,vy = dx/dist, dy/dist
            sx,sy = vy, -vx
            newpos = (pos[0] + sx*avoid_r*0.95, pos[1] + sy*avoid_r*0.95)
            return newpos
    step = min(DRONE_STEP_PX, dist)
    nx = pos[0] + (dx/dist)*step
    ny = pos[1] + (dy/dist)*step
    return (nx,ny)

# ---- build frames and write video ----
def build_video():
    print("Loading orthophoto...")
    img, transform = load_orthophoto()
    H, W = img.shape[0], img.shape[1]
    # rescale background to target VID_W x VID_H keeping aspect
    aspect = W / H
    if (VID_W / VID_H) > aspect:
        # fit by height
        new_h = VID_H
        new_w = int(aspect * new_h)
    else:
        new_w = VID_W
        new_h = int(new_w / aspect)
    import cv2
    bg = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    print("Loading CHM (or DSM/DTM)...")
    chm = load_chm()
    if chm is not None:
        # rescale chm to same size as bg if needed
        chm_img = chm.astype(np.float32)
        chm_resized = cv2.resize(chm_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        chm_min, chm_max = np.nanmin(chm_resized), np.nanmax(chm_resized)
        if chm_max - chm_min < 1e-3:
            chm_norm = np.clip(chm_resized - chm_min, 0, 1.0)
        else:
            chm_norm = (chm_resized - chm_min) / (chm_max - chm_min)
        # colorize
        from matplotlib import cm
        cmap = cm.get_cmap('inferno')
        chm_rgba = (cmap(chm_norm)[:,:,:3] * 255).astype(np.uint8)
    else:
        chm_norm = None
        chm_rgba = None
        print("No CHM available — CHM overlay disabled.")

    print("Loading path and trees...")
    path_df = load_path()
    trees = load_trees()
    if len(trees) == 0:
        print("No tree CSV — sampling pseudo trees from path.")
        for i, r in path_df.iloc[::8].iterrows():
            trees.append((r['x_pixel'], r['y_pixel']))

    # convert waypoints pixel coords -> resized image coords (assume original orthophoto pixel grid)
    # If the orthophoto loaded from TIFF, its width/height are W,H used above.
    # mapping: new_x = col * new_w / W_orig, new_y = row * new_h / H_orig
    W_orig = img.shape[1]; H_orig = img.shape[0]
    waypoints = []
    for _, r in path_df.iterrows():
        cx = float(r['x_pixel']); cy = float(r['y_pixel'])
        nx = cx * new_w / W_orig
        ny = cy * new_h / H_orig
        # sample altitude from chm_resized if available
        if chm is not None:
            rr = int(min(new_h-1, max(0, round(ny))))
            cc = int(min(new_w-1, max(0, round(nx))))
            z = float(chm_resized[rr, cc])
        else:
            z = 1.0
        waypoints.append((nx, ny, z))

    # map trees to resized coords + sample heights
    tree_r = []
    for tx,ty in trees:
        nx = tx * new_w / W_orig
        ny = ty * new_h / H_orig
        if chm is not None:
            rr = int(min(new_h-1, max(0, round(ny))))
            cc = int(min(new_w-1, max(0, round(nx))))
            th = float(chm_resized[rr, cc])
        else:
            th = 2.0
        tree_r.append((nx, ny, th))

    # compute total frames
    total_frames = int(FPS * DURATION_SEC)
    # spread movement across frames equally by distance
    # generate a continuous list of positions by interpolating along path
    positions = []
    altitudes = []
    # break path into segments and allocate frames proportional to length
    seg_lens = []
    for i in range(len(waypoints)-1):
        x1,y1,_ = waypoints[i]; x2,y2,_ = waypoints[i+1]
        seg_lens.append(math.hypot(x2-x1, y2-y1))
    total_len = sum(seg_lens) + 1e-9
    # frames per segment
    frames_per_seg = [max(1, int(total_frames * (L/total_len))) for L in seg_lens]
    # clamp total to total_frames
    if sum(frames_per_seg) < total_frames:
        frames_per_seg[-1] += (total_frames - sum(frames_per_seg))

    for i, fcount in enumerate(frames_per_seg):
        x1,y1,z1 = waypoints[i]; x2,y2,z2 = waypoints[i+1]
        for t in np.linspace(0,1,fcount,endpoint=False):
            px = x1*(1-t) + x2*t
            py = y1*(1-t) + y2*t
            pz = z1*(1-t) + z2*t
            positions.append((px,py))
            altitudes.append(pz)

    # if too few frames, pad last waypoint
    while len(positions) < total_frames:
        positions.append((waypoints[-1][0], waypoints[-1][1]))
        altitudes.append(waypoints[-1][2])

    # writer
    out_video = os.path.join(OUT_DIR, "sim_video.mp4")
    writer = imageio.get_writer(out_video, fps=FPS, codec='libx264', quality=8)

    print(f"Rendering {total_frames} frames to {out_video} ...")
    t0 = time.time()
    # prepare mpl figure for rendering frames (off-screen)
    matplotlib.use("Agg")
    fig = plt.figure(figsize=(VID_W/100, VID_H/100), dpi=100)
    ax = fig.add_axes([0,0,1,1])
    ax.axis('off')

    traj = []
    for idx in range(total_frames):
        # start from background
        canvas = bg.copy()
        # optionally overlay CHM heatmap
        if chm_rgba is not None:
            # combine with alpha
            overlay = chm_rgba.copy()
            if overlay.shape[0] != canvas.shape[0] or overlay.shape[1] != canvas.shape[1]:
                overlay = cv2.resize(overlay, (canvas.shape[1], canvas.shape[0]), interpolation=cv2.INTER_LINEAR)
            cv2.addWeighted(overlay, CHM_ALPHA, canvas, 1.0-CHM_ALPHA, 0, canvas)
        # draw trees: draw base shadow + vertical marker (simple)
        for (tx,ty,th) in tree_r:
            rr = int(round(ty)); cc = int(round(tx))
            # shadow
            rr0 = max(0,min(canvas.shape[0]-1, rr+2))
            cv2.ellipse(canvas, (cc, rr0), (8,4), 0, 0, 360, (30,30,30), -1)
            # trunk rectangle (visual height = th * VERTICAL_SCALE)
            hpx = max(6, int(th * VERTICAL_SCALE * 6))
            x0 = max(0, int(cc-4)); x1 = min(canvas.shape[1]-1, int(cc+4))
            y1 = rr0-1; y0 = max(0, y1 - hpx)
            cv2.rectangle(canvas, (x0,y0), (x1,y1), (20,100,20), -1)
            # canopy circle on top
            cv2.circle(canvas, (cc, max(0,y0)), int(max(4, min(12, int(th*0.8)))), (34,139,34), -1)

        # draw path (thin line) and waypoints
        pts = np.array([[int(p[0]), int(p[1])] for p in positions[:idx+1]])
        if pts.shape[0] > 1:
            for j in range(pts.shape[0]-1):
                cv2.line(canvas, tuple(pts[j]), tuple(pts[j+1]), (255,215,0), 1)
        # waypoints as small dots
        for wp in waypoints[::max(1, len(waypoints)//80)]:
            cv2.circle(canvas, (int(wp[0]), int(wp[1])), 2, (200,50,50), -1)

        # draw drone at current pos
        px,py = positions[idx]
        alt = altitudes[idx]
        # bobbing
        bob = math.sin(idx*0.15)*1.5
        # shadow scale depends on altitude
        shadow_r = int(max(6, 10 + alt * 1.2))
        cv2.ellipse(canvas, (int(px), int(py)+6), (shadow_r, int(shadow_r*0.4)), 0, 0, 360, (20,20,20), -1)
        # drone body: central circle + 4 rotors
        cv2.circle(canvas, (int(px), int(py)), 6, (50,200,250), -1)
        # arms
        arm_len = 14
        for ang in [0, math.pi/2, math.pi, 3*math.pi/2]:
            dx = int(math.cos(ang)*arm_len); dy = int(math.sin(ang)*arm_len)
            cv2.line(canvas, (int(px),int(py)), (int(px+dx), int(py+dy)), (30,30,30), 2)
            cv2.circle(canvas, (int(px+dx), int(py+dy)), 5, (60,60,60), -1)
        # optional heading arrow (tiny)
        cv2.rectangle(canvas, (int(px)-2, int(py)-2), (int(px)+2,int(py)+2), (255,255,255), 1)

        # put frame into writer
        writer.append_data(canvas)
        traj.append((idx, px, py, alt))

        if idx % 50 == 0:
            print(f"frame {idx}/{total_frames}")

    writer.close()
    t1 = time.time()
    print(f"Rendered video in {t1-t0:.1f}s -> {out_video}")

    # save trajectory CSV
    df_tr = pd.DataFrame(traj, columns=['frame','x','y','alt_m'])
    df_tr.to_csv(os.path.join(OUT_DIR, "sim_trajectory.csv"), index=False)
    # save a snapshot (last frame) for slides
    import cv2 as _cv
    _cv.imwrite(os.path.join(OUT_DIR,"sim_snapshot.png"), canvas[:, :, ::-1])  # canvas is BGR, convert to RGB order
    print("Saved sim_snapshot.png and sim_trajectory.csv in", OUT_DIR)

if __name__ == "__main__":
    try:
        import cv2
    except Exception:
        print("This script requires OpenCV (cv2). Install with:\n pip install opencv-python")
        sys.exit(1)
    build_video()