"""3D figure of the channel locations of the 17 affected BWM insertions, coloured by Allen region: dorsal and left views.

The brain and channels are rendered with pyvista (VTK, offscreen); labels, leader lines and legend are composed with
matplotlib. Run outside of the ibllib environment:

    uv run --with pyvista --with pandas --with pyarrow --with matplotlib --with seaborn --with scipy \
        scripts/017_probe_locations_render.py

Inputs: `artifacts/017_channels.pqt`, `artifacts/017_brain_mesh.npz` from `017_probe_locations.py`.
Output: `figures/017_probe_locations.png`.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
import seaborn as sns
from scipy.optimize import linear_sum_assignment
from matplotlib.patches import Patch

ROOT = Path(__file__).parents[1]
ART = ROOT.joinpath("artifacts")
WINDOW = (1600, 1400)
N_LEGEND = 24  # number of Allen regions in the legend, by channel count
sns.set_theme(context="notebook", style="white")

VOID = 0.3  # grey level of the channels outside the brain, dark so that they stand out from the brain mesh
channels = pd.read_parquet(ART.joinpath("017_channels.pqt"))
channels.loc[channels.atlas_id == 0, ["r", "g", "b"]] = VOID
mesh = np.load(ART.joinpath("017_brain_mesh.npz"))
brain = pv.PolyData(mesh["verts"], np.c_[np.full(mesh["faces"].shape[0], 3), mesh["faces"]]).smooth_taubin(n_iter=50)
points = pv.PolyData(channels[["x", "y", "z"]].to_numpy())
points["rgb"] = (channels[["r", "g", "b"]].to_numpy() * 255).astype(np.uint8)
# label anchor: the most dorsal channel of each insertion
anchors = channels.loc[channels.groupby("pid", sort=False).z.idxmax(), ["label", "x", "y", "z"]].reset_index(drop=True)
center = np.array([0, -3200, -3000])  # roughly the centre of the brain (um)
VIEWS = {  # camera position relative to the centre, view up vector
    "dorsal view (anterior up)": (np.array([0, 0, 1]), (0, 1, 0)),
    "left view (anterior left)": (np.array([-1, -0.25, 0.35]), (0, 0, 1)),
}


def render(direction, view_up):
    """Render the brain and channels from a direction, return the image and the anchors in image pixel coordinates.

    Parameters
    ----------
    direction : np.ndarray
        (3,) direction from the centre of the brain to the camera.
    view_up : tuple
        (3,) view up vector of the camera.

    Returns
    -------
    img : np.ndarray
        (h, w, 3) uint8 rendered image, cropped to its non-white content.
    uv : np.ndarray
        (n_insertions, 2) column, row pixel coordinates of the label anchors in the cropped image.
    """
    p = pv.Plotter(off_screen=True, window_size=WINDOW)
    p.set_background("white")
    p.enable_depth_peeling()
    p.add_mesh(brain, color="#b9b9b9", opacity=0.13, smooth_shading=True, specular=0.2)
    p.add_mesh(points, scalars="rgb", rgb=True, render_points_as_spheres=True, point_size=11)
    direction = direction / np.linalg.norm(direction)
    p.camera.focal_point = center
    p.camera.position = center + direction * 40000
    p.camera.up = view_up
    p.reset_camera(bounds=brain.bounds)
    p.camera.zoom(1.15)
    img = p.screenshot(return_img=True)
    # world -> normalised device coordinates with the camera matrix, then -> pixels of the screenshot
    h, w = img.shape[:2]
    m = p.camera.GetCompositeProjectionTransformMatrix(w / h, -1, 1)
    m = np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])
    ndc = np.c_[anchors[["x", "y", "z"]].to_numpy(), np.ones(anchors.shape[0])] @ m.T
    ndc = ndc[:, :2] / ndc[:, 3:]
    uv = np.c_[(ndc[:, 0] + 1) / 2 * w, (1 - ndc[:, 1]) / 2 * h]
    p.close()
    rows, cols = np.where(img.min(axis=2) < 250)
    r0, r1, c0, c1 = rows.min() - 10, rows.max() + 10, cols.min() - 10, cols.max() + 10
    return img[r0:r1, c0:c1], uv - [c0, r0]


# %% figure: label column | dorsal view | left view | label column
renders = {title: render(*v) for title, v in VIEWS.items()}
fig = plt.figure(figsize=(20, 9.5))
boxes = [(0.165, 0.12, 0.33, 0.8), (0.505, 0.12, 0.33, 0.8)]
for (title, (img, uv)), box, side in zip(renders.items(), boxes, ("left", "right")):
    ax = fig.add_axes(box)
    ax.imshow(img)
    ax.set_axis_off()
    fig.text(box[0] + box[2] / 2, 0.925, title, ha="center", va="bottom", fontsize=12)
    ax.apply_aspect()  # imshow sets the axes box at draw time, needed before converting pixels to figure coordinates
    fxy = fig.transFigure.inverted().transform(ax.transData.transform(uv))
    xt = 0.16 if side == "left" else 0.84
    ys = np.linspace(0.9, 0.16, fxy.shape[0])
    # label slots assigned by minimum total leader line length (euclidean), which guarantees no crossing lines
    _, order = linear_sum_assignment(np.hypot(fxy[:, :1] - xt, fxy[:, 1:] - ys[np.newaxis, :]).T)
    for i, yt in zip(order, ys):
        fig.add_artist(plt.Line2D([fxy[i, 0], xt], [fxy[i, 1], yt], color="k", lw=0.5, alpha=0.5))
        fig.add_artist(plt.Line2D([fxy[i, 0]], [fxy[i, 1]], marker="o", ms=2.5, color="k"))
        fig.text(xt, yt, anchors.label[i], fontsize=9, va="center", ha="right" if side == "left" else "left")

# legend: the Allen regions with the most channels
counts = channels[channels.atlas_id != 0].groupby("acronym").agg(n=("x", "size"), r=("r", "first"), g=("g", "first"), b=("b", "first"))
counts = counts.sort_values("n", ascending=False).head(N_LEGEND)
handles = [Patch(color=(c.r, c.g, c.b), label=a) for a, c in counts.iterrows()] + [Patch(color=str(VOID), label="outside brain")]
fig.legend(handles=handles, loc="lower center", ncol=13, fontsize=9, frameon=False, handlelength=1, columnspacing=1,
           bbox_to_anchor=(0.5, 0.0))
fig.suptitle(f"Channel locations of the {anchors.shape[0]} shifted BWM insertions, Allen region colours", fontsize=14)
fig.savefig(ROOT.joinpath("figures", "017_probe_locations.png"), dpi=150)
