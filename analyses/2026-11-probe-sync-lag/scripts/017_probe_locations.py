"""Data for the 3D figure of the 17 affected BWM insertions: channel locations with Allen region colours, brain mesh.

Run in the ibllib environment. The figure itself is rendered with pyvista by `017_probe_locations_render.py`.

Inputs: `pids.csv` of `sdsc-slurms/2026-11_probe-sync-lag` (column `bwm`), channels from ONE (`SpikeSortingLoader`),
brain mask from the iblatlas `AllenAtlas` label volume.
Outputs: `artifacts/017_channels.pqt` (one row per channel, coordinates in um relative to bregma, rgb in [0, 1]),
`artifacts/017_brain_mesh.npz` (vertices in um, triangular faces).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from brainbox.io.one import SpikeSortingLoader
from iblatlas.atlas import AllenAtlas
from one.api import ONE
from skimage.measure import marching_cubes

ROOT = Path(__file__).parents[1]
ART = ROOT.joinpath("artifacts")
DS = 2  # downsampling of the 25 um label volume for the brain mesh (50 um)
ba = AllenAtlas(25)
pids = pd.read_csv(Path.home().joinpath("PycharmProjects", "ibllib", "sdsc-slurms", "2026-11_probe-sync-lag", "pids.csv"))
pids = pids[pids.bwm].reset_index(drop=True)
pids["label"] = [f"{r.subject}_{r.date}_{r.number:03d}_{r.pname}" for r in pids.itertuples()]

# %% channels of each insertion, coordinates in um, Allen region colours (void / outside the brain in grey)
one = ONE()
dfs = []
for r in pids.itertuples():
    ch = SpikeSortingLoader(pid=r.pid, one=one, atlas=ba).load_channels()
    dfs.append(pd.DataFrame({k: ch[k] for k in ("x", "y", "z", "atlas_id", "acronym")}).assign(pid=r.pid, label=r.label))
channels = pd.concat(dfs, ignore_index=True)
channels[["x", "y", "z"]] *= 1e6
ir = pd.Index(ba.regions.id).get_indexer(channels.atlas_id.abs())
channels[["r", "g", "b"]] = ba.regions.rgb[ir] / 255
channels.loc[channels.atlas_id == 0, ["r", "g", "b"]] = 0.75
channels.to_parquet(ART.joinpath("017_channels.pqt"))

# %% brain mesh: marching cubes on the downsampled brain mask, vertices converted to iblatlas coordinates (um, bregma)
mask = np.pad(ba.label[::DS, ::DS, ::DS] > 0, 1)  # axes (ap, ml, dv), padded so that the surface is closed
verts, faces, _, _ = marching_cubes(mask.astype(np.float32), level=0.5)
iap, iml, idv = ((verts - 1) * DS).T
xyz = np.c_[ba.bc.i2x(iml), ba.bc.i2y(iap), ba.bc.i2z(idv)] * 1e6
np.savez(ART.joinpath("017_brain_mesh.npz"), verts=xyz.astype(np.float32), faces=faces.astype(np.int32))
