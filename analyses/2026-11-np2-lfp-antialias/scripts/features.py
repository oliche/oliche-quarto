"""Compute ephys-atlas LF / CSD features on old vs fixed NP2 LFP extractions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from one.api import ONE
from brainbox.io.one import SpikeSortingLoader
from brainbox.io.spikeglx import Streamer
from iblatlas.atlas import AllenAtlas
from ephysatlas.feature_computation import compute_features_from_raw
import ibldsp.voltage

file_npz = Path(sys.argv[1])
pid = file_npz.stem.split("_")[0]
d = np.load(file_npz)
one = ONE(base_url="https://alyx.internationalbrainlab.org")
# full probe geometry (x, y, col, row, shank, sample_shift) from the spikeglx meta file
geometry = Streamer(pid=pid, one=one, typ="lf").geometry
# bad channels detected once on the fixed LF so both versions share the same labels
channel_labels, _ = ibldsp.voltage.detect_bad_channels(d["new"], fs=float(d["fs_lf"]), psd_hf_threshold=1.4)
dfs = []
for k in ("old", "new"):
    df = compute_features_from_raw(None, d[k], fs_lf=float(d["fs_lf"]), geometry=geometry, channel_labels=channel_labels,
                                   neuropixel_version=2, features_to_compute=["lf", "csd"], output_dir=None)
    dfs.append(df.assign(version=k))
df = pd.concat(dfs)

ssl = SpikeSortingLoader(pid=pid, one=one, atlas=AllenAtlas())
channels = ssl.load_channels()
df_ch = pd.DataFrame({"axial_um": channels["axial_um"], "lateral_um": channels["lateral_um"], "acronym": channels["acronym"],
                      "atlas_id": channels["atlas_id"]})
df_ch = df_ch.drop_duplicates(["axial_um", "lateral_um"])
# ALF channel coordinates are relative to the bottom-left site of the shank
xy = pd.DataFrame({"channel": np.arange(d["x"].size), "lateral_um": d["x"] - d["x"].min(), "axial_um": d["y"] - d["y"].min(), "label": channel_labels})
xy = xy.merge(df_ch, on=["axial_um", "lateral_um"], how="left")
print(xy.acronym.value_counts(), xy.label.value_counts())
df = df.merge(xy, on="channel")
df.to_parquet(file_npz.with_suffix(".features.pqt"))
