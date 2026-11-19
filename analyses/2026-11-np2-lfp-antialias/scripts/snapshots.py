"""viewephys screenshots of the LFP before / after the NP2 anti-aliasing fix, same window and gain."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal
from iblatlas.regions import BrainRegions
from viewephys.gui import create_app, viewephys

PID = "2dc9f15a-1664-4428-b4e0-62dba4e89f69"
DATA = Path(__file__).parents[1].joinpath("artifacts")  # large, git-ignored
OUT = Path.home().joinpath("Documents", "figures")
DATE = "2026-11-19"
FS_LF = 2_500
T0_SNIPPET = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0  # seconds into the 25 s snippet
DUR = 0.5

d = np.load(DATA.joinpath(f"{PID}_600.npz"))
ch = pd.read_parquet(DATA.joinpath(f"{PID}_600.features.pqt")).query("version == 'new'").set_index("channel").sort_index()
order = np.lexsort((ch.lateral_um.values, ch.axial_um.values))
channels = {"x": ch.lateral_um.values[order], "y": ch.axial_um.values[order], "atlas_id": ch.atlas_id.values[order]}
# same pre-processing as the atlas LF features (0.5-300 Hz) would hide the effect: show the full LF band (> 2 Hz)
sos = scipy.signal.butter(3, 2, fs=FS_LF, btype="highpass", output="sos")
i0 = int(T0_SNIPPET * FS_LF)
sl = slice(i0, i0 + int(DUR * FS_LF))
lf = {k: scipy.signal.sosfiltfilt(sos, d[k])[order][:, sl] for k in ("old", "new")}
lf["old - new"] = lf["old"] - lf["new"]
lf["old - new x10"] = lf["old - new"] * 10  # +20 dB

app = create_app()
br = BrainRegions()
views = {}
for k, title in zip(lf.keys(), ("before (bug)", "after (fix)", "before - after", "before - after (+20 dB)")):
    views[k] = viewephys(lf[k], fs=FS_LF, channels=channels, br=br, title=title, t0=600 + T0_SNIPPET)
    views[k].resize(900, 900)
gain = views["new"].ctrl.gain  # auto gain of the fixed LF, applied to all three windows
for k, v in views.items():
    v.ctrl.set_gain(gain)
print(f"display gain {gain} dB")
app.processEvents()
for k, v in views.items():
    v.grab().save(str(OUT.joinpath(f"{DATE}_np2_lfp_viewephys_{k.replace(' - ', '_minus_').replace(' ', '_')}.png")))
if "--show" in sys.argv:
    app.exec()

# %% assemble the four screenshots, cropped to the data panel
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

fig, axs = plt.subplots(1, 4, figsize=(20, 6.2))
for ax, (k, title) in zip(axs, zip(lf.keys(), ("before (bug)", "after (fix)", "before - after", "before - after, x10 (+20 dB)"))):
    img = mpimg.imread(OUT.joinpath(f"{DATE}_np2_lfp_viewephys_{k.replace(' - ', '_minus_').replace(' ', '_')}.png"))
    h, w = img.shape[:2]
    ax.imshow(img[int(0.14 * h): int(0.935 * h), int(0.235 * w): int(0.865 * w)])
    ax.set_title(title, fontsize=14)
    ax.axis("off")
fig.suptitle(f"viewephys, LFP > 2 Hz, KM_012 probe01c (CA1 bottom, CA3 top), same display gain ({gain:.1f} dB) unless noted", fontsize=14)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(OUT.joinpath(f"{DATE}_np2_lfp_antialias_viewephys.png"), dpi=120)
