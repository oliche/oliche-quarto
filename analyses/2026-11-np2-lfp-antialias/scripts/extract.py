"""Re-extract NP2 LFP with the old (bugged) and fixed anti-aliasing filters (ibl-neuropixel#102)."""
import sys
from pathlib import Path

import numpy as np
import scipy.signal
from one.api import ONE
from brainbox.io.spikeglx import Streamer

PID = sys.argv[1] if len(sys.argv) > 1 else "2dc9f15a-1664-4428-b4e0-62dba4e89f69"
T0, DURATION, PAD = float(sys.argv[2]) if len(sys.argv) > 2 else 600.0, 25.0, 1.0
OUT = Path(__file__).parents[1].joinpath("artifacts")  # large, git-ignored
OUT.mkdir(exist_ok=True)

one = ONE(base_url="https://alyx.internationalbrainlab.org")
sr_ap = Streamer(pid=PID, one=one, typ="ap", remove_cached=True)
sr_lf = Streamer(pid=PID, one=one, typ="lf", remove_cached=True)
fs_ap, fs_lf = sr_ap.fs, sr_lf.fs
ratio = int(round(fs_ap / fs_lf))
print(sr_ap.nc, sr_ap.ns / fs_ap, fs_ap, fs_lf, sr_ap.major_version, sr_ap.meta.get("imDatPrb_type"))

# raw AP with a padding on each side to avoid filtfilt edge effects; aligned on LF decimation grid
s0 = int(round((T0 - PAD) * fs_lf)) * ratio
s1 = s0 + int(round((DURATION + 2 * PAD) * fs_lf)) * ratio
ap = sr_ap[s0:s1, : sr_ap.nc - sr_ap.nsync].T.astype(np.float64)

# NP2Converter.extract_lfp: sosfiltfilt on the 30 kHz chunk, then decimation [:, ::ratio]
sos = {
    "old": scipy.signal.butter(N=2, Wn=1000 / fs_lf / 2, btype="lowpass", output="sos"),  # 3 kHz
    "new": scipy.signal.butter(N=4, Wn=0.8 * fs_lf / 2, fs=fs_ap, btype="lowpass", output="sos"),  # 1 kHz
}
ipad = int(PAD * fs_lf)
lfs = {k: scipy.signal.sosfiltfilt(s, ap)[:, ::ratio][:, ipad:-ipad].astype(np.float32) for k, s in sos.items()}
# registered LF file (produced by the bugged converter)
l0 = s0 // ratio + ipad
lfs["registered"] = sr_lf[l0: l0 + int(DURATION * fs_lf), : sr_lf.nc - sr_lf.nsync].T.astype(np.float32)
# 1 s of AP, high-passed, to look at the spikes responsible for the aliasing
sos_hp = scipy.signal.butter(3, 300, fs=fs_ap, btype="highpass", output="sos")
ap_hp = scipy.signal.sosfiltfilt(sos_hp, ap[:, int(PAD * fs_ap): int((PAD + 1) * fs_ap)]).astype(np.float32)

np.savez(OUT.joinpath(f"{PID}_{int(T0)}.npz"), **lfs, ap_hp=ap_hp, fs_ap=fs_ap, fs_lf=fs_lf, t0=T0,
         x=sr_ap.geometry["x"], y=sr_ap.geometry["y"], shank=sr_ap.geometry.get("shank", np.zeros(sr_ap.nc)))
for k in ("old", "registered"):
    d = lfs[k] - lfs["new"] if k == "old" else lfs[k] - lfs["old"]
    print(k, "rel. diff", np.linalg.norm(d) / np.linalg.norm(lfs["new"] if k == "old" else lfs["old"]))
