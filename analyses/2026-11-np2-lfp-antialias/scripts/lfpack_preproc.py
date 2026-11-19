"""Run the lfpack canonical LFP pre-processing on the old / fixed NP2 LF and show 3 s in viewephys.

The lfpack stage 1 (``lfpack.compress_bin_to_h5`` before the codec) is reproduced on the 25 s snippets:
bad channels -> 0.5 Hz highpass -> interpolation -> CAR -> FIR decimation 2500 -> 250 Hz -> NP2 Cadzow.
Saturation muting is skipped (no saturation in this window).
"""
import sys
from pathlib import Path

import ibldsp.voltage
import numpy as np
import pandas as pd
import scipy.signal
import spikeglx
from brainbox.io.spikeglx import Streamer
from iblatlas.regions import BrainRegions
from lfpack import cadzow_lfp_kwargs
from one.api import ONE
from viewephys.gui import create_app, viewephys

PID = "2dc9f15a-1664-4428-b4e0-62dba4e89f69"
DATA = Path(__file__).parents[1].joinpath("artifacts")  # large, git-ignored
OUT = Path.home().joinpath("Documents", "figures")
DATE = "2026-11-19"
T_SNIPPET, T_SHOW, DUR = 600.0, 618.5, 3.0  # snippet start, display start (s), display duration (s)
BAND = (30, 90)  # band-pass shown on the fixed LF (atlas gamma band)
Q = 10
# usage: lfpack_preproc.py [--show] [--bandpass] [--bpr-only] [--upsample 3]

d = np.load(DATA.joinpath(f"{PID}_{int(T_SNIPPET)}.npz"))
one = ONE(base_url="https://alyx.internationalbrainlab.org")
sr_lf = Streamer(pid=PID, one=one, typ="lf")
meta = sr_lf.meta.copy()
s2v = sr_lf.sample2volts[: sr_lf.nc - sr_lf.nsync]

# write both LF versions as SpikeGLX int16 binaries (with the zeroed sync channel) next to a copy of the LF meta
pre = {}
for k in ("old", "new"):
    file_bin = DATA.joinpath(f"{PID}_{k}.imec.lf.bin")
    ns = d[k].shape[1]
    int16 = np.zeros((ns, sr_lf.nc), dtype=np.int16)
    int16[:, : d[k].shape[0]] = np.round(d[k].T / s2v).astype(np.int16)
    int16.tofile(file_bin)
    meta.update(fileSizeBytes=int16.nbytes, fileTimeSecs=ns / sr_lf.fs)
    spikeglx.write_meta_data(meta, file_bin.with_suffix(".meta"))

    sr = spikeglx.Reader(file_bin)
    h = spikeglx.geometry_from_meta(sr.meta, nc=sr.nc - sr.nsync, sort=True)
    if k == "old":  # same bad-channel labels for both versions, detected as lfpack does
        channel_labels = ibldsp.voltage.detect_bad_channels_cbin(sr)
    cadzow_params = {"bad_channels_as_missing": True, **cadzow_lfp_kwargs(h)}
    file_npy = DATA.joinpath(f"{PID}_{k}_lfpack.npy")
    if not file_npy.exists():
        ibldsp.voltage.resample_denoise_lfp_cbin(
        sr, q=Q, output=file_npy, dtype=np.float32, channel_labels=channel_labels,
        highpass_cutoff=0.5, car=True, cadzow_kwargs=cadzow_params, n_jobs=1)
    pre[k] = np.load(file_npy).T  # (nc, ns) at 250 Hz, file channel order
    # bipolar referencing: first spatial difference along each column / inter-site distance, times sigma.
    # sigma=-1 turns the scaled difference into the electric field E = -dV/dy (V/m), no conductivity involved
    bpr = ibldsp.voltage.current_source_density(pre[k], h=sr.geometry, n=1, scale=True, sigma=-1)
    pre[f"{k}_bpr"] = np.nan_to_num(bpr)
print("channel labels", np.unique(channel_labels, return_counts=True))

fs = sr_lf.fs / Q
sl = slice(int((T_SHOW - T_SNIPPET) * fs), int((T_SHOW - T_SNIPPET + DUR) * fs))
sos = scipy.signal.butter(4, BAND, fs=fs, btype="bandpass", output="sos")
views = {
    "after (fix)": pre["new"],
    "before (bug)": pre["old"],
    "before - after": pre["old"] - pre["new"],
    "BPR after (fix)": pre["new_bpr"],
    "BPR before (bug)": pre["old_bpr"],
    "BPR before - after": pre["old_bpr"] - pre["new_bpr"],
}
if "--bandpass" in sys.argv:
    views[f"after (fix), {BAND[0]}-{BAND[1]} Hz"] = scipy.signal.sosfiltfilt(sos, pre["new"])
print({k: float(np.std(v[:, sl])) for k, v in views.items()})
diff_db = {a: 20 * np.log10(np.std(views[a][:, sl]) / np.std(views[b][:, sl]))
           for a, b in (("before - after", "after (fix)"), ("BPR before - after", "BPR after (fix)"))}
if "--bpr-only" in sys.argv:
    views = {k: v for k, v in views.items() if k in ("BPR after (fix)", "BPR before (bug)")}
# display only: FFT interpolation in time (spectrum zero-padded) on the full 25 s, then cropped
UPSAMPLE = int(sys.argv[sys.argv.index("--upsample") + 1]) if "--upsample" in sys.argv else 1
if UPSAMPLE > 1:
    views = {k: scipy.signal.resample(v, v.shape[1] * UPSAMPLE, axis=1) for k, v in views.items()}
    fs, sl = fs * UPSAMPLE, slice(sl.start * UPSAMPLE, sl.stop * UPSAMPLE)

# channel headers sorted by depth, with brain regions from the ALF channels
ch = pd.read_parquet(DATA.joinpath(f"{PID}_600.features.pqt")).query("version == 'new'").set_index("channel").sort_index()
order = np.lexsort((ch.lateral_um.values, ch.axial_um.values))
channels = {"x": ch.lateral_um.values[order], "y": ch.axial_um.values[order], "atlas_id": ch.atlas_id.values[order]}

app = create_app()
br = BrainRegions()
windows = {}
for title, v in views.items():
    windows[title] = viewephys(v[order][:, sl], fs=fs, channels=channels, br=br, title=title, t0=T_SHOW)
    windows[title].resize(900, 900)
# same display gain within each group, taken from the fixed version
for ref, others in (("after (fix)", ("before (bug)", "before - after")),
                    ("BPR after (fix)", ("BPR before (bug)", "BPR before - after"))):
    if ref in windows:
        for title in others:
            if title in windows:
                windows[title].ctrl.set_gain(windows[ref].ctrl.gain)
        print(f"{ref}: gain {windows[ref].ctrl.gain} dB")
app.processEvents()
suffix = f"_{int(fs)}Hz" if UPSAMPLE > 1 else ""
for title, w in windows.items():
    slug = title.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "").replace("_-_", "_minus_")
    w.grab().save(str(OUT.joinpath(f"{DATE}_np2_lfpack_viewephys_{slug}{suffix}.png")))
print({k: f"{v:.1f} dB re signal" for k, v in diff_db.items()})
if "--show" in sys.argv:
    app.exec()
