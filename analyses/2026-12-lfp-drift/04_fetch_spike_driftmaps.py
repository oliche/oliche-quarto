"""Fetch ALL spikes (spikes.times.npy, spikes.depths.npy) from ONE (#2024-05-06#) and cache 2D driftmaps.

For each of the 11 benchmark PIDs:
  - Downloads `alf/{pname}/pykilosort/#2024-05-06#/spikes.{times,depths}.npy` via ONE (skips if already cached).
  - Bins ALL spikes at 10 um depth x 8.192 s time (`bincount2D`, matching lfpack chunks) for both:
      * `R_raw`:    pre-registration spike depths `d_raw = spikes.depths - drift.um_centered(t, d)`
                    (reversing pykilosort's datashift so the original drifting bands appear next to lfpack)
      * `R_stored`: post-registration `spikes.depths` as stored by pykilosort
  - Saves per-PID checkpoint under `data/spike_driftmaps/<short>.npz` (resumable), then merges into
    `data/spike_driftmaps.npz`.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from dredge import motion_util
from iblutil.numerical import bincount2D
from one.api import ONE

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PER_PID_DIR = DATA_DIR / "spike_driftmaps"


def retry(fn, attempts: int = 8, delay: float = 2.0):
    last_err = None
    for k in range(attempts):
        try:
            return fn()
        except Exception as e:
            last_err = e
            print(f"  retry {k + 1}/{attempts}: {e}", flush=True)
            time.sleep(delay * (k + 1))
    raise last_err


def main():
    PER_PID_DIR.mkdir(parents=True, exist_ok=True)
    one = ONE(base_url="https://alyx.internationalbrainlab.org")
    df = pd.read_csv(DATA_DIR / "benchmark_summary.csv")
    cache = np.load(DATA_DIR / "benchmark_drift_cache.npz")
    res = np.load(DATA_DIR / "lfp_drift_results.npz")

    for row in df.itertuples():
        short = row.short
        pid_file = PER_PID_DIR / f"{short}.npz"
        if pid_file.exists():
            print(f"[{row.idx:02d}/11] {short}: already cached in {pid_file.name}, skipping", flush=True)
            continue

        coll = f"alf/{row.pname}/pykilosort"
        t0 = time.perf_counter()
        print(f"[{row.idx:02d}/11] {short} ({row.pname}): loading spikes.times & spikes.depths ...", flush=True)
        ts = retry(
            lambda e=row.eid, c=coll: one.load_dataset(e, "spikes.times.npy", collection=c, revision="2024-05-06")
        )
        ds = retry(
            lambda e=row.eid, c=coll: one.load_dataset(e, "spikes.depths.npy", collection=c, revision="2024-05-06")
        )
        ts = np.asarray(ts, dtype=np.float64)
        ds = np.asarray(ds, dtype=np.float32)
        ok = np.isfinite(ts) & np.isfinite(ds)
        ts, ds = ts[ok], ds[ok]

        # Undo pykilosort datashift registration (depth-centered per depth block) to recover pre-reg depths
        t_ap = cache[f"{short}_t_ap"]
        u_ap = cache[f"{short}_u_ap"]
        d_ap = cache[f"{short}_depths_ap"]
        u_ap_c = u_ap - u_ap.mean(axis=0, keepdims=True)
        me_ap_c = motion_util.get_motion_estimate(u_ap_c.T, time_bin_centers_s=t_ap, spatial_bin_centers_um=d_ap)

        # Evaluate drift in chunks to keep memory low for 40M+ spikes
        d_raw = np.empty_like(ds)
        bs = 2_000_000
        for s0 in range(0, len(ts), bs):
            s1 = min(s0 + bs, len(ts))
            d_raw[s0:s1] = ds[s0:s1] - me_ap_c.disp_at_s(ts[s0:s1], ds[s0:s1], grid=False).astype(np.float32)

        t_c = res[f"{short}_t_c"]
        t_end = float(t_c[-1] + 0.5 * np.median(np.diff(t_c)))

        m_raw = (ts >= 0.0) & (ts <= t_end) & (d_raw >= 0.0) & (d_raw <= 3840.0)
        R_raw, times_b, depths_b = bincount2D(
            ts[m_raw], d_raw[m_raw], xbin=8.192, ybin=10.0, xlim=[0.0, t_end], ylim=[0.0, 3840.0]
        )

        m_st = (ts >= 0.0) & (ts <= t_end) & (ds >= 0.0) & (ds <= 3840.0)
        R_stored, _, _ = bincount2D(
            ts[m_st], ds[m_st], xbin=8.192, ybin=10.0, xlim=[0.0, t_end], ylim=[0.0, 3840.0]
        )

        np.savez_compressed(
            pid_file,
            R_raw=R_raw.astype(np.float32),
            R_stored=R_stored.astype(np.float32),
            times=times_b.astype(np.float32),
            depths=depths_b.astype(np.float32),
            n_spikes=np.int64(len(ts)),
        )
        print(
            f"  [{row.idx:02d}/11] {short} done in {time.perf_counter()-t0:.1f}s: "
            f"{len(ts):,} spikes -> R_raw={R_raw.shape}",
            flush=True,
        )

    # Merge into single archive data/spike_driftmaps.npz
    merged = {}
    for row in df.itertuples():
        short = row.short
        z = np.load(PER_PID_DIR / f"{short}.npz")
        merged[f"{short}_R_raw"] = z["R_raw"]
        merged[f"{short}_R_stored"] = z["R_stored"]
        merged[f"{short}_times"] = z["times"]
        merged[f"{short}_depths"] = z["depths"]
        merged[f"{short}_n_spikes"] = z["n_spikes"]
    out_path = DATA_DIR / "spike_driftmaps.npz"
    np.savez_compressed(out_path, **merged)
    print(f"\nMerged all 11 PIDs into {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
