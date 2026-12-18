"""Cache precomputed AP drift (ONE #2024-05-06#) and probe metadata for the 11 benchmark PIDs.

Reads:
  - /Users/olivier/Documents/ibldevtools/olivier/BENCHMARKS.py
  - ONE (alf/{pname}/pykilosort/#2024-05-06#/drift.{times,um}.npy, drift_depths.um.npy)
  - /Users/olivier/Documents/datadisk/lfp-processing/lfpack/v05_bwm/lf_compressed_v05_a2p5_fine_all_bwm.h5

Writes:
  - data/benchmark_drift_cache.npz  (per-PID AP drift arrays, depths, times, geometry, atlas_ids, labels)
  - data/benchmark_summary.csv      (per-PID overview table)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from iblatlas.regions import BrainRegions
from lfpack import LFPackReader
from one.api import ONE

sys.path.insert(0, "/Users/olivier/Documents/ibldevtools/olivier")
from BENCHMARKS import pids as BENCHMARK_PIDS

H5_PATH = Path("/Users/olivier/Documents/datadisk/lfp-processing/lfpack/v05_bwm/lf_compressed_v05_a2p5_fine_all_bwm.h5")
OUT_DIR = Path(__file__).resolve().parent / "data"


def retry(fn, attempts: int = 8, delay: float = 1.5):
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
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    one = ONE(base_url="https://alyx.internationalbrainlab.org")
    br = BrainRegions()

    arrays = {}
    rows = []

    for idx, pid in enumerate(BENCHMARK_PIDS):
        short = pid[:8]
        eid, pname = retry(lambda p=pid: one.pid2eid(p))
        coll = f"alf/{pname}/pykilosort"
        drift = retry(lambda e=eid, c=coll: one.load_object(e, "drift", collection=c, revision="2024-05-06"))
        depths = retry(
            lambda e=eid, c=coll: one.load_dataset(e, "drift_depths.um.npy", collection=c, revision="2024-05-06")
        ).ravel().astype(np.float32)

        t_ap = np.asarray(drift["times"], dtype=np.float64)
        u_ap = np.asarray(drift["um"], dtype=np.float32)  # (n_t, n_depths)

        with LFPackReader(H5_PATH, recording=pid) as sr:
            ch = sr.channels_full
            fs = float(sr.fs)
            ns = int(sr.ns)
            t0 = float(sr._sample_to_time(0))
            t1 = float(sr._sample_to_time(ns - 1))
            y_full = np.asarray(sr.geometry_full["y"], dtype=np.float32)
            x_full = np.asarray(sr.geometry_full["x"], dtype=np.float32)
            labels = np.asarray(ch.get("labels", np.zeros(384, dtype=np.int8)), dtype=np.int8)
            atlas_id = np.asarray(ch.get("atlas_id", np.zeros(384, dtype=np.int32)), dtype=np.int32)
            sat_frac = float(sr.saturation_summary.get("saturated_fraction", 0.0))

        # Top brain regions (excluding root/void)
        acronyms = br.id2acronym(atlas_id)
        valid_acr = [a for a in acronyms if a not in ("void", "root")]
        top_reg = ", ".join(pd.Series(valid_acr).value_counts().head(4).index.tolist()) if valid_acr else ""

        u_med = np.median(u_ap, axis=1)
        ptp_depths = np.ptp(u_ap, axis=0)
        iqr_med = float(np.percentile(u_med, 95) - np.percentile(u_med, 5))

        arrays[f"{short}_t_ap"] = t_ap
        arrays[f"{short}_u_ap"] = u_ap
        arrays[f"{short}_depths_ap"] = depths
        arrays[f"{short}_x"] = x_full
        arrays[f"{short}_y"] = y_full
        arrays[f"{short}_labels"] = labels
        arrays[f"{short}_atlas_id"] = atlas_id
        arrays[f"{short}_meta"] = np.array([fs, ns, t0, t1, sat_frac], dtype=np.float64)

        rows.append(
            dict(
                idx=idx,
                pid=pid,
                short=short,
                eid=eid,
                pname=pname,
                duration_s=t1 - t0,
                fs=fs,
                sat_pct=sat_frac * 100.0,
                n_bad_ch=int(np.sum(labels != 0)),
                n_out_ch=int(np.sum(labels == 3)),
                ap_med_ptp_um=float(np.ptp(u_med)),
                ap_med_p95_p05_um=iqr_med,
                ap_med_std_um=float(np.std(u_med)),
                ap_max_depth_ptp_um=float(ptp_depths.max()),
                ap_min_depth_ptp_um=float(ptp_depths.min()),
                top_regions=top_reg,
            )
        )
        print(
            f"[{idx:02d}] {short} ({pname}): dur={t1-t0:6.1f}s | "
            f"med_ptp={np.ptp(u_med):5.1f}um (p95-p05={iqr_med:4.1f}um, std={np.std(u_med):4.1f}um) | "
            f"depth_ptp=[{ptp_depths.min():4.1f}, {ptp_depths.max():5.1f}]um | {top_reg}",
            flush=True,
        )

    np.savez_compressed(OUT_DIR / "benchmark_drift_cache.npz", **arrays)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "benchmark_summary.csv", index=False)
    print(f"\nSaved cache to {OUT_DIR / 'benchmark_drift_cache.npz'} and benchmark_summary.csv")


if __name__ == "__main__":
    main()
