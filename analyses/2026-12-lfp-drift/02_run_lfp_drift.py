"""Run LFP drift estimation and AP-drift interpolation validation across all 11 IBL benchmark PIDs.

Methods compared against ONE precomputed AP drift (pykilosort/#2024-05-06#/drift.um):
  1. Direct DREDGE-LFP (`dredge.register_online_lfp`) on decompressed LFP waveform:
     - `dredge_raw`:    10 Hz anti-alias decimated voltage (192 rows, mincorr=0.8, default DREDGE-LFP)
     - `dredge_bp40`:   10 Hz anti-alias decimated 40 um same-column bipolar voltage (mincorr=0.6)
  2. `lfpack` spatial-codec ONLY (zero wavelet-packet decompression, reading only `basis`,
     `u_values`, `u_norms`, `chunk_table` -> same-column 40 um bipolar log-RMS + DoG 20-200 um):
     - `codec_rigid`:   global DREDGE xcorr + thomas_solve (rigid, 4 um spline grid)
     - `codec_nonrigid`: global DREDGE xcorr + thomas_solve (non-rigid, 400 um step / 800 um Gaussian windows)

Also validates the collaborator's proposed correction:
  - Warping LFP spatial profiles (both `log_bp40` and `DoG(log_bp40)`) by `-drift.um` via cubic
    interpolation along depth, measuring temporal variance reduction and extreme-epoch dB error.

Saves:
  - data/lfp_drift_results.npz
  - data/drift_metrics.csv
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from dredge import dredgelib, motion_util
from dredge.dredge_lfp import register_online_lfp
from lfpack import LFPackReader
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.signal import decimate

sys.path.insert(0, "/Users/olivier/Documents/ibldevtools/olivier")
from BENCHMARKS import pids as BENCHMARK_PIDS

H5_PATH = Path("/Users/olivier/Documents/datadisk/lfp-processing/lfpack/v05_bwm/lf_compressed_v05_a2p5_fine_all_bwm.h5")
DATA_DIR = Path(__file__).resolve().parent / "data"


class SimpleRecording:
    """Minimal SpikeInterface-compatible wrapper for dredge.register_online_lfp."""

    def __init__(self, traces: np.ndarray, fs: float, geom: np.ndarray, t0: float = 0.0):
        self.traces = traces
        self.fs = float(fs)
        self.geom = np.asarray(geom, dtype=np.float32)
        self.t0 = float(t0)

    def get_channel_locations(self):
        return self.geom

    def get_sampling_frequency(self):
        return self.fs

    def get_num_samples(self):
        return self.traces.shape[0]

    def get_traces(self, start_frame=0, end_frame=None):
        return self.traces[start_frame:end_frame]

    def get_times(self, segment_index=0):
        return self.t0 + np.arange(self.traces.shape[0], dtype=np.float64) / self.fs


def extract_codec_profiles(h5_path: Path, pid: str):
    """Extract chunk-level LFP RMS and same-column 40 um bipolar RMS directly from lfpack spatial codec.

    Touches ONLY `/00/codec/{basis, u_values, u_norms, chunk_table}` — zero inverse wavelet packets.
    """
    t0_wall = time.perf_counter()
    with h5py.File(h5_path, "r") as f:
        sg = f[f"{pid}/00"]
        cg = sg["codec"]
        meta = sg["meta"].attrs
        table = cg["chunk_table"][()]
        basis = cg["basis"][()].astype(np.float32)  # (384, m)
        u_values = cg["u_values"][()]
        u_norms = cg["u_norms"][()]
        ranks = table["rank"].astype(np.int64)
        ns_orig = table["ns_original"].astype(np.int64)
        u_off = np.concatenate([[0], np.cumsum(ranks * basis.shape[1])])
        n_off = np.concatenate([[0], np.cumsum(ranks)])
        n_chunks = len(table)

        fs_raw = float(meta["fs"])
        fs_sync = meta.get("fs_sync", np.nan)
        t0_sync = meta.get("t0_sync", np.nan)
        fs = float(fs_sync) if not np.isnan(fs_sync) else fs_raw
        t_start = float(t0_sync) if not np.isnan(t0_sync) else 0.0

        y_full = meta["geometry_y"][:].astype(np.float32)
        y_row = y_full.reshape(192, 2).mean(axis=1)  # 20..3840 um (20 um pitch)

        rms = np.zeros((192, n_chunks), dtype=np.float32)
        bp40_col = np.zeros((190, n_chunks), dtype=np.float32)
        t_chunks = np.zeros(n_chunks, dtype=np.float64)

        pos = 0
        for ci in range(n_chunks):
            r = int(ranks[ci])
            c = u_values[u_off[ci] : u_off[ci + 1]].reshape(-1, r).astype(np.float32)
            norms = u_norms[n_off[ci] : n_off[ci + 1]].astype(np.float32)
            U_sc = (basis @ c) * norms  # (384, r)
            ns_c = max(int(ns_orig[ci]), 1)
            U_r = U_sc.reshape(192, 2, r).mean(axis=1)  # (192, r)
            rms[:, ci] = np.sqrt(np.sum(U_r**2, axis=1) / ns_c)
            # Same-column 40 um vertical difference: +4 channels = +2 rows = exact same x coordinate on NP1
            d_col = U_sc[4:] - U_sc[:-4]  # (380, r)
            bp40_col[:, ci] = np.sqrt((np.sum(d_col**2, axis=1) / ns_c).reshape(190, 2).mean(axis=1))
            t_chunks[ci] = t_start + (pos + 0.5 * ns_c) / fs
            pos += ns_c

    y_bp40 = 0.5 * (y_row[:-2] + y_row[2:])  # 40..3820 um (190,)
    dt_read = time.perf_counter() - t0_wall
    return dict(
        t_chunks=t_chunks,
        y_row=y_row,
        y_bp40=y_bp40,
        rms=rms,
        bp40_col=bp40_col,
        dt_read=dt_read,
    )


def estimate_codec_drift(
    bp40_col: np.ndarray,
    rms: np.ndarray,
    y_bp40: np.ndarray,
    t_chunks: np.ndarray,
    bin_um: float = 4.0,
    max_disp_um: float = 160.0,
):
    """Estimate rigid and non-rigid drift from lfpack spatial-codec `bp40_col` profiles."""
    t0 = time.perf_counter()
    # Mask saturated / muted chunks
    ch_med = np.median(rms, axis=0)
    valid = ch_med > 0.1 * np.median(ch_med)

    # Spatial band-pass (DoG 20 - 200 um) on log bipolar RMS: removes slow brain-state tilts,
    # suppresses 1-row noise, and isolates sharp anatomical boundaries.
    log_bp = np.log(bp40_col[:, valid] + 1e-9)
    dog = gaussian_filter1d(log_bp, sigma=1.0, axis=0) - gaussian_filter1d(log_bp, sigma=10.0, axis=0)

    y_hi = np.arange(y_bp40[0], y_bp40[-1] + 1e-6, bin_um, dtype=np.float32)
    f_up = interp1d(y_bp40, dog, axis=0, kind="cubic")(y_hi).astype(np.float32)

    # 1) Rigid global DREDGE
    win_rigid = np.ones((1, len(y_hi)), dtype=np.float32)
    Ds_r, Cs_r, _ = dredgelib.xcorr_windows(
        f_up,
        win_rigid,
        y_hi,
        win_scale_um=float(y_hi[-1] - y_hi[0]),
        rigid=True,
        bin_um=bin_um,
        max_disp_um=max_disp_um,
        pbar=False,
        device="cpu",
    )
    Us_r = dredgelib.threshold_correlation_matrix(Cs_r, mincorr=0.7, soft=True)
    P_r, _ = dredgelib.thomas_solve(Ds_r, Us_r, lambda_t=10.0)
    p_rigid_valid = -P_r[0]  # match pykilosort drift.um sign
    # Interpolate back over any muted chunks
    p_rigid = np.interp(t_chunks, t_chunks[valid], p_rigid_valid).astype(np.float32)
    dt_rigid = time.perf_counter() - t0

    # 2) Non-rigid global DREDGE
    t1 = time.perf_counter()
    geom_hi = np.c_[np.zeros_like(y_hi), y_hi]
    windows_nr, win_centers_nr = motion_util.get_windows(
        geom_hi,
        400,
        800,
        spatial_bin_centers=y_hi,
        margin_um=-400,
        win_shape="gaussian",
        zero_threshold=1e-5,
        rigid=False,
    )
    Ds_nr, Cs_nr, _ = dredgelib.xcorr_windows(
        f_up,
        windows_nr,
        y_hi,
        win_scale_um=800.0,
        rigid=False,
        bin_um=bin_um,
        max_disp_um=max_disp_um,
        pbar=False,
        device="cpu",
    )
    Us_nr = dredgelib.threshold_correlation_matrix(Cs_nr, mincorr=0.7, soft=True)
    P_nr, _ = dredgelib.thomas_solve(Ds_nr, Us_nr, lambda_t=15.0, lambda_s=15.0)
    P_nr = -P_nr  # (n_win, n_valid)
    P_nr_full = np.vstack([np.interp(t_chunks, t_chunks[valid], P_nr[k]) for k in range(P_nr.shape[0])]).astype(
        np.float32
    )
    dt_nr = time.perf_counter() - t1

    return dict(
        valid=valid,
        p_rigid=p_rigid,
        med_corr_rigid=float(np.median(Cs_r)),
        P_nonrigid=P_nr_full,
        win_centers_nr=win_centers_nr.astype(np.float32),
        med_corr_nr=float(np.median(Cs_nr)),
        dt_rigid=dt_rigid,
        dt_nonrigid=dt_nr,
    )


def estimate_direct_dredge_lfp(h5_path: Path, pid: str):
    """Run direct dredge.register_online_lfp on decompressed LFP (10 Hz raw voltage and 40 um bipolar)."""
    t0 = time.perf_counter()
    with LFPackReader(h5_path, recording=pid, bin_channels=2) as sr:
        lfp = sr[:, :]  # (ns, 192) float32
        fs = float(sr.fs)
        t_start = float(sr._sample_to_time(0))
        x = sr.geometry["x"].copy()
        y = sr.geometry["y"].copy()
    dt_decomp = time.perf_counter() - t0

    # Anti-alias decimate 250 Hz -> 10 Hz so full 1.5-h recording runs in ~6 s per variant
    lfp_10 = decimate(lfp, 25, axis=0, ftype="fir").astype(np.float32)
    fs_10 = fs / 25.0
    bp40_10 = (lfp_10[:, 2:] - lfp_10[:, :-2]).astype(np.float32)

    geom192 = np.c_[x, y]
    geom190 = np.c_[0.5 * (x[:-2] + x[2:]), 0.5 * (y[:-2] + y[2:])]

    # Raw voltage (default DREDGE-LFP mincorr=0.8)
    t1 = time.perf_counter()
    rec_raw = SimpleRecording(lfp_10, fs_10, geom192, t0=t_start)
    me_raw, _ = register_online_lfp(
        rec_raw, rigid=True, chunk_len_s=50.0, max_disp_um=160, mincorr=0.8, device="cpu", pbar=False
    )
    dt_raw = time.perf_counter() - t1

    # 40 um bipolar voltage (mincorr=0.6)
    t2 = time.perf_counter()
    rec_bp = SimpleRecording(bp40_10, fs_10, geom190, t0=t_start)
    me_bp, _ = register_online_lfp(
        rec_bp, rigid=True, chunk_len_s=50.0, max_disp_um=160, mincorr=0.6, device="cpu", pbar=False
    )
    dt_bp = time.perf_counter() - t2

    # Subsample output trace to 2 Hz for compact storage (plenty for 1.5-h drift)
    step = 5
    return dict(
        t_dredge=me_raw.time_bin_centers_s[::step].astype(np.float64),
        p_raw=(-me_raw.displacement.ravel()[::step]).astype(np.float32),
        p_bp40=(-me_bp.displacement.ravel()[::step]).astype(np.float32),
        dt_decomp=dt_decomp,
        dt_raw=dt_raw,
        dt_bp=dt_bp,
    )


def evaluate_ap_warp_correction(bp40_col, rms, y_bp40, t_chunks, valid, t_ap, u_ap, d_ap):
    """Test the collaborator's proposed fix: warp LFP depth profiles by `-drift.um` via cubic interpolation."""
    F_raw = np.log(bp40_col[:, valid] + 1e-9)
    F_raw = F_raw - F_raw.mean(axis=0, keepdims=True)
    F_dog = gaussian_filter1d(F_raw, sigma=1.0, axis=0) - gaussian_filter1d(F_raw, sigma=10.0, axis=0)

    mask_y = (y_bp40 >= y_bp40[0] + 160) & (y_bp40 <= y_bp40[-1] - 160)
    me_ap = motion_util.get_motion_estimate(u_ap.T, time_bin_centers_s=t_ap, spatial_bin_centers_um=d_ap)
    D_ap = me_ap.disp_at_s(t_chunks[valid], y_bp40, grid=True)
    D_ap = D_ap - D_ap.mean(axis=1, keepdims=True)

    u_med = np.median(D_ap, axis=0)
    lo = u_med <= np.percentile(u_med, 10)
    hi = u_med >= np.percentile(u_med, 90)

    out = {}
    for key, M in [("bp40", F_raw), ("dog", F_dog)]:
        M_corr = np.empty_like(M)
        M_wrong = np.empty_like(M)
        for j in range(M.shape[1]):
            itp = interp1d(y_bp40, M[:, j], kind="cubic", bounds_error=False, fill_value="extrapolate")
            M_corr[:, j] = itp(y_bp40 - D_ap[:, j])
            M_wrong[:, j] = itp(y_bp40 + D_ap[:, j])
        v0 = float(np.mean(np.var(M[mask_y], axis=1)))
        vc = float(np.mean(np.var(M_corr[mask_y], axis=1)))
        vw = float(np.mean(np.var(M_wrong[mask_y], axis=1)))
        d0 = float(8.68589 * np.sqrt(np.mean((M[mask_y][:, hi].mean(axis=1) - M[mask_y][:, lo].mean(axis=1)) ** 2)))
        dc = float(
            8.68589 * np.sqrt(np.mean((M_corr[mask_y][:, hi].mean(axis=1) - M_corr[mask_y][:, lo].mean(axis=1)) ** 2))
        )
        dw = float(
            8.68589 * np.sqrt(np.mean((M_wrong[mask_y][:, hi].mean(axis=1) - M_wrong[mask_y][:, lo].mean(axis=1)) ** 2))
        )
        out[f"var_red_{key}_pct"] = (1.0 - vc / v0) * 100.0
        out[f"var_red_{key}_wrong_pct"] = (1.0 - vw / v0) * 100.0
        out[f"epoch_db_{key}_raw"] = d0
        out[f"epoch_db_{key}_corr"] = dc
        out[f"epoch_db_{key}_wrong"] = dw
    return out


def corr_rmse(est: np.ndarray, ref: np.ndarray):
    e = est - np.mean(est)
    r_arr = ref - np.mean(ref)
    r = float(np.corrcoef(e, r_arr)[0, 1]) if (np.std(e) > 0 and np.std(r_arr) > 0) else np.nan
    rmse = float(np.sqrt(np.mean((e - r_arr) ** 2)))
    return r, rmse


def main():
    cache = np.load(DATA_DIR / "benchmark_drift_cache.npz")
    summary_df = pd.read_csv(DATA_DIR / "benchmark_summary.csv")

    results = {}
    rows = []

    for idx, pid in enumerate(BENCHMARK_PIDS):
        short = pid[:8]
        t_ap = cache[f"{short}_t_ap"]
        u_ap = cache[f"{short}_u_ap"]  # (n_t, 9)
        d_ap = cache[f"{short}_depths_ap"]
        u_ap_med = np.median(u_ap, axis=1)

        print(f"[{idx:02d}/11] {short} ...", flush=True)

        # 1) lfpack spatial codec
        sp = extract_codec_profiles(H5_PATH, pid)
        ce = estimate_codec_drift(sp["bp40_col"], sp["rms"], sp["y_bp40"], sp["t_chunks"])

        # 2) Direct DREDGE-LFP on decompressed LFP
        dl = estimate_direct_dredge_lfp(H5_PATH, pid)

        # 3) Validate AP drift interpolation on LFP profiles
        warp = evaluate_ap_warp_correction(
            sp["bp40_col"], sp["rms"], sp["y_bp40"], sp["t_chunks"], ce["valid"], t_ap, u_ap, d_ap
        )

        # Metrics on valid chunk times
        t_c = sp["t_chunks"]
        v = ce["valid"]
        ap_med_c = np.interp(t_c[v], t_ap, u_ap_med)
        ap_2d_c = np.column_stack([np.interp(t_c[v], t_ap, u_ap[:, k]) for k in range(u_ap.shape[1])])

        r_rig, rmse_rig = corr_rmse(ce["p_rigid"][v], ap_med_c)

        # Non-rigid interpolated to AP depths
        me_nr = motion_util.get_motion_estimate(
            ce["P_nonrigid"], time_bin_centers_s=t_c, spatial_bin_centers_um=ce["win_centers_nr"]
        )
        nr_at_ap = me_nr.disp_at_s(t_c[v], d_ap, grid=True).T  # (n_valid, 9)
        r_nr_med, rmse_nr_med = corr_rmse(np.median(nr_at_ap, axis=1), ap_med_c)
        a0 = ap_2d_c - ap_2d_c.mean(axis=0, keepdims=True)
        b0 = nr_at_ap - nr_at_ap.mean(axis=0, keepdims=True)
        r_nr_2d = float(np.corrcoef(a0.ravel(), b0.ravel())[0, 1])
        rmse_nr_2d = float(np.sqrt(np.mean((a0 - b0) ** 2)))

        # Direct DREDGE-LFP evaluated at chunk times (or AP times)
        p_raw_c = np.interp(t_c[v], dl["t_dredge"], dl["p_raw"])
        p_bp_c = np.interp(t_c[v], dl["t_dredge"], dl["p_bp40"])
        r_raw, rmse_raw = corr_rmse(p_raw_c, ap_med_c)
        r_bp, rmse_bp = corr_rmse(p_bp_c, ap_med_c)

        # Store arrays for plotting
        results[f"{short}_t_c"] = t_c
        results[f"{short}_valid"] = v
        results[f"{short}_y_bp40"] = sp["y_bp40"]
        results[f"{short}_bp40_col"] = sp["bp40_col"]
        results[f"{short}_rms"] = sp["rms"]
        results[f"{short}_codec_rigid"] = ce["p_rigid"]
        results[f"{short}_codec_nonrigid"] = ce["P_nonrigid"]
        results[f"{short}_win_centers_nr"] = ce["win_centers_nr"]
        results[f"{short}_t_dredge"] = dl["t_dredge"]
        results[f"{short}_dredge_raw"] = dl["p_raw"]
        results[f"{short}_dredge_bp40"] = dl["p_bp40"]

        meta_row = summary_df.iloc[idx]
        rows.append(
            dict(
                idx=idx,
                pid=pid,
                short=short,
                top_regions=meta_row["top_regions"],
                duration_s=float(meta_row["duration_s"]),
                ap_med_ptp_um=float(np.ptp(ap_med_c)),
                ap_med_std_um=float(np.std(ap_med_c)),
                ap_max_depth_ptp_um=float(meta_row["ap_max_depth_ptp_um"]),
                # Direct DREDGE-LFP
                dredge_raw_r=r_raw,
                dredge_raw_rmse_um=rmse_raw,
                dredge_raw_ptp_um=float(np.ptp(p_raw_c)),
                dredge_bp40_r=r_bp,
                dredge_bp40_rmse_um=rmse_bp,
                dredge_bp40_ptp_um=float(np.ptp(p_bp_c)),
                # lfpack spatial codec (rigid)
                codec_rigid_r=r_rig,
                codec_rigid_rmse_um=rmse_rig,
                codec_rigid_ptp_um=float(np.ptp(ce["p_rigid"][v])),
                codec_rigid_med_corr=ce["med_corr_rigid"],
                # lfpack spatial codec (non-rigid)
                codec_nr_med_r=r_nr_med,
                codec_nr_med_rmse_um=rmse_nr_med,
                codec_nr_2d_r=r_nr_2d,
                codec_nr_2d_rmse_um=rmse_nr_2d,
                # Runtimes
                time_codec_read_s=sp["dt_read"],
                time_codec_rigid_s=ce["dt_rigid"],
                time_codec_nr_s=ce["dt_nonrigid"],
                time_decomp_s=dl["dt_decomp"],
                time_dredge_raw_s=dl["dt_raw"],
                time_dredge_bp40_s=dl["dt_bp"],
                # AP-drift warp validation on LFP
                **warp,
            )
        )
        print(
            f"  AP ptp={np.ptp(ap_med_c):4.1f}um | "
            f"DREDGE-raw: r={r_raw:+.2f} e={rmse_raw:5.1f}um | "
            f"DREDGE-bp40: r={r_bp:+.2f} e={rmse_bp:5.1f}um | "
            f"Codec-rig: r={r_rig:+.2f} e={rmse_rig:4.1f}um ({sp['dt_read']+ce['dt_rigid']:.2f}s) | "
            f"Codec-NR: med_r={r_nr_med:+.2f} 2D_r={r_nr_2d:+.2f} | "
            f"Warp(DoG) var_red={warp['var_red_dog_pct']:+5.1f}% (dB {warp['epoch_db_dog_raw']:.2f}->{warp['epoch_db_dog_corr']:.2f})",
            flush=True,
        )

    np.savez_compressed(DATA_DIR / "lfp_drift_results.npz", **results)
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "drift_metrics.csv", index=False)
    print(f"\nSaved {DATA_DIR / 'lfp_drift_results.npz'} and {DATA_DIR / 'drift_metrics.csv'}")


if __name__ == "__main__":
    main()
