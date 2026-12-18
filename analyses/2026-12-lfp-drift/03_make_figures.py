"""Generate publication-quality figures for the LFP drift benchmark across all 11 IBL benchmark PIDs.

Figures written to `figures/`:
  1. fig1_summary_comparison.png  — Correlation, RMSE, AP-warp variance reduction, and runtime across all 11 PIDs
  2. fig2_all11_traces.png        — All 11 benchmark PIDs side-by-side: AP drift vs lfpack codec & direct DREDGE-LFP
  3. fig3_nonrigid_and_warp.png   — Non-rigid depth×time comparison & before/after AP-drift warping on top 3 drift PIDs
  4. gallery_<short>.png (×11)    — Full 4-panel per-PID diagnostic (LFP heatmap + regions, rigid traces,
                                    direct DREDGE-LFP, and non-rigid depth×time heatmaps)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from brainbox.ephys_plots import plot_brain_regions
from dredge import motion_util
from iblatlas.regions import BrainRegions
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"

# Consistent colorblind-friendly palette
COL_AP = "#111111"
COL_CODEC_RIG = "#d95f02"   # strong orange
COL_CODEC_NR = "#1b9e77"    # teal
COL_DREDGE_RAW = "#7570b3"  # purple
COL_DREDGE_BP = "#386cb0"   # blue
COL_WRONG = "#e41a1c"       # red

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 180,
    }
)


def zero_center(x: np.ndarray) -> np.ndarray:
    return x - np.nanmean(x)


def make_fig1_summary(df: pd.DataFrame, cache):
    """4-panel (2×2) summary across all 11 benchmark PIDs (ordered clockwise by AP median drift ptp):
      A. Star plot — ONE AP Median Absolute Drift (µm: probe-median & 2D all-depths)
      B. Star plot — Pearson r vs. ONE AP drift (each branch = 1 recording)
      C. Star plot — Tracking RMSE (µm, log10 radial scale, each branch = 1 recording)
      D. Bar chart — Temporal LFP variance reduction (%) after −drift.um interpolation (no sign control)
    """
    d = df.sort_values("ap_med_ptp_um", ascending=False).reset_index(drop=True)
    n_vars = len(d)
    angles = np.linspace(0, 2 * np.pi, n_vars, endpoint=False).tolist()
    angles_closed = angles + angles[:1]
    branch_labels = [f"{r.short}\n({r.ap_med_ptp_um:.0f} µm)" for r in d.itertuples()]

    # Compute median absolute drift (median |u - median(u)|) for probe-median and 2D all-depths
    mad_med = []
    mad_2d = []
    for r in d.itertuples():
        u_ap = cache[f"{r.short}_u_ap"]
        u_m = np.median(u_ap, axis=1)
        mad_med.append(float(np.median(np.abs(u_m - np.median(u_m)))))
        u_c = u_ap - np.median(u_ap, axis=0, keepdims=True)
        mad_2d.append(float(np.median(np.abs(u_c))))
    mad_med = np.asarray(mad_med, dtype=float)
    mad_2d = np.asarray(mad_2d, dtype=float)

    fig = plt.figure(figsize=(13.8, 12.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.32, hspace=0.36)
    fig.subplots_adjust(left=0.06, right=0.96, top=0.80, bottom=0.06)

    methods_r = [
        ("dredge_raw_r", "Direct DREDGE raw (10 Hz)", COL_DREDGE_RAW, ":", 1.5, "o"),
        ("dredge_bp40_r", "Direct DREDGE bp40 (10 Hz)", COL_DREDGE_BP, "--", 1.5, "s"),
        ("codec_rigid_r", "lfpack spatial codec (rigid)", COL_CODEC_RIG, "-", 2.2, "D"),
        ("codec_nr_2d_r", "lfpack spatial codec (non-rigid 2D / med)", COL_CODEC_NR, "-", 1.7, "^"),
    ]
    methods_rmse = [
        ("dredge_raw_rmse_um", "Direct DREDGE raw (10 Hz)", COL_DREDGE_RAW, ":", 1.5, "o"),
        ("dredge_bp40_rmse_um", "Direct DREDGE bp40 (10 Hz)", COL_DREDGE_BP, "--", 1.5, "s"),
        ("codec_rigid_rmse_um", "lfpack spatial codec (rigid)", COL_CODEC_RIG, "-", 2.2, "D"),
        ("codec_nr_med_rmse_um", "lfpack spatial codec (non-rigid 2D / med)", COL_CODEC_NR, "-", 1.7, "^"),
    ]
    th = np.linspace(0, 2 * np.pi, 200)

    # --- Panel A: Star plot of ONE AP Median Absolute Drift (µm) ---
    ax_a = fig.add_subplot(gs[0, 0], polar=True)
    ax_a.set_theta_offset(np.pi / 2)
    ax_a.set_theta_direction(-1)
    ax_a.set_xticks(angles)
    ax_a.set_xticklabels(branch_labels, fontsize=7.8)
    ax_a.tick_params(axis="x", pad=9)

    codec_floor = float(d["codec_rigid_rmse_um"].median())
    ax_a.plot(th, np.full_like(th, codec_floor), color=COL_CODEC_RIG, ls=":", lw=1.3, alpha=0.85, zorder=1,
              label=f"Codec median RMSE ({codec_floor:.1f} µm)")
    v_med_c = np.concatenate([mad_med, mad_med[:1]])
    v_2d_c = np.concatenate([mad_2d, mad_2d[:1]])
    ax_a.plot(angles_closed, v_2d_c, color="0.45", ls="--", lw=1.6, marker="s", ms=3.8,
              label="All-depth 2D median |drift|", zorder=2)
    ax_a.fill(angles_closed, v_2d_c, color="0.5", alpha=0.08)
    ax_a.plot(angles_closed, v_med_c, color=COL_AP, ls="-", lw=2.2, marker="o", ms=4.3,
              label="Probe-median |drift|", zorder=3)
    ax_a.fill(angles_closed, v_med_c, color=COL_AP, alpha=0.10)

    ax_a.set_ylim(0, 11.2)
    ax_a.set_yticks([2, 4, 6, 8, 10])
    ax_a.set_yticklabels(["2", "4", "6", "8", "10 µm"], fontsize=7.5, color="#4B5563")
    ax_a.set_rlabel_position(16)
    ax_a.grid(color="#D1D5DB", lw=0.7)
    ax_a.spines["polar"].set_color("#9CA3AF")
    ax_a.set_title("A. ONE AP Median Absolute Drift (µm)\n[signal size vs. 4.2 µm LFP noise floor]", pad=20, fontsize=10, fontweight="bold")
    ha, la = ax_a.get_legend_handles_labels()
    fig.legend(
        ha,
        la,
        loc="upper center",
        bbox_to_anchor=(0.27, 0.99),
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="#E5E7EB",
        fontsize=8.0,
    )

    # --- Panel B: Star plot of Pearson r ---
    ax_b = fig.add_subplot(gs[0, 1], polar=True)
    ax_b.set_theta_offset(np.pi / 2)
    ax_b.set_theta_direction(-1)
    ax_b.set_xticks(angles)
    ax_b.set_xticklabels(branch_labels, fontsize=7.8)
    ax_b.tick_params(axis="x", pad=9)

    ax_b.plot(th, np.zeros_like(th), color="#111827", ls=":", lw=1.2, alpha=0.7, zorder=1)
    for col, label, color, ls, lw, mk in methods_r:
        vals = d[col].to_numpy(dtype=float)
        vc = np.concatenate([vals, vals[:1]])
        ax_b.plot(angles_closed, vc, color=color, ls=ls, lw=lw, marker=mk, ms=4.2, label=label, zorder=3 if "codec" in col else 2)
        ax_b.fill(angles_closed, vc, color=color, alpha=0.07)

    ax_b.set_ylim(-0.45, 1.05)
    ax_b.set_yticks([0.0, 0.5, 1.0])
    ax_b.set_yticklabels(["0.0", "0.5", "1.0"], fontsize=7.5, color="#4B5563")
    ax_b.set_rlabel_position(16)
    ax_b.grid(color="#D1D5DB", lw=0.7)
    ax_b.spines["polar"].set_color("#9CA3AF")
    ax_b.set_title("B. Pearson r vs. ONE AP Drift\n[higher = closer tracking; dotted = 0]", pad=20, fontsize=10, fontweight="bold")

    # Shared legend for estimators (Panels B & C) placed cleanly at top-right of figure
    handles, labels = ax_b.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.74, 0.985),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#E5E7EB",
        fontsize=8.0,
    )

    # --- Panel C: Star plot of RMSE (µm, log10 radial scale) ---
    ax_c = fig.add_subplot(gs[1, 0], polar=True)
    ax_c.set_theta_offset(np.pi / 2)
    ax_c.set_theta_direction(-1)
    ax_c.set_xticks(angles)
    ax_c.set_xticklabels(branch_labels, fontsize=7.8)
    ax_c.tick_params(axis="x", pad=9)

    # Reference circle at 20 µm (1 NP1 row pitch)
    ax_c.plot(th, np.full_like(th, np.log10(20.0)), color="#111827", ls="--", lw=1.2, alpha=0.75, zorder=1)
    for col, label, color, ls, lw, mk in methods_rmse:
        vals = np.log10(np.clip(d[col].to_numpy(dtype=float), 0.8, None))
        vc = np.concatenate([vals, vals[:1]])
        ax_c.plot(angles_closed, vc, color=color, ls=ls, lw=lw, marker=mk, ms=4.2, label=label, zorder=3 if "codec" in col else 2)
        ax_c.fill(angles_closed, vc, color=color, alpha=0.07)

    rticks_um = [1, 2, 5, 10, 20, 50, 100]
    ax_c.set_ylim(np.log10(0.8), np.log10(135.0))
    ax_c.set_yticks([np.log10(v) for v in rticks_um])
    ax_c.set_yticklabels(["1", "2", "5", "10", "20 µm", "50", "100"], fontsize=7.4, color="#4B5563")
    ax_c.set_rlabel_position(16)
    ax_c.grid(color="#D1D5DB", lw=0.7)
    ax_c.spines["polar"].set_color("#9CA3AF")
    ax_c.set_title("C. Tracking RMSE vs. ONE AP Drift (log µm)\n[lower = tighter; dashed = 20 µm NP1 row]", pad=20, fontsize=10, fontweight="bold")

    # --- Panel D: Temporal LFP variance reduction (%) after −drift.um interpolation (no sign control) ---
    ax_d = fig.add_subplot(gs[1, 1])
    y_pos = np.arange(n_vars)
    vals_vr = d["var_red_dog_pct"].to_numpy(dtype=float)
    bar_cols = [COL_CODEC_NR if v >= 0 else "#9CA3AF" for v in vals_vr]
    ax_d.axvline(0, color="0.3", lw=0.9)
    ax_d.barh(y_pos, vals_vr, color=bar_cols, alpha=0.9, height=0.62)
    for yp, val in zip(y_pos, vals_vr):
        if val >= 0:
            ax_d.text(val + 0.8, yp, f"+{val:.1f}%", va="center", ha="left", fontsize=8.0,
                      fontweight="bold" if val >= 4.0 else "normal", color="#0f766e" if val >= 4.0 else "0.35")
        else:
            ax_d.text(val - 0.8, yp, f"{val:.1f}%", va="center", ha="right", fontsize=8.0, color="0.45")
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([f"{r.short} ({r.ap_med_ptp_um:.0f} µm)" for r in d.itertuples()], fontsize=8.2)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-10.0, 44.0)
    ax_d.set_xlabel("Temporal LFP variance reduction (%)")
    ax_d.set_title("D. LFP Variance Reduction\nAfter −drift.um Spatial Interpolation", pad=14, fontsize=10, fontweight="bold")
    ax_d.grid(axis="x", alpha=0.25)

    fig.savefig(FIG_DIR / "fig1_summary_comparison.png", dpi=180)
    plt.close(fig)


def make_fig2_all11_traces(df: pd.DataFrame, cache, res):
    """4×3 grid comparing ONE AP drift, lfpack spatial-codec (rigid), and direct DREDGE-LFP for all 11 PIDs."""
    d = df.sort_values("ap_med_ptp_um", ascending=False).reset_index(drop=True)
    fig, axes = plt.subplots(4, 3, figsize=(15.5, 11.5), constrained_layout=True)
    axes_flat = axes.ravel()

    for plot_i, row in d.iterrows():
        ax = axes_flat[plot_i]
        short = row["short"]
        t_ap = cache[f"{short}_t_ap"] / 60.0
        u_ap = cache[f"{short}_u_ap"]
        u_med = zero_center(np.median(u_ap, axis=1))
        u_q10 = np.percentile(u_ap - np.median(u_ap, axis=0, keepdims=True), 10, axis=1)
        u_q90 = np.percentile(u_ap - np.median(u_ap, axis=0, keepdims=True), 90, axis=1)

        t_c = res[f"{short}_t_c"] / 60.0
        p_rig = zero_center(res[f"{short}_codec_rigid"])
        t_dr = res[f"{short}_t_dredge"] / 60.0
        # 30 s moving average of direct DREDGE-LFP so the slow trajectory is readable (raw 2 Hz oscillates ±250 um)
        win_30s = max(1, int(round(30.0 / float(np.median(np.diff(res[f"{short}_t_dredge"]))))))
        kernel = np.ones(win_30s) / win_30s
        p_dr_raw = zero_center(np.convolve(res[f"{short}_dredge_raw"], kernel, mode="same"))
        p_dr_bp = zero_center(np.convolve(res[f"{short}_dredge_bp40"], kernel, mode="same"))

        # Tight y-axis focused on AP + codec
        span = max(float(np.ptp(u_med)), float(np.ptp(p_rig)), 18.0)
        ylim = max(0.75 * span, 14.0)
        ylim = min(ylim, 65.0)

        ax.axhline(0, color="0.8", lw=0.7)
        ax.fill_between(t_ap, u_q10, u_q90, color="0.75", alpha=0.45, label="ONE AP drift (10–90% depths)")
        ax.plot(t_dr, p_dr_raw, color=COL_DREDGE_RAW, lw=1.0, alpha=0.65, ls=":", label="Direct DREDGE raw (30 s avg)")
        ax.plot(t_dr, p_dr_bp, color=COL_DREDGE_BP, lw=1.1, alpha=0.75, ls="--", label="Direct DREDGE bp40 (30 s avg)")
        ax.plot(t_ap, u_med, color=COL_AP, lw=1.7, label="ONE AP drift (median)")
        ax.plot(t_c, p_rig, color=COL_CODEC_RIG, lw=1.5, alpha=0.95, label="lfpack spatial codec (rigid)")

        ax.set_ylim(-ylim, ylim)
        ax.set_xlim(0, t_ap[-1])
        ax.set_title(
            f"#{int(row['idx']):02d} {short} · AP ptp={row['ap_med_ptp_um']:.0f} µm\n"
            f"Codec r={row['codec_rigid_r']:+.2f} (RMSE {row['codec_rigid_rmse_um']:.1f} µm) | "
            f"DREDGE bp40 r={row['dredge_bp40_r']:+.2f} ({row['dredge_bp40_rmse_um']:.0f} µm)",
            fontsize=8.2,
            fontweight="bold",
        )
        if plot_i >= 8:
            ax.set_xlabel("Time (min)")
        if plot_i % 3 == 0:
            ax.set_ylabel("Drift (µm)")
        ax.grid(alpha=0.2)

    # 12th panel: shared legend & note
    ax_leg = axes_flat[11]
    ax_leg.axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    ax_leg.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        frameon=True,
        edgecolor="0.85",
        fontsize=9.0,
        title="All 11 Benchmark Insertions",
        title_fontsize=9.5,
    )
    ax_leg.text(
        0.5,
        0.04,
        "Note: y-axes zoom to the AP drift & lfpack codec range (±14 to ±65 µm).\n"
        "Direct DREDGE-LFP traces are shown as 30 s moving averages (raw 2 Hz\n"
        "outputs oscillate ±200 µm; unclipped traces are in each PID gallery tab).",
        ha="center",
        va="bottom",
        fontsize=7.8,
        color="0.35",
        transform=ax_leg.transAxes,
    )

    fig.suptitle(
        "LFP Drift Estimation Across All 11 IBL Benchmark Insertions (sorted by AP drift amplitude)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(FIG_DIR / "fig2_all11_traces.png", dpi=180)
    plt.close(fig)


def make_fig3_nonrigid_and_warp(df: pd.DataFrame, cache, res):
    """Spotlight on the top 3 high-drift insertions (1e104bf4, 6638cfb3, eebcaf65):
    Col 1: ONE AP non-rigid drift(y, t)
    Col 2: lfpack spatial-codec non-rigid drift(y, t)
    Col 3: LFP spatial profile (early/low-drift vs late/high-drift epoch) BEFORE vs AFTER -drift.um warp
    """
    top_shorts = ["1e104bf4", "6638cfb3", "eebcaf65"]
    br = BrainRegions()

    fig = plt.figure(figsize=(15.5, 10.2), constrained_layout=True)
    outer = gridspec.GridSpec(3, 4, figure=fig, width_ratios=[0.20, 1.0, 1.0, 1.15], wspace=0.18, hspace=0.30)

    for row_i, short in enumerate(top_shorts):
        row = df[df["short"] == short].iloc[0]
        t_ap = cache[f"{short}_t_ap"]
        u_ap = cache[f"{short}_u_ap"]  # (n_t, 9)
        d_ap = cache[f"{short}_depths_ap"]
        atlas_id = cache[f"{short}_atlas_id"]
        y_full = cache[f"{short}_y"]

        t_c = res[f"{short}_t_c"]
        v = res[f"{short}_valid"]
        y_bp = res[f"{short}_y_bp40"]
        bp40 = res[f"{short}_bp40_col"]
        P_nr = res[f"{short}_codec_nonrigid"]
        wc_nr = res[f"{short}_win_centers_nr"]

        # Center each depth around its session mean
        u_ap_c = u_ap - u_ap.mean(axis=0, keepdims=True)
        me_nr = motion_util.get_motion_estimate(P_nr, time_bin_centers_s=t_c, spatial_bin_centers_um=wc_nr)
        nr_grid = me_nr.disp_at_s(t_c, d_ap, grid=True).T  # (n_c, 9)
        nr_grid_c = nr_grid - nr_grid.mean(axis=0, keepdims=True)

        vmax = float(np.percentile(np.abs(u_ap_c), 99))
        vmax = max(vmax, 25.0)

        # Col 0: Brain regions
        ax_reg = fig.add_subplot(outer[row_i, 0])
        plot_brain_regions(atlas_id, channel_depths=y_full, brain_regions=br, ax=ax_reg, label="left")
        ax_reg.set_ylim(0, 3840)
        ax_reg.tick_params(axis="y", labelsize=7)
        if row_i == 0:
            ax_reg.set_title("Regions", fontsize=9, fontweight="bold")

        # Col 1: ONE AP non-rigid drift heatmap
        ax1 = fig.add_subplot(outer[row_i, 1])
        im = ax1.pcolormesh(t_ap / 60.0, d_ap, u_ap_c.T, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
        ax1.set_ylim(0, 3840)
        ax1.set_yticks([])
        ax1.set_title(
            f"{short} · ONE AP (max {row['ap_max_depth_ptp_um']:.0f} µm)",
            fontsize=9.2,
            fontweight="bold",
        )
        if row_i == 2:
            ax1.set_xlabel("Time (min)")

        # Col 2: lfpack codec non-rigid drift heatmap
        ax2 = fig.add_subplot(outer[row_i, 2])
        ax2.pcolormesh(t_c / 60.0, d_ap, nr_grid_c.T, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
        ax2.set_ylim(0, 3840)
        ax2.set_yticks([])
        ax2.set_title(
            f"Codec Non-Rigid (2D r={row['codec_nr_2d_r']:+.2f}, med {row['codec_nr_med_r']:+.2f})",
            fontsize=9.2,
            fontweight="bold",
        )
        if row_i == 2:
            ax2.set_xlabel("Time (min)")
        cbar = fig.colorbar(im, ax=[ax1, ax2], fraction=0.025, pad=0.02)
        cbar.set_label("Drift (µm)", fontsize=8)

        # Col 3: Before vs after AP-drift interpolation on LFP DoG(log_bp40) (extreme 10% drift epochs)
        ax3 = fig.add_subplot(outer[row_i, 3])
        F = np.log(bp40[:, v] + 1e-9)
        F = F - F.mean(axis=0, keepdims=True)
        F_dog = gaussian_filter1d(F, sigma=1.0, axis=0) - gaussian_filter1d(F, sigma=10.0, axis=0)
        me_ap = motion_util.get_motion_estimate(u_ap.T, time_bin_centers_s=t_ap, spatial_bin_centers_um=d_ap)
        D_ap = me_ap.disp_at_s(t_c[v], y_bp, grid=True)
        D_ap = D_ap - D_ap.mean(axis=1, keepdims=True)
        F_corr = np.empty_like(F_dog)
        for j in range(F_dog.shape[1]):
            F_corr[:, j] = interp1d(y_bp, F_dog[:, j], kind="cubic", bounds_error=False, fill_value="extrapolate")(
                y_bp - D_ap[:, j]
            )

        u_m = np.median(D_ap, axis=0)
        lo = u_m <= np.percentile(u_m, 10)
        hi = u_m >= np.percentile(u_m, 90)
        # Zoom to a 1200 um active segment with strong landmarks & large drift
        # Pick the 1200 um window where |F_dog[:, hi].mean - F_dog[:, lo].mean| improves most
        diff_raw = np.abs(F_dog[:, hi].mean(axis=1) - F_dog[:, lo].mean(axis=1))
        diff_cor = np.abs(F_corr[:, hi].mean(axis=1) - F_corr[:, lo].mean(axis=1))
        # Use 800-um window with highest spatial gradient energy * drift
        grad = np.abs(np.gradient(F_dog.mean(axis=1)))
        score = gaussian_filter1d(grad * np.ptp(D_ap, axis=1), sigma=12.0)
        y_center = float(y_bp[np.argmax(score)])
        y_lo = max(200.0, min(y_center - 500.0, 2600.0))
        y_hi = y_lo + 1000.0
        zm = (y_bp >= y_lo) & (y_bp <= y_hi)

        # Convert natural log to dB (20 / ln(10))
        k_db = 8.68589
        p_lo_raw = F_dog[zm][:, lo].mean(axis=1) * k_db
        p_hi_raw = F_dog[zm][:, hi].mean(axis=1) * k_db
        p_lo_cor = F_corr[zm][:, lo].mean(axis=1) * k_db
        p_hi_cor = F_corr[zm][:, hi].mean(axis=1) * k_db

        offset = max(float(np.ptp(p_lo_raw)), 4.0) * 1.15
        ax3.plot(p_lo_raw, y_bp[zm], color="#2166ac", lw=1.4, label="Low-drift 10% (raw)")
        ax3.plot(p_hi_raw, y_bp[zm], color="#b2182b", lw=1.4, ls="--", label="High-drift 10% (raw)")
        ax3.plot(p_lo_cor + offset, y_bp[zm], color="#2166ac", lw=1.4)
        ax3.plot(p_hi_cor + offset, y_bp[zm], color="#b2182b", lw=1.4, ls="--")
        ax3.axvline(0.5 * offset, color="0.75", lw=0.8, ls=":")
        ax3.text(
            0.0,
            y_hi + 25,
            "Before",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="0.3",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85),
        )
        ax3.text(
            offset,
            y_hi + 25,
            "After −drift.um",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color=COL_CODEC_NR,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85),
        )
        ax3.set_ylim(y_lo, y_hi + 110)
        ax3.set_ylabel("Depth (µm)", fontsize=8)
        ax3.set_title(
            f"LFP Profile Alignment (var red {row['var_red_dog_pct']:+.1f}%, {row['epoch_db_dog_raw']:.2f}→{row['epoch_db_dog_corr']:.2f} dB)",
            fontsize=8.8,
            fontweight="bold",
        )
        if row_i == 0:
            ax3.legend(frameon=False, loc="lower right", fontsize=7.5)
        if row_i == 2:
            ax3.set_xlabel("Spatial band-pass log-bipolar LFP (dB, offset)")
        ax3.grid(alpha=0.2)

    fig.suptitle(
        "Non-Rigid Depth-Resolved Drift Recovery (lfpack Spatial Codec) & LFP Interpolation Correction",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(FIG_DIR / "fig3_nonrigid_and_warp.png", dpi=180)
    plt.close(fig)


def make_pid_gallery(df: pd.DataFrame, cache, res, spike_maps=None):
    """Per-PID diagnostic figure for all 11 benchmark insertions:
    Top row:    Regions | A1. All-Spike Driftmap (pre-reg) | A2. lfpack Spatial-Codec LFP Map
    Bottom row: B. Zoomed Codec vs AP | C1. ONE AP Non-Rigid | C2. Codec Non-Rigid
    """
    br = BrainRegions()

    for _, row in df.iterrows():
        short = row["short"]
        idx = int(row["idx"])
        t_ap = cache[f"{short}_t_ap"]
        u_ap = cache[f"{short}_u_ap"]
        d_ap = cache[f"{short}_depths_ap"]
        atlas_id = cache[f"{short}_atlas_id"]
        y_full = cache[f"{short}_y"]

        t_c = res[f"{short}_t_c"]
        v = res[f"{short}_valid"]
        y_bp = res[f"{short}_y_bp40"]
        bp40 = res[f"{short}_bp40_col"]
        p_rig = zero_center(res[f"{short}_codec_rigid"])
        P_nr = res[f"{short}_codec_nonrigid"]
        wc_nr = res[f"{short}_win_centers_nr"]

        u_med = zero_center(np.median(u_ap, axis=1))
        u_q10 = np.percentile(u_ap - np.median(u_ap, axis=0, keepdims=True), 10, axis=1)
        u_q90 = np.percentile(u_ap - np.median(u_ap, axis=0, keepdims=True), 90, axis=1)

        me_nr = motion_util.get_motion_estimate(P_nr, time_bin_centers_s=t_c, spatial_bin_centers_um=wc_nr)
        nr_at_ap = me_nr.disp_at_s(t_c, d_ap, grid=True).T
        nr_med = zero_center(np.median(nr_at_ap, axis=1))

        t_max_min = float(t_c[-1] / 60.0)

        fig = plt.figure(figsize=(16.0, 9.0), constrained_layout=True)
        outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.22, 1.0], hspace=0.26)
        gs_top = outer[0].subgridspec(1, 3, width_ratios=[0.16, 1.0, 1.0], wspace=0.07)
        gs_bot = outer[1].subgridspec(1, 3, width_ratios=[1.25, 1.0, 1.0], wspace=0.16)

        # Top-left: brain regions strip
        ax_reg = fig.add_subplot(gs_top[0, 0])
        plot_brain_regions(atlas_id, channel_depths=y_full, brain_regions=br, ax=ax_reg, label="left")
        ax_reg.set_ylim(0, 3840)
        ax_reg.tick_params(axis="y", labelsize=7)
        ax_reg.set_title("Regions", fontsize=8.5, fontweight="bold")

        # Top-middle: A1. Original Spike Driftmap (all spikes: spikes.depths - drift.um)
        ax_sp = fig.add_subplot(gs_top[0, 1])
        if spike_maps is not None and f"{short}_R_raw" in spike_maps:
            R_sp = spike_maps[f"{short}_R_raw"]
            t_sp = spike_maps[f"{short}_times"]
            d_sp = spike_maps[f"{short}_depths"]
            nz = R_sp[R_sp > 0]
            vmax_sp = float(np.percentile(nz, 98.5)) if nz.size else 1.0
            ax_sp.imshow(
                R_sp,
                aspect="auto",
                cmap="binary",
                vmin=0,
                vmax=vmax_sp,
                origin="lower",
                extent=[float(t_sp[0]) / 60.0, float(t_sp[-1]) / 60.0, float(d_sp[0]), float(d_sp[-1])],
                interpolation="nearest",
            )
        ax_sp.set_ylim(0, 3840)
        ax_sp.set_xlim(0, t_max_min)
        ax_sp.set_yticks(np.arange(0, 3841, 500))
        ax_sp.set_yticklabels([])
        ax_sp.grid(axis="y", color="#2563eb", alpha=0.18, lw=0.6, ls="--")
        ax_sp.set_xlabel("Time (min)")
        ax_sp.set_title("A1. Spike Driftmap (all spikes: spikes.depths − drift.um)", fontweight="bold", fontsize=9.3)

        # Top-right: A2. lfpack Spatial-Codec Feature map right next to Spike Driftmap
        ax_img = fig.add_subplot(gs_top[0, 2])
        F = np.log(bp40 + 1e-9)
        F[:, ~v] = np.nan
        F = F - np.nanmean(F, axis=0, keepdims=True)
        F_dog = np.where(np.isfinite(F), F, 0.0)
        F_dog = gaussian_filter1d(F_dog, sigma=1.0, axis=0) - gaussian_filter1d(F_dog, sigma=10.0, axis=0)
        F_dog[:, ~v] = np.nan
        vlim = float(np.nanpercentile(np.abs(F_dog), 98))
        ax_img.pcolormesh(t_c / 60.0, y_bp, F_dog, cmap="RdBu_r", vmin=-vlim, vmax=vlim, shading="auto")
        ax_img.set_ylim(0, 3840)
        ax_img.set_xlim(0, t_max_min)
        ax_img.set_yticks(np.arange(0, 3841, 500))
        ax_img.set_yticklabels([f"{y}" for y in np.arange(0, 3841, 500)], fontsize=7.5)
        ax_img.yaxis.tick_right()
        ax_img.yaxis.set_label_position("right")
        ax_img.set_ylabel("Depth (µm)", fontsize=8)
        ax_img.grid(axis="y", color="k", alpha=0.18, lw=0.6, ls="--")
        ax_img.set_xlabel("Time (min)")
        ax_img.set_title("A2. lfpack Spatial-Codec LFP: DoG(log 40 µm bipolar RMS)", fontweight="bold", fontsize=9.3)

        # Bottom-col 0: B. Rigid + Non-rigid median traces (zoomed to AP scale)
        ax_tr = fig.add_subplot(gs_bot[0, 0])
        ax_tr.axhline(0, color="0.8", lw=0.7)
        ax_tr.fill_between(t_ap / 60.0, u_q10, u_q90, color="0.75", alpha=0.45, label="ONE AP (10–90% depths)")
        ax_tr.plot(t_ap / 60.0, u_med, color=COL_AP, lw=1.8, label=f"ONE AP med (ptp {row['ap_med_ptp_um']:.1f} µm)")
        ax_tr.plot(t_c / 60.0, p_rig, color=COL_CODEC_RIG, lw=1.6, label=f"Codec rigid (r={row['codec_rigid_r']:+.2f}, RMSE {row['codec_rigid_rmse_um']:.1f} µm)")
        ax_tr.plot(t_c / 60.0, nr_med, color=COL_CODEC_NR, lw=1.2, ls="--", label=f"Codec NR med (r={row['codec_nr_med_r']:+.2f}, RMSE {row['codec_nr_med_rmse_um']:.1f} µm)")
        ax_tr.set_xlim(0, t_max_min)
        ax_tr.set_xlabel("Time (min)")
        ax_tr.set_ylabel("Drift (µm)")
        ax_tr.set_title("B. lfpack Spatial-Codec vs. ONE AP Drift", fontweight="bold", fontsize=9.3)
        ax_tr.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="0.88", fontsize=7.5, loc="best")
        ax_tr.grid(alpha=0.2)

        # Bottom-cols 1 & 2: C1 & C2 Non-rigid AP vs Non-rigid Codec heatmaps
        u_ap_c = u_ap - u_ap.mean(axis=0, keepdims=True)
        nr_c = nr_at_ap - nr_at_ap.mean(axis=0, keepdims=True)
        vm = max(float(np.percentile(np.abs(u_ap_c), 99)), 12.0)

        ax_ap2 = fig.add_subplot(gs_bot[0, 1])
        im2 = ax_ap2.pcolormesh(t_ap / 60.0, d_ap, u_ap_c.T, cmap="RdBu_r", vmin=-vm, vmax=vm, shading="auto")
        ax_ap2.set_ylim(0, 3840)
        ax_ap2.set_xlim(0, t_max_min)
        ax_ap2.set_xlabel("Time (min)")
        ax_ap2.set_ylabel("Depth (µm)")
        ax_ap2.set_title(f"C1. ONE AP Non-Rigid (max {row['ap_max_depth_ptp_um']:.0f} µm)", fontweight="bold", fontsize=9.3)

        ax_nr2 = fig.add_subplot(gs_bot[0, 2])
        ax_nr2.pcolormesh(t_c / 60.0, d_ap, nr_c.T, cmap="RdBu_r", vmin=-vm, vmax=vm, shading="auto")
        ax_nr2.set_ylim(0, 3840)
        ax_nr2.set_xlim(0, t_max_min)
        ax_nr2.set_yticks([])
        ax_nr2.set_xlabel("Time (min)")
        ax_nr2.set_title(f"C2. Codec Non-Rigid (2D r={row['codec_nr_2d_r']:+.2f}, RMSE {row['codec_nr_2d_rmse_um']:.1f} µm)", fontweight="bold", fontsize=9.3)
        cbar = fig.colorbar(im2, ax=[ax_ap2, ax_nr2], fraction=0.030, pad=0.02)
        cbar.set_label("Drift (µm)", fontsize=8)

        fig.suptitle(
            f"PID #{idx:02d} · {row['pid']} ({row['top_regions']}) | "
            f"AP warp LFP var reduction: {row['var_red_dog_pct']:+.1f}%",
            fontsize=11.5,
            fontweight="bold",
        )
        fig.savefig(FIG_DIR / f"gallery_{short}.png", dpi=160)
        plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_DIR / "drift_metrics.csv")
    cache = np.load(DATA_DIR / "benchmark_drift_cache.npz")
    res = np.load(DATA_DIR / "lfp_drift_results.npz")
    sp_path = DATA_DIR / "spike_driftmaps.npz"
    spike_maps = np.load(sp_path) if sp_path.exists() else None

    print("Generating fig1_summary_comparison.png ...", flush=True)
    make_fig1_summary(df, cache)
    print("Generating fig2_all11_traces.png ...", flush=True)
    make_fig2_all11_traces(df, cache, res)
    print("Generating fig3_nonrigid_and_warp.png ...", flush=True)
    make_fig3_nonrigid_and_warp(df, cache, res)
    print("Generating 11 per-PID gallery figures ...", flush=True)
    make_pid_gallery(df, cache, res, spike_maps=spike_maps)
    print(f"Done! All figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
