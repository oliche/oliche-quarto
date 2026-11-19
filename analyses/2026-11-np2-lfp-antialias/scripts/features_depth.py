"""Depth profiles of the ibleatools LF and BPR (bipolar) features, before vs after the NP2 anti-aliasing fix."""
from pathlib import Path

import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(context="notebook", style="ticks")
PID = "2dc9f15a-1664-4428-b4e0-62dba4e89f69"
DATA = Path(__file__).parents[1].joinpath("artifacts")  # large, git-ignored
FIGS = Path.home().joinpath("Documents", "figures")
DATE = "2026-11-19"
C_OLD, C_NEW, C_OTHER = "#eb6834", "#2a78d6", "0.6"
FEATURES = {
    "rms_lf": "RMS LFP (µV)", "psd_delta": "PSD delta (dB)", "psd_theta": "PSD theta (dB)",
    "psd_gamma": "PSD gamma (dB)", "aperiodic_exponent": "aperiodic exponent", "psd_residual_theta": "residual theta",
    "rms_lf_bpr": "RMS BPR", "psd_delta_bpr": "PSD delta BPR (dB)", "psd_theta_bpr": "PSD theta BPR (dB)",
    "psd_alpha_bpr": "PSD alpha BPR (dB)", "psd_beta_bpr": "PSD beta BPR (dB)", "psd_gamma_bpr": "PSD gamma BPR (dB)",
}

df = pd.read_parquet(DATA.joinpath(f"{PID}_600.features.pqt"))
df2 = pd.read_parquet(DATA.joinpath(f"{PID}_1200.features.pqt"))
get = lambda d, v: d[d.version == v].groupby("axial_um").mean(numeric_only=True)  # average the 2 columns per depth
old, new, other = get(df, "old"), get(df, "new"), get(df2, "new")
acr = df[df.version == "new"].groupby("axial_um").acronym.first()

fig, axs = plt.subplots(2, 6, figsize=(22, 11), sharey=True)
for ax, (f, label) in zip(axs.flat, FEATURES.items()):
    scale = 1e6 if f == "rms_lf" else 1
    ax.plot(other[f] * scale, other.index, color=C_OTHER, lw=1, label="after, other snippet (t=1200 s)")
    ax.plot(old[f] * scale, old.index, color=C_OLD, lw=2.5, label="before (bug)")
    ax.plot(new[f] * scale, new.index, color=C_NEW, lw=1.5, ls="--", label="after (fix)")
    eff = np.nanmedian(np.abs(old[f] - new[f])) / new[f].std()
    eff_other = np.nanmedian(np.abs(other[f] - new[f])) / new[f].std()
    ax.set_title(f"{label}\nfix {eff:.3f} / snippet {eff_other:.2f} SD", fontsize=11)
# region boundaries on every panel, labels on the first column
bounds = np.r_[0, np.where(acr.values[1:] != acr.values[:-1])[0] + 1, acr.size]
for ax in axs.flat:
    for b in bounds[1:-1]:
        ax.axhline(acr.index[b] - 7.5, color="k", lw=0.5, ls=":")
for ax in axs[:, 0]:
    ax.set_ylabel("Depth along shank (µm)")
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        ax.text(0.02, acr.index[(b0 + b1 - 1) // 2], acr.values[b0], transform=ax.get_yaxis_transform(), fontsize=11, va="center")
axs[0, 0].legend(frameon=False, fontsize=9, loc="upper right")
sns.despine(fig)
fig.suptitle("ibleatools LF (top) and BPR / bipolar (bottom) features, 25 s at t=600 s, KM_012 2024-02-29 probe01c (NP2.4)\n"
             "title: median |before - after| and |t=600 - t=1200| in across-channel SD", fontsize=13)
fig.tight_layout()
fig.savefig(FIGS.joinpath(f"{DATE}_np2_lfp_antialias_features_depth_lf_bpr.png"), dpi=130)
