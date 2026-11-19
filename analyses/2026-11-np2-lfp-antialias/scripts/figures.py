"""Figures for ibl-neuropixel#102: impact of the NP2 LFP anti-aliasing fix on one NP2.4 hippocampal shank."""
from pathlib import Path

import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal
import seaborn as sns

sns.set_theme(context="notebook", style="ticks")
PID = "2dc9f15a-1664-4428-b4e0-62dba4e89f69"
DATA = Path(__file__).parents[1].joinpath("artifacts")  # large, git-ignored
FIGS = Path.home().joinpath("Documents", "figures")
DATE = "2026-11-19"
C_OLD, C_NEW = "#eb6834", "#2a78d6"
FS_AP, FS_LF = 30_000, 2_500

d = np.load(DATA.joinpath(f"{PID}_600.npz"))
dff = pd.read_parquet(DATA.joinpath(f"{PID}_600.features.pqt"))
chans = dff[dff.version == "new"].set_index("channel").sort_index()
order = np.argsort(chans.axial_um.values, kind="stable")

# %% Figure 1: filters, spectra, traces
sos = {
    "old": scipy.signal.butter(N=2, Wn=1000 / FS_LF / 2, btype="lowpass", output="sos"),
    "new": scipy.signal.butter(N=4, Wn=0.8 * FS_LF / 2, fs=FS_AP, btype="lowpass", output="sos"),
}
fig, axs = plt.subplots(2, 2, figsize=(14, 9))
# A: effective response of sosfiltfilt (squared magnitude) on the 30 kHz signal
ax = axs[0, 0]
for k, c in zip(("old", "new"), (C_OLD, C_NEW)):
    f, h = scipy.signal.sosfreqz(sos[k], worN=2 ** 14, fs=FS_AP)
    lab = "before: N=2, 3 kHz (bug)" if k == "old" else "after: N=4, 1 kHz (fix)"
    ax.plot(f, 20 * np.log10(np.abs(h) ** 2 + 1e-12), color=c, lw=2, label=lab)
ax.axvspan(FS_LF / 2, 7_500, color="0.85", zorder=0)
ax.text(FS_LF / 2 + 150, -60, "aliases back into\n0-1250 Hz after [::12]", fontsize=10, color="0.3")
ax.axvline(FS_LF / 2, color="0.4", ls="--", lw=1)
ax.set(xlim=(0, 7_500), ylim=(-100, 5), xlabel="Frequency (Hz)", ylabel="Gain, filtfilt (dB)",
       title="A. Anti-aliasing filter before decimation 30 kHz -> 2.5 kHz")
ax.legend(loc="upper right", frameon=True)
# B: median PSD across channels
ax = axs[0, 1]
psd = {}
for k, c in zip(("old", "new"), (C_OLD, C_NEW)):
    fw, psd[k] = scipy.signal.welch(d[k], fs=FS_LF, nperseg=FS_LF)
    ax.loglog(fw[1:], np.median(psd[k], axis=0)[1:], color=c, lw=2, label={"old": "before", "new": "after"}[k])
ax.axvspan(300, FS_LF / 2, color="0.9", zorder=0)
ax.text(330, ax.get_ylim()[0] * 3 if False else np.median(psd["new"], axis=0)[5], "not used by\natlas features\n(> 300 Hz)",
        fontsize=10, color="0.3")
ax.set(xlim=(1, FS_LF / 2), xlabel="Frequency (Hz)", ylabel="PSD (V$^2$/Hz)", title="B. LFP PSD, median over 96 channels")
ax.legend(frameon=False)
# C: per-channel ratio before / after (dB), depth sorted
ax = axs[1, 0]
ratio_db = 10 * np.log10(psd["old"][order] / psd["new"][order])
im = ax.imshow(ratio_db, aspect="auto", origin="lower", cmap="PuOr_r", vmin=-15, vmax=15,
               extent=[fw[0], fw[-1], 0, ratio_db.shape[0]], interpolation="nearest")
acr = chans.acronym.values[order]
bounds = np.r_[0, np.where(acr[1:] != acr[:-1])[0] + 1, acr.size]
for b0, b1 in zip(bounds[:-1], bounds[1:]):
    ax.axhline(b0, color="k", lw=0.5)
    ax.text(fw[-1] - 20, (b0 + b1) / 2, acr[b0], ha="right", va="center", fontsize=10)
ax.set(xlabel="Frequency (Hz)", ylabel="Channel (sorted by depth)", title="C. PSD ratio before / after, per channel")
plt.colorbar(im, ax=ax, label="dB")
# D: trace snippet on the channel with the largest high-frequency excess
ax = axs[1, 1]
ich = int(np.argmax(ratio_db[:, fw > 300].mean(axis=1)))
ich = order[ich]
sos_hp = scipy.signal.butter(3, 150, fs=FS_LF, btype="highpass", output="sos")
hf = {k: scipy.signal.sosfiltfilt(sos_hp, d[k][ich]) for k in ("old", "new")}
# window centred on the largest discrepancy
win = int(0.05 * FS_LF)
i0 = int(np.argmax(np.convolve(np.abs(hf["old"] - hf["new"]), np.ones(win), "same"))) - win // 2
t_win = 600 + i0 / FS_LF
tt = np.arange(win) / FS_LF * 1e3
for k, c in zip(("old", "new"), (C_OLD, C_NEW)):
    ax.plot(tt, hf[k][i0:i0 + win] * 1e6, color=c, lw=1.5, label={"old": "before", "new": "after"}[k])
ax.plot(tt, (hf["old"] - hf["new"])[i0:i0 + win] * 1e6 - 3 * np.std(hf["new"]) * 1e6, color="0.3", lw=1, label="difference (offset)")
ax.set(xlabel=f"Time from t={t_win:.3f} s (ms)", ylabel="LFP > 150 Hz (µV)", title=f"D. Trace, channel {ich} ({chans.acronym[ich]}), 150-1250 Hz")
ax.legend(frameon=False, loc="upper right", fontsize=10)
sns.despine(fig)
fig.suptitle(f"NP2.4 LFP extraction before / after ibl-neuropixel#102 fix - KM_012 2024-02-29 probe01c, 25 s at t=600 s", fontsize=13)
fig.tight_layout()
fig.savefig(FIGS.joinpath(f"{DATE}_np2_lfp_antialias_spectra.png"), dpi=150)

# %% Figure 2: feature changes relative to across-channel spread, vs snippet-to-snippet variability
d2 = pd.read_parquet(DATA.joinpath(f"{PID}_1200.features.pqt"))
new2 = d2[d2.version == "new"].set_index("channel").sort_index()
old = dff[dff.version == "old"].set_index("channel").sort_index()
features = [c for c in chans.columns if chans[c].dtype.kind == "f" and c not in ("lateral_um", "axial_um", "label", "atlas_id", "decay_n_peaks")]
spread = chans[features].std()
rows = []
for f in features:
    rows.append(dict(feature=f, comparison="bug fix (before vs after, same snippet)",
                     value=np.nanmedian(np.abs(old[f] - chans[f])) / spread[f]))
    rows.append(dict(feature=f, comparison="other snippet (t=600 s vs t=1200 s, after)",
                     value=np.nanmedian(np.abs(new2[f] - chans[f])) / spread[f]))
dfz = pd.DataFrame(rows)
dfz.to_csv(DATA.joinpath(f"{PID}_feature_effect_sizes.csv"), index=False)
fig, ax = plt.subplots(figsize=(9, 10))
sns.pointplot(dfz, y="feature", x="value", hue="comparison", palette=[C_OLD, "0.5"], linestyles="none",
              markers=["o", "s"], ax=ax, dodge=0.3)
ax.set(xscale="log", xlabel="median |Δ feature| / across-channel std", ylabel="",
       )
ax.set_title("Feature change due to the fix vs. snippet-to-snippet variability", pad=55)
ax.axvline(0.1, color="0.7", ls=":", lw=1)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.02), fontsize=10, ncols=1)
sns.despine(fig)
fig.tight_layout()
fig.savefig(FIGS.joinpath(f"{DATE}_np2_lfp_antialias_features.png"), dpi=150)
print(dfz.pivot(index="feature", columns="comparison", values="value").round(4).to_string())
plt.show()
