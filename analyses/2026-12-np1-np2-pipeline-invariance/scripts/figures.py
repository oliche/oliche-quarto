"""Figures of the NP1 / NP2 pipeline invariance report (zero-phase harmonisation, ibldsp.harmonise).

Run from the ibl-neuropixel environment (branch feature/curvelets-denoiser, ibldsp.harmonise):

    cd ~/PycharmProjects/ephys-atlas/packages/ibl-neuropixel
    uv run --with seaborn python ~/Documents/oliche-quarto/analyses/2026-12-np1-np2-pipeline-invariance/scripts/figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal
import seaborn as sns

from ibldsp.harmonise import (
    DC_HIGHPASS,
    NP1_AP_HIGHPASS,
    NP1_LF_LOWPASS,
    TARGET_AP,
    FirstOrder,
    harmonise,
)

sns.set_theme(context="notebook")
FIGURES = Path(__file__).parents[1].joinpath("figures")
FIGURES.mkdir(exist_ok=True)
FS, UP = 30_000.0, 8  # AP sampling, oversampling factor standing in for the analog front end
NP1_AP = {"dc_highpass": DC_HIGHPASS, "ap_highpass": NP1_AP_HIGHPASS}
NP2_AP = {"dc_highpass": DC_HIGHPASS}
DESTRIPE_HP = scipy.signal.butter(3, 300, "highpass", fs=FS, output="sos")  # ibldsp.voltage.destripe


def spike(t, t0=0.05):
    """Synthetic biphasic extracellular spike, volts: sharp trough then slower positive phase."""
    return -100e-6 * np.exp(-(((t - t0) / 150e-6) ** 2)) + 40e-6 * np.exp(-(((t - t0 - 400e-6) / 300e-6) ** 2))


def probe(stages, duration=0.1):
    """Record the spike through causal first-order stages simulated at UP x FS, then sample at FS."""
    t = np.arange(int(duration * FS * UP)) / (FS * UP)
    x = spike(t)
    for st in stages:
        x = scipy.signal.sosfilt(scipy.signal.butter(1, st.fc, st.btype, fs=FS * UP, output="sos"), x)
    return scipy.signal.decimate(x, UP, ftype="fir", zero_phase=True)


def describe(x):
    """Trough (V), peak / trough ratio and trough-to-peak time (s) of a waveform."""
    i = x.argmin()
    return {"trough_uV": x.min() * 1e6, "peak_trough": abs(x.max() / x.min()), "trough_to_peak_ms": x[i:].argmax() / FS * 1e3}


# %% 1. analog responses and target
f = np.logspace(-1, np.log10(15e3), 2000)
chains = {
    "NP1 AP": [DC_HIGHPASS, NP1_AP_HIGHPASS],
    "NP2 (full band)": [DC_HIGHPASS],
    "NP1 LF": [DC_HIGHPASS, NP1_LF_LOWPASS],
}
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
for (name, stages), color in zip(chains.items(), sns.color_palette(n_colors=3)):
    h = np.prod([s.response(f) for s in stages], axis=0)
    axs[0].semilogx(f, 20 * np.log10(np.abs(h)), color=color, label=name)
    axs[1].semilogx(f, np.degrees(np.angle(h)), color=color, label=name)
target = np.prod([s.power(f) for s in TARGET_AP.values()], axis=0)
axs[0].semilogx(f, 10 * np.log10(target), "k--", label="harmonised AP, both probes")
axs[1].semilogx(f, np.zeros_like(f), "k--", label="harmonised AP, both probes")
axs[0].set(xlabel="Frequency (Hz)", ylabel="Magnitude (dB)", ylim=(-40, 3), title="Magnitude")
axs[1].set(xlabel="Frequency (Hz)", ylabel="Phase (deg)", ylim=(-100, 185), title="Phase")
axs[0].legend(loc="lower right", fontsize=9)
fig.suptitle("First-order analog chains (nominal corners) and the zero-phase target")
fig.tight_layout()
fig.savefig(FIGURES.joinpath("filter_responses.png"), dpi=150)

# %% 2. the same spike through NP1 and NP2, current pipeline vs harmonised
np1, np2 = probe(NP1_AP.values()), probe(NP2_AP.values())
waveforms = {
    "NP1, current pipeline": scipy.signal.sosfiltfilt(DESTRIPE_HP, np1),
    "NP2, current pipeline": scipy.signal.sosfiltfilt(DESTRIPE_HP, np2),
    "NP1, harmonised": scipy.signal.sosfiltfilt(DESTRIPE_HP, harmonise(np1[None], FS, NP1_AP, TARGET_AP)[0]),
    "NP2, harmonised": scipy.signal.sosfiltfilt(DESTRIPE_HP, harmonise(np2[None], FS, NP2_AP, TARGET_AP)[0]),
}
window = slice(int(0.047 * FS), int(0.054 * FS))
pd.DataFrame({k: describe(v[window]) for k, v in waveforms.items()}).T.round(3).to_csv(FIGURES.joinpath("spike_table.csv"))
t_ms = (np.arange(window.stop - window.start) + window.start) / FS * 1e3 - 50
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
colors = sns.color_palette(n_colors=2)
for ax, suffix in zip(axs, ("current pipeline", "harmonised")):
    for color, hw in zip(colors, ("NP1", "NP2")):
        ax.plot(t_ms, waveforms[f"{hw}, {suffix}"][window] * 1e6, color=color, lw=2, ls="-" if hw == "NP1" else "--", label=hw)
    ax.set(xlabel="Time (ms)", title=suffix.capitalize())
    ax.legend()
axs[0].set_ylabel("Voltage (µV)")
fig.suptitle("One spike recorded through NP1 and NP2 front ends, after the 300 Hz destripe high-pass")
fig.tight_layout()
fig.savefig(FIGURES.joinpath("spike_waveforms.png"), dpi=150)

# %% 3. sensitivity to the actual NP1 corner: NP1 vs NP2 peak / trough mismatch for three pipelines
def peak_trough(x):
    return describe(scipy.signal.sosfiltfilt(DESTRIPE_HP, x)[window])["peak_trough"]


np2_current = peak_trough(np2)
np2_nominal = peak_trough(harmonise(np2[None], FS, NP2_AP, TARGET_AP)[0])
rows = []
for fc in np.arange(150, 501, 25):
    true_np1 = {"dc_highpass": DC_HIGHPASS, "ap_highpass": FirstOrder("highpass", float(fc))}
    np1 = probe(true_np1.values())
    rows.append({
        "fc": fc,
        "current pipeline": peak_trough(np1) / np2_current - 1,
        "harmonised, nominal 300 Hz model": peak_trough(harmonise(np1[None], FS, NP1_AP, TARGET_AP)[0]) / np2_nominal - 1,
        # once measured, the corner is both the NP1 model and the target
        "harmonised, measured corner": peak_trough(harmonise(np1[None], FS, true_np1, true_np1)[0])
        / peak_trough(harmonise(np2[None], FS, NP2_AP, true_np1)[0]) - 1,
    })
df = pd.DataFrame(rows).set_index("fc") * 100
df.round(2).to_csv(FIGURES.joinpath("corner_sensitivity.csv"))
fig, ax = plt.subplots(figsize=(8, 4.5))
for col, color in zip(df.columns, sns.color_palette(n_colors=3)):
    ax.plot(df.index, df[col], color=color, lw=2, marker="o", ms=4, label=col)
ax.axhline(0, color="k", lw=0.5)
ax.axvline(300, color="gray", lw=0.5, ls=":")
ax.set(xlabel="Actual NP1 AP high-pass corner (Hz)", ylabel="NP1 vs NP2 peak / trough mismatch (%)",
       title="Spike shape mismatch between hardware vs the actual NP1 corner")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(FIGURES.joinpath("corner_sensitivity.png"), dpi=150)
print(pd.read_csv(FIGURES.joinpath("spike_table.csv")).to_string())
print(df.round(1).to_string())
