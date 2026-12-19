"""Figures and tables of the geometry-invariance section (ibldsp.curvelets.GeometryInvariantUDCT).

Exact extracellular fields of 4 biophysical neurons (line-source forward model of
ibldevtools/olivier/curvlets/sparse_benchmark/forward_model.py, currents in ~/Documents/datadisk/synthetic_neurons)
sampled on full NP1 and NP2 shanks at 80 random positions and orientations.

Run from the ibl-neuropixel environment (branch feature/curvelets-denoiser):

    cd ~/PycharmProjects/ephys-atlas/packages/ibl-neuropixel
    uv run --with seaborn python ~/Documents/oliche-quarto/analyses/2026-12-np1-np2-pipeline-invariance/scripts/geometry_invariance.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import neuropixel
import numpy as np
import pandas as pd
import scipy.signal
import seaborn as sns
import torch
from curvelets.torch import UDCT

from ibldsp.curvelets import GeometryInvariantUDCT

sys.path.insert(0, str(Path.home().joinpath("Documents", "ibldevtools", "olivier", "curvlets", "sparse_benchmark")))
from forward_model import compute_eap, load_neuron_model  # noqa: E402

sns.set_theme(context="notebook")
FIGURES = Path(__file__).parents[1].joinpath("figures")
PATH_NEURONS = Path.home().joinpath("Documents", "datadisk", "synthetic_neurons")
NS, IT0, N_CONFIGS = 64, 20, 20  # samples per snippet, AP peak sample, positions per neuron
H = {v: neuropixel.trace_header(version=v) for v in (1, 2)}
GUDCT = {v: GeometryInvariantUDCT(H[v], dtype=np.float64) for v in (1, 2)}
TABLES = {v: GUDCT[v].wedge_table(NS) for v in (1, 2)}
rng = np.random.default_rng(5)


def record(model, version, offset, rot, dist_y):
    """Field of `model` on the channels of a full shank (384, NS), uV, 300 Hz high-pass, 30 kHz."""
    h = H[version]
    elec = np.c_[h["x"] - h["x"].mean(), np.full(h["x"].size, dist_y), h["y"]]
    w = compute_eap(model, elec, cell_offset_um=offset, cell_rot_deg=rot)
    w = scipy.signal.lfilter(*scipy.signal.butter(1, 300 / (model.fs_hz / 2), btype="high"), w, axis=1)
    return scipy.signal.resample_poly(w, 15, 32, axis=1)[:, 60 - IT0 : 60 - IT0 + NS] * 1e6


def row_mean(data, version):
    """Vanilla layout: mean of the 2 sites of each row, at the probe's native row pitch (192, NS)."""
    g = GUDCT[version]
    return (data[g.i1] + data[g.i2]) / 2


def per_wedge(coefs, version, zlo=600, zhi=2300):
    """C and G coefficients per wedge, restricted to depths inside both probes."""
    out = []
    for _, r in TABLES[version].iterrows():
        iz = (r["depth_um"] >= zlo) & (r["depth_um"] <= zhi)
        out.append(coefs[:, r["index"][iz].ravel()])
    return out


# %% Simulation: canonical (GeometryInvariantUDCT) and vanilla (UDCT on 32 rows around the soma) coefficients
udct_vanilla = UDCT((32, NS), num_scales=3, wedges_per_direction=3, dtype=torch.float64)
nw = len(TABLES[1])
err = {k: np.zeros((nw, 2)) for k in "CG"}  # per wedge: squared error, squared norm (NP2)
vanilla, round_trip = np.zeros(2), {1: [], 2: []}
example = None
for file_h5 in sorted(PATH_NEURONS.glob("*.h5")):
    model = load_neuron_model(file_h5)
    for i in range(N_CONFIGS):
        offset = (rng.uniform(-30, 30), 0.0, rng.uniform(900, 2000))
        rot = (rng.normal(0, 10), rng.normal(0, 10), rng.uniform(0, 360))
        dist_y = rng.uniform(20, 70)
        data = {v: record(model, v, offset, rot, dist_y) for v in (1, 2)}
        coefs = {v: GUDCT[v].forward(data[v]).numpy() for v in (1, 2)}
        for v in (1, 2):
            rec = GUDCT[v].backward(torch.from_numpy(coefs[v]), NS)
            round_trip[v].append(np.linalg.norm(rec - data[v]) / np.linalg.norm(data[v]))
        for iw, (a, b) in enumerate(zip(per_wedge(coefs[1], 1), per_wedge(coefs[2], 2))):
            for j, k in enumerate("CG"):
                err[k][iw] += np.sum(np.abs(a[j] - b[j]) ** 2), np.sum(np.abs(b[j]) ** 2)
        # vanilla: 32 rows of each probe centred on the soma, compared index by index
        snip = []
        for v in (1, 2):
            rm = row_mean(data[v], v)
            i0 = int(np.argmin(np.abs(GUDCT[v].z_rows - offset[2]))) - 16
            snip.append(udct_vanilla.forward(torch.from_numpy(np.ascontiguousarray(rm[i0 : i0 + 32])), structured=False).numpy())
        vanilla += np.sum(np.abs(snip[0] - snip[1]) ** 2), np.sum(np.abs(snip[1]) ** 2)
        if example is None and model.name.startswith("l5b"):
            example = {"data": data, "soma": offset[2]}
    print(f"{model.name}: {N_CONFIGS} positions")

table = TABLES[1][["scale", "direction", "wedge", "f_hz", "kz_cpmm", "common_band"]].copy()
for k in "CG":
    table[f"err_{k}"] = np.sqrt(err[k][:, 0] / err[k][:, 1])
table["energy"] = err["C"][:, 1] / err["C"][:, 1].sum()
cb = table["common_band"].to_numpy()
summary = pd.DataFrame(
    {
        "quantity": [
            "NP1 round trip (relative L2, max)",
            "NP2 round trip (relative L2, median)",
            "NP2 round trip (relative L2, max)",
            "C, NP1 vs NP2, vanilla UDCT on each probe's rows",
            "C, NP1 vs NP2, common band",
            "G, NP1 vs NP2, common band",
            "C, NP1 vs NP2, other wedges",
            "energy of C in the common band",
        ],
        "value": [
            np.max(round_trip[1]),
            np.median(round_trip[2]),
            np.max(round_trip[2]),
            np.sqrt(vanilla[0] / vanilla[1]),
            np.sqrt(err["C"][cb, 0].sum() / err["C"][cb, 1].sum()),
            np.sqrt(err["G"][cb, 0].sum() / err["G"][cb, 1].sum()),
            np.sqrt(err["C"][~cb, 0].sum() / err["C"][~cb, 1].sum()),
            table.loc[cb, "energy"].sum(),
        ],
    }
)
summary.to_csv(FIGURES.joinpath("geometry_invariance_summary.csv"), index=False)
print(summary.to_string())

# %% Edge effects: a neuron at the top of an NP1, coefficient energy on the bottom 600 um of the probe
model = load_neuron_model(PATH_NEURONS.joinpath("l5b_pyramidal_hay2011.h5"))
top = record(model, 1, (0.0, 0.0, 3700.0), (0.0, 0.0, 0.0), 30.0)
rows = []
for pad_um in (0, 160, 320, 640):
    g = GeometryInvariantUDCT(H[1], pad_um=pad_um, dtype=np.float64)
    c = g.forward(top).numpy()
    bottom = np.zeros(c.shape[1], dtype=bool)
    for _, r in g.wedge_table(NS).iterrows():
        bottom[r["index"][(r["depth_um"] >= g.z_grid[0]) & (r["depth_um"] < 600)].ravel()] = True
    nz = g.z_grid.size + sum(g.pad_z)
    rows.append({"pad_um": pad_um, "leak": np.sum(np.abs(c[:, bottom]) ** 2) / np.sum(np.abs(c) ** 2), "coefficients_vs_vanilla": nz / 192})
edges = pd.DataFrame(rows)
edges.to_csv(FIGURES.joinpath("geometry_invariance_edges.csv"), index=False)
print(edges.to_string())

# %% Figure: probe layouts, the same neuron on each probe's rows and on the common grid
fig, axs = plt.subplots(1, 5, figsize=(18, 5.5), gridspec_kw={"width_ratios": [0.6, 1, 1, 1, 1]})
for v, marker in ((1, "s"), (2, "o")):
    sel = H[v]["y"] < 140
    axs[0].scatter(H[v]["x"][sel] + (0 if v == 1 else 90), H[v]["y"][sel], marker=marker, s=40, label=f"NP{v}")
axs[0].set(title="sites (bottom 140 um)", xlabel="x (um)", ylabel="depth (um)", xticks=[])
axs[0].legend(loc="upper center", fontsize=9)
zc = example["soma"]
vmax = np.abs(row_mean(example["data"][2], 2)).max()
kw = {"aspect": "auto", "cmap": "PuOr", "vmin": -vmax, "vmax": vmax}
t_ext = [-IT0 / 30, (NS - IT0) / 30]
for ax, v in zip(axs[1:3], (1, 2)):
    rm = row_mean(example["data"][v], v)
    i0 = int(np.argmin(np.abs(GUDCT[v].z_rows - zc))) - 16
    ax.imshow(rm[i0 : i0 + 32], extent=[*t_ext, 32, 0], **kw)
    ax.set(title=f"NP{v}: 32 rows, as recorded", xlabel="time (ms)", ylabel="row" if v == 1 else "")
for ax, v in zip(axs[3:5], (1, 2)):
    img = GUDCT[v].images(example["data"][v])[0]
    iz = (GUDCT[v].z_grid >= zc - 320) & (GUDCT[v].z_grid < zc + 320)
    ax.imshow(img[iz], extent=[*t_ext, 320, -320], **kw)
    ax.set(title=f"NP{v}: C on the common 20 um grid", xlabel="time (ms)", ylabel="depth from soma (um)" if v == 1 else "")
fig.tight_layout()
fig.savefig(FIGURES.joinpath("geometry_images.png"), dpi=150)

# %% Figure: NP1 vs NP2 error per wedge, in the (f, kz) plane
fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, k in zip(axs, "CG"):
    sc = ax.scatter(table["f_hz"] / 1000, table["kz_cpmm"], c=table[f"err_{k}"].clip(0, 1), s=30 + 3000 * table["energy"],
                    cmap="magma_r", vmin=0, vmax=1, edgecolors="k")
    ax.axhline(GUDCT[1].kz_common, color="grey", ls="--")
    ax.text(0.2, GUDCT[1].kz_common + 0.4, "common band", color="grey")
    ax.set(title=f"{k}: NP1 vs NP2 relative error per wedge", xlabel="f (kHz)", ylabel="kz (cycles/mm)" if k == "C" else "")
fig.colorbar(sc, ax=axs, label="relative error (size: energy share of C)")
fig.savefig(FIGURES.joinpath("geometry_wedges.png"), dpi=150, bbox_inches="tight")
