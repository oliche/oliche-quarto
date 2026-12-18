"""
One-figure summary of lfpack, in IBL figure style, two layouts.

A: 3 s of insertion dab512bd (visual cortex, hippocampus, thalamus): uncompressed, lfpack default tier and their
   difference, with the brain regions on the left, and the power spectra per region of the uncompressed and fine-tier
   signals. Layout ``bpr`` adds the bipolar-referenced (BPR) signal as a
   second row; layout ``lfp`` shows the voltage only.
B: waffle of the BWM v05 archive size of each tier (one square = 1 % of the float32 signal at 250 Hz), and decoding
   performance of each tier as a percentage of the uncompressed signal.

Panel A is the v05 docs example (`lfpack_doc_examples.py`): a 32.8 s chunk compressed on its own from the v1.1 Cadzow
output, so the difference is the codec alone. Behaviour decoding is v05 (11 benchmark insertions, mean ± s.e.m.),
brain-region decoding is v04 (TS3, 3 seeds): region decoding has not been re-run on v05.
"""

# %%
import tempfile
from pathlib import Path

import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from brainbox.ephys_plots import plot_brain_regions
from ibl_style.style import figure_style
from ibl_style.utils import MM_TO_INCH
from iblatlas.regions import BrainRegions
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.signal import welch

from cadzow_compression import CACHE_DIR, H, compress_roundtrip, snr_db

DATE = '2026-12-15'
HERE = Path(__file__).parent
SVD_DIR = HERE.parent.joinpath('2026-06-lfp-compression-svd')
ATLAS_CACHE = HERE.parent.joinpath('2026-10-csd', 'channels_atlas_ids.csv')
FIG_DIR = Path.home().joinpath('Documents', 'figures')
PID = 'dab512bd-a02d-4c1f-8dbc-9155a163efc0'
FS = 250.0
SNIPPET = slice(int(4 * FS), int(7 * FS))
RESID_GAIN = 1  # colour-scale gain of the difference column (1: same scale as the signal)
# v05 BWM archive (docs/how-to/bwm-dataset.qmd): alpha, file size in GB and fraction of the float32 250 Hz signal
TIERS = pd.DataFrame(
    dict(alpha=[14.0, 7.0, 2.5], gb=[10.1, 20.0, 43.4], ratio=[0.78e-2, 1.55e-2, 3.36e-2]),
    index=['small', 'default', 'fine'],
)
SHOWN = ['small', 'default', 'fine']  # tiers in panel B
COLORS = {'small': '#7fb2d9', 'default': '#3182bd', 'fine': '#e6550d'}
GREY = '0.88'
REGIONS = BrainRegions()
COSMOS = {'Isocortex': 'cortex', 'HPF': 'hippocampus', 'TH': 'thalamus'}  # spectra regions, display names


def bipolar(lfp):
    """Difference between consecutive sites of the same probe column, (nc, ns); last site repeats its neighbour."""
    out = np.zeros(lfp.shape)
    for col in np.unique(H['col']):
        itr = np.where(H['col'] == col)[0]
        itr = itr[np.argsort(H['row'][itr])]
        out[itr[:-1]] = np.diff(lfp[itr], axis=0)
        out[itr[-1]] = out[itr[-2]]
    return out


def region_ticks(atlas_ids, min_channels=14):
    """Tick positions and acronyms of the contiguous region segments at least ``min_channels`` long."""
    acronyms = REGIONS.id2acronym(atlas_ids)
    edges = np.r_[0, np.flatnonzero(acronyms[1:] != acronyms[:-1]) + 1, acronyms.size]
    keep = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a >= min_channels]
    return [(a + b - 1) / 2 for a, b in keep], [acronyms[a] for a, _ in keep]


def load_example():
    """
    Uncompressed chunk, its default- and fine-tier reconstructions (all (nc, ns) in V), default compression ratio
    and SNR.
    """
    x = np.load(CACHE_DIR.joinpath(f'{PID}_exp_np1_missing.npy')).astype(np.float64)
    y = np.load(CACHE_DIR.joinpath(f'{PID}_exp_v05_default.npy')).astype(np.float64)
    y_fine = np.load(CACHE_DIR.joinpath(f'{PID}_exp_v05_fine.npy')).astype(np.float64)
    with tempfile.TemporaryDirectory() as tmp:
        size, _ = compress_roundtrip(x, TIERS.alpha['default'], tmp)
    return x, y, y_fine, size / (x.size * 4), snr_db(x, y)


def panel_a(fig, gs, rows):
    """Region strip then uncompressed / lfpack / difference, one row per signal in ``rows`` ('LFP', 'BPR')."""
    x, y, y_fine, ratio, snr = load_example()
    atlas_ids = pd.read_csv(ATLAS_CACHE).query('pid == @PID').sort_values('channel')['atlas_id'].values
    sub = gs.subgridspec(len(rows), 7, width_ratios=[0.13, 1, 1, 1, 0.04, 0.55, 1.25], wspace=0.08, hspace=0.12)
    transforms = {'LFP': lambda v: v * 1e6, 'BPR': lambda v: bipolar(v) * 1e6}
    axes = np.array([[fig.add_subplot(sub[i, j]) for j in range(7)] for i in range(len(rows))])
    for ax in axes[:, 5]:
        ax.axis('off')
    for i, row in enumerate(rows):
        imgs = [transforms[row](v[:, SNIPPET]) for v in (x, y, x - y)]
        vmax = np.percentile(np.abs(imgs[0]), 99)
        plot_brain_regions(atlas_ids, channel_depths=np.arange(atlas_ids.size), brain_regions=REGIONS,
                           ax=axes[i, 0], label='left')
        axes[i, 0].set_ylim(-0.5, atlas_ids.size - 0.5)
        axes[i, 0].set_yticks(*region_ticks(atlas_ids))
        axes[i, 0].tick_params(axis='y', labelsize=5.5, length=0)
        axes[i, 1].text(0.02, 0.98, row, transform=axes[i, 1].transAxes, ha='left', va='top', fontsize=7,
                        fontweight='bold', bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.85, lw=0))
        for j, img in enumerate(imgs):
            ax = axes[i, j + 1]
            im = ax.imshow(img * (RESID_GAIN if j == 2 else 1), aspect='auto', cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                           origin='lower', interpolation='none', extent=(0, 3, -0.5, atlas_ids.size - 0.5))
            ax.set_yticks([])
            ax.set_xticks([0, 1, 2, 3] if j == 0 else [1, 2, 3])  # no 3|0 clash between panels
            if i < len(rows) - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel('time (s)')
            for side in ('top', 'right'):
                ax.spines[side].set_visible(True)
        cb = fig.colorbar(im, cax=axes[i, 4])
        cb.ax.set_title('µV', fontsize=6, loc='left')
        cb.outline.set_linewidth(0.5)
        panel_spectrum(axes[i, 6], transforms[row](x), transforms[row](y_fine), atlas_ids, row,
                       last=i == len(rows) - 1)
    axes[0, 6].set_title('power spectra per region')
    titles = ['uncompressed', f'lfpack ({1 / ratio:.0f}× smaller)',
              'difference' + (f' (× {RESID_GAIN})' if RESID_GAIN != 1 else '')]
    for ax, title in zip(axes[0, 1:4], titles):
        ax.set_title(title)
    axes[0, 2].text(0.97, 0.03, f'SNR {snr:.0f} dB', transform=axes[0, 2].transAxes, ha='right', va='bottom',
                    fontsize=6, bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.85, lw=0))
    return axes[0, 0]


def panel_spectrum(ax, x, y, atlas_ids, unit, last=True):
    """
    Welch PSD per Cosmos region (cortex, hippocampus, thalamus): median over the uncompressed channels (solid) with
    their interquartile band, and median over the lfpack fine-tier channels (dashed). Each region takes the colour of its most common
    Allen region, as in the region strip (the Cosmos colours of Isocortex and HPF are both green).
    """
    f, px = welch(x, fs=FS, nperseg=1024, axis=-1)
    _, py = welch(y, fs=FS, nperseg=1024, axis=-1)
    sel = f >= 1
    cosmos = REGIONS.id2acronym(REGIONS.remap(atlas_ids, source_map='Allen', target_map='Cosmos'))
    rgb = REGIONS.get(atlas_ids)['rgb'] / 255
    handles = []
    for name, label in COSMOS.items():
        isel = np.flatnonzero(cosmos == name)
        ids, counts = np.unique(atlas_ids[isel], return_counts=True)
        color = rgb[isel[atlas_ids[isel] == ids[np.argmax(counts)]][0]]
        q25, q50, q75 = np.percentile(px[isel][:, sel], [25, 50, 75], axis=0)
        ax.fill_between(f[sel], q25, q75, color=color, alpha=0.25, lw=0)
        ax.plot(f[sel], q50, color=color, lw=1.2)
        ax.plot(f[sel], np.median(py[isel][:, sel], axis=0), color='k', lw=0.6, ls=(0, (2, 1.5)))
        handles.append(Line2D([], [], color=color, lw=1.2, label=f'{label} ({isel.size} ch.)'))
    ax.set(xscale='log', yscale='log', ylabel=f'{unit} PSD (µV²/Hz)', xlim=(1, FS / 2))
    if last:
        ax.set_xlabel('frequency (Hz)')
        handles.append(Line2D([], [], color='k', lw=0.6, ls=(0, (2, 1.5)), label='lfpack fine'))
        handles.append(Patch(color='0.6', alpha=0.4, lw=0, label='interquartile range'))
        ax.legend(handles=handles, loc='lower left', fontsize=5.5, frameon=False)
    else:
        ax.set_xticklabels([])


def panel_waffle(ax, n=10):
    """One n × n grid per tier, one square = 1 / n² of the float32 signal, filled up to the tier's size."""
    gap = 2.5
    for k, tier in enumerate(SHOWN):
        x0, row = k * (n + gap), TIERS.loc[tier]
        filled = row.ratio * n ** 2
        for c in range(n ** 2):
            i, j = c % n, c // n
            ax.add_patch(Rectangle((x0 + i + 0.08, j + 0.08), 0.84, 0.84, fc=GREY, ec='none'))
            if c < filled:
                ax.add_patch(Rectangle((x0 + i + 0.08, j + 0.08), 0.84 * min(1, filled - c), 0.84, fc=COLORS[tier],
                                       ec='none'))
        ax.text(x0 + n / 2, n + 0.6, f'{tier} (α = {row.alpha:g})', ha='center', va='bottom', fontsize=7,
                color=COLORS[tier], fontweight='bold')
        ax.text(x0 + n / 2, -0.5, f'{row.ratio:.1%} · {row.gb:g} GB', ha='center', va='top', fontsize=7)
    total = TIERS.gb['default'] / TIERS.ratio['default']
    width = len(SHOWN) * n + (len(SHOWN) - 1) * gap
    ax.text(width / 2, -2.6, f'one square = 1 % of the uncompressed BWM LFP\n(float32 at 250 Hz, {total / 1e3:.2f} TB)',
            ha='center', va='top', fontsize=6, color='0.35')
    ax.set(xlim=(-0.5, width + 0.5), ylim=(-6, n + 2.5), aspect='equal')
    ax.axis('off')


def decoding_table():
    """% of the uncompressed decoding score per metric and tier, with its s.e.m."""
    beh = pd.read_csv(SVD_DIR.joinpath('2026-10-11_decoding_tiers_v05.csv'))
    beh = beh[beh.tier.str.startswith('v05')].assign(tier=lambda d: d.tier.str.removeprefix('v05 '))
    beh = beh.pivot(index='pid', columns='tier')
    rows = []
    # balanced accuracy is scored above chance (0.5); wheel R² is already zero at chance
    for metric, label, chance in [('wheel', 'wheel speed', 0.0), ('feedback', 'feedback', 0.5)]:
        ref = (beh[metric, 'uncompressed'] - chance).mean()
        for tier in SHOWN:
            rel = (beh[metric, tier] - beh[metric, 'uncompressed']) / ref
            rows.append(dict(metric=label, tier=tier, y=100 * (1 + rel.mean()), err=100 * rel.sem()))
    reg = pd.read_csv(SVD_DIR.joinpath('2026-10-02_ts3_all_tiers_region_decoding.csv'))
    reg = reg.groupby('tier')['cv_accuracy'].agg(['mean', 'sem'])
    for tier in SHOWN:
        r = reg.loc[f'v04-{tier}'] / reg.loc['uncompressed', 'mean']
        rows.append(dict(metric='brain region', tier=tier, y=100 * r['mean'], err=100 * r['sem']))
    return pd.DataFrame(rows)


def panel_decoding(ax):
    """Bars from 0: one group per decoded variable, one bar per tier on a grey 100 % track, % of uncompressed."""
    df = decoding_table()
    metrics = df.metric.unique()
    h = 0.24
    for k, metric in enumerate(metrics):
        for t, tier in enumerate(SHOWN):
            r = df[(df.metric == metric) & (df.tier == tier)].iloc[0]
            yy = k + (t - (len(SHOWN) - 1) / 2) * (h + 0.05)
            ax.barh(yy, 100, height=h, color=GREY, lw=0, zorder=1)
            ax.barh(yy, r.y, height=h, color=COLORS[tier], lw=0, zorder=2)
            ax.errorbar(r.y, yy, xerr=r.err, fmt='none', ecolor='0.15', elinewidth=0.6, capsize=1, zorder=3)
            ax.text(104, yy, f'{r.y:.0f} %', va='center', ha='left', fontsize=6, color=COLORS[tier])
    ax.set_yticks(range(len(metrics)), metrics)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set(xlim=(0, 115), ylim=(len(metrics) - 0.55, -0.55), xlabel='decoding, % of uncompressed')


def make_figure(layout):
    """Render one layout: A on top (rows LFP and BPR for 'bpr', LFP only for 'lfp'), B below."""
    figure_style()
    rows = ['LFP', 'BPR'] if layout == 'bpr' else ['LFP']
    fig = plt.figure(figsize=(180 * MM_TO_INCH, (138 if layout == 'bpr' else 98) * MM_TO_INCH))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.8, 1.4], height_ratios=[1.15 * len(rows), 0.8], wspace=0.25,
                          hspace=0.45 / len(rows) ** 0.5, left=0.07, right=0.97, top=0.92 + 0.02 * (len(rows) - 1),
                          bottom=0.1 / len(rows) ** 0.5)
    ax_a = panel_a(fig, gs[0, :], rows)
    ax_w, ax_d = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    panel_waffle(ax_w)
    panel_decoding(ax_d)
    for ax, letter in [(ax_a, 'A'), (ax_w, 'B')]:
        fig.text(ax.get_position().x0 - 0.045, ax.get_position().y1 + 0.025, letter, fontsize=10, fontweight='bold')
    for ext in ('png', 'pdf'):
        fig.savefig(FIG_DIR.joinpath(f'{DATE}_lfpack_summary_{layout}.{ext}'), dpi=300)
    return fig


# %%
if __name__ == '__main__':
    make_figure('lfp')  # 'bpr' adds a bipolar-referenced row to panel A
