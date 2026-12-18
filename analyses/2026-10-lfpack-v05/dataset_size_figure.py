"""
The Brain-Wide Map on a laptop: raw size of each data type against its compressed, analysis-ready release.

Raw sizes:
- Spikes: the spike trains of all sorted clusters (good and bad, 21 B spikes), as ALF ``spikes.times`` (float64) and
  ``spikes.clusters`` (uint32), from the cluster spike counts of the bwm_ephys release.
- LFP: the resampled signal, float32 at 250 Hz (384 channels × 940 h), from the fine-tier compression ratio of the
  BWM archive (1 / 29.85).
- Behaviour: the released wheel, event and pose arrays (9.2 B values, read from the Blosc headers of the 459
  bwm_behavior v2.0.0 session shards) as float32, i.e. without the videos. Pose is counted at its released rates
  (60 Hz side cameras, 30 Hz body camera).
Compressed sizes: bwm_ephys v1.2.1 (spikepack spike trains of the good units, plus waveforms, autocorrelograms and
unit attributes), bwm_behavior v2.0.0 and bwm_lfp v05 (lfpack fine tier).
"""

from pathlib import Path

import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ibl_style.style import figure_style
from ibl_style.utils import MM_TO_INCH

DATE = '2026-12-15'
FIG_DIR = Path.home().joinpath('Documents', 'figures')
HOURS = 940
GB = 1e9
CLUSTERS = Path.home().joinpath('Documents', 'ibl-ai-agent', 'reports', 'datasets', 'bwm_ephys', '1.2.1', 'clusters.pqt')
N_SPIKES = pd.read_parquet(CLUSTERS, columns=['spike_count'])['spike_count'].astype(np.int64).sum()
RAW_SPIKES = N_SPIKES * (8 + 4) / GB  # spikes.times float64 + spikes.clusters uint32
LFP_FINE_GB = 43.4
RAW_LF = LFP_FINE_GB * 29.850746268656717  # float32 at 250 Hz
RAW_BEHAVIOUR = 9.199e9 * 4 / GB  # float32 equivalent of the released behaviour arrays
ROWS = [  # label, details, raw size (GB), raw label, compressed (GB), package, colour
    ('spikes', '75,708 good units · 4.17 B spikes', RAW_SPIKES, 'spike trains', 6.0, 'spikepack', '#756bb1'),
    ('behaviour', '295,920 trials · wheel, pose', RAW_BEHAVIOUR, 'float32 tables', 2.9, 'ibl-ai-agent', '#31a354'),
    ('LFP', '699 insertions · 940 h', RAW_LF, 'float32 at 250 Hz', LFP_FINE_GB, 'lfpack', '#3182bd'),
]
GREY_SQ = '0.88'
REFERENCES = [(25, 'Blu-ray\nfilm'), (150, 'large\nvideo game'), (1000, 'laptop\ndisk')]


def fmt_size(gb):
    """Human-readable size from GB."""
    return f'{gb / 1000:.2g} TB' if gb >= 1000 else f'{gb:.3g} GB'


def fmt_ratio(r):
    """Ratio rounded to two significant digits, with thousands separators."""
    return f'{float(f"{r:.2g}"):,.0f}×'


def make_figure():
    figure_style()
    fig, ax = plt.subplots(figsize=(120 * MM_TO_INCH, 52 * MM_TO_INCH))
    fig.subplots_adjust(left=0.27, right=0.97, top=0.84, bottom=0.2)
    rows = ROWS + [('total', '459 sessions · 12 labs', sum(r[2] for r in ROWS), '', sum(r[4] for r in ROWS), '', '0.2')]
    y = np.arange(len(rows))[::-1].astype(float)
    y[-1] -= 0.25  # separate the total from the modalities
    for (label, details, raw, raw_label, comp, package, color), yi in zip(rows, y):
        ax.barh(yi, raw, height=0.62, left=0.5, color='0.9', lw=0)
        ax.barh(yi, comp, height=0.62, left=0.5, color=color, lw=0)
        ax.text(raw * 1.15, yi, f'{fmt_size(raw)} {raw_label}'.strip(), va='center', ha='left', fontsize=6,
                color='0.4', bbox=dict(boxstyle='square,pad=0.1', fc='white', lw=0))
        ax.text(0.6, yi, f'{fmt_size(comp)}', va='center', ha='left', fontsize=6, color='w', fontweight='bold')
        ax.text(comp * 1.5, yi, f'{fmt_ratio(raw / comp)} smaller', va='center',
                ha='left', fontsize=5.5, color='0.35', style='italic')
        ax.text(-0.02, yi + 0.1, label + (f' · {package}' if package else ''), transform=ax.get_yaxis_transform(),
                ha='right', va='bottom', fontsize=7, fontweight='bold' if label == 'total' else 'normal')
        ax.text(-0.02, yi - 0.05, details, transform=ax.get_yaxis_transform(), ha='right', va='top', fontsize=5.5,
                color='0.4')
    for x, name in REFERENCES:
        ax.axvline(x, color='0.3', lw=0.5, ls=(0, (2, 2)), zorder=0)
        ax.text(x, y[0] + 0.4, name, ha='center', va='bottom', fontsize=5.5, color='0.3', linespacing=1.1)
    ax.set(xscale='log', xlim=(0.5, 1.5e5), ylim=(y[-1] - 0.5, y[0] + 0.5), yticks=[])
    ax.spines['bottom'].set_bounds(0.5, 1e4)
    ax.set_xticks([1, 10, 100, 1e3, 1e4], ['1 GB', '10 GB', '100 GB', '1 TB', '10 TB'])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('size on disk')
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(FIG_DIR.joinpath(f'{DATE}_bwm_dataset_sizes.{ext}'), dpi=300)
    return fig


def waffle(ax, y0, size, color, nrows=5, cell=1.0, gap=0.18, outline=False):
    """Squares of 1 GB filled column by column from x = 0, ``nrows`` high, the last one at partial width."""
    from matplotlib.patches import Rectangle
    n_full, frac = int(size), size - int(size)
    for k in range(n_full + (frac > 0.05)):
        col, row = divmod(k, nrows)
        w = cell - gap if k < n_full else (cell - gap) * frac
        ax.add_patch(Rectangle((col * cell, y0 - row * cell), w, cell - gap, lw=0.4 if outline else 0,
                               fc='white' if outline else color, ec=color))
    return int(np.ceil(size / nrows)) * cell


def make_waffle_figure(nrows=5):
    """Same content on a linear scale: one square = 1 GB, raw sizes as text."""
    figure_style()
    rows = ROWS + [('total', '459 sessions · 12 labs', sum(r[2] for r in ROWS), '', sum(r[4] for r in ROWS), '',
                    '0.2')]
    refs = [(25, 'Blu-ray film'), (150, 'large video game')]
    fig, ax = plt.subplots(figsize=(120 * MM_TO_INCH, 78 * MM_TO_INCH))
    fig.subplots_adjust(left=0.27, right=0.97, top=0.97, bottom=0.03)
    y, step = 0.0, nrows + 2.2
    for label, details, raw, raw_label, comp, package, color in rows:
        y -= step + (1.2 if label == 'total' else 0)
        width = waffle(ax, y, comp, color, nrows)
        yc = y - (nrows - 1) / 2 + 0.4
        ax.text(width + 0.6, yc, f'{fmt_size(comp)}', va='center', ha='left', fontsize=7, color=color,
                fontweight='bold')
        ax.text(width + 0.6, yc - 1.6, f'raw {fmt_size(raw)} {raw_label}'.strip() + f' · {fmt_ratio(raw / comp)} smaller',
                va='center', ha='left', fontsize=5.5, color='0.4', style='italic')
        ax.text(-0.02, yc + 0.3, label + (f' · {package}' if package else ''), transform=ax.get_yaxis_transform(),
                ha='right', va='bottom', fontsize=7, fontweight='bold' if label == 'total' else 'normal')
        ax.text(-0.02, yc - 0.3, details, transform=ax.get_yaxis_transform(), ha='right', va='top', fontsize=5.5,
                color='0.4')
    y -= nrows + 0.2
    ax.plot([0, 150 / nrows], [y, y], color='0.6', lw=0.5)
    y += nrows - 1.5
    for size, name in refs:
        y -= step
        width = waffle(ax, y, size, '0.55', nrows, outline=True)
        yc = y - (nrows - 1) / 2 + 0.4
        ax.text(width + 0.6, yc, fmt_size(size), va='center', ha='left', fontsize=7, color='0.4')
        ax.text(-0.02, yc, name, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=7,
                color='0.4')
    ax.text(1, y - nrows - 0.8, 'one square = 1 GB', transform=ax.get_yaxis_transform(), ha='right', va='top',
            fontsize=5.5, color='0.4')
    ax.set(xlim=(-0.5, 150 / nrows + 6), ylim=(y - nrows - 2.5, -step + 2), aspect='equal')
    ax.axis('off')
    for ext in ('png', 'pdf'):
        fig.savefig(FIG_DIR.joinpath(f'{DATE}_bwm_dataset_sizes_waffle.{ext}'), dpi=300)
    return fig


def make_raw_waffle_figure(gb_per_square=10, nrows=15, gap_cols=5):
    """
    One linear scale for all: each grid is the raw data (grey squares of ``gb_per_square``), the coloured squares are
    the compressed release, filled column by column from the top left. A partial square is drawn as a smaller square of
    the same area fraction, so that sub-square releases remain visible.
    """
    from matplotlib.patches import Rectangle
    figure_style()
    order = [ROWS[2], ROWS[1], ROWS[0]]  # LFP, behaviour, spikes: the narrow spike grid last, its labels overflow right
    fig, ax = plt.subplots(figsize=(120 * MM_TO_INCH, 30 * MM_TO_INCH))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.04)
    x0, cell, pad = 0.0, 1.0, 0.16
    for label, details, raw, raw_label, comp, package, color in order:
        n_raw, n_comp = raw / gb_per_square, comp / gb_per_square
        for k in range(int(np.ceil(n_raw))):
            col, row = divmod(k, nrows)
            x, y = x0 + col * cell, -row * cell
            ax.add_patch(Rectangle((x, y), cell - pad, cell - pad, lw=0, fc=GREY_SQ))
            fill = np.clip(n_comp - k, 0, 1)
            if fill > 0:
                side = (cell - pad) * np.sqrt(fill)
                ax.add_patch(Rectangle((x, y + cell - pad - side), side, side, lw=0, fc=color))
        ax.text(x0, 5.4, f'{label} · {package}', ha='left', va='bottom', fontsize=7)
        ax.text(x0, 3.2, f'{fmt_size(comp)} · {fmt_ratio(raw / comp)} smaller', ha='left', va='bottom', fontsize=6,
                color=color, fontweight='bold')
        ax.text(x0, 1.2, f'raw: {fmt_size(raw)} {raw_label}', ha='left', va='bottom', fontsize=5.5, color='0.4')
        x_last = x0 + np.ceil(n_raw / nrows) * cell
        x0 = x_last + gap_cols
    total_raw, total_comp = sum(r[2] for r in ROWS), sum(r[4] for r in ROWS)
    ax.text(x_last + 4, -nrows + 1, f'total {fmt_size(total_comp)} of {fmt_size(total_raw)}\n'
            f'({fmt_ratio(total_raw / total_comp)} smaller)\n\none square = {gb_per_square} GB', ha='left',
            va='bottom', fontsize=5.5, color='0.3', linespacing=1.2)
    ax.set(xlim=(-0.5, x_last + 24), ylim=(-nrows - 0.2, 8.5), aspect='equal')
    ax.axis('off')
    for ext in ('png', 'pdf'):
        fig.savefig(FIG_DIR.joinpath(f'{DATE}_bwm_dataset_sizes_waffle_raw.{ext}'), dpi=300)
    return fig


def make_strip_figure(gb_per_cell=5, nrows=4, pad=0.22, width_mm=85):
    """
    Single-column figure: one strip per data type, ``nrows`` high, one square = ``gb_per_cell`` on a single linear
    scale. The strip is the raw data (grey), the coloured squares the compressed release, filled column by column
    from the left. A partial cell is shrunk in both directions to keep its area fraction. Squares stay square: the
    figure height follows from the data extent at ``width_mm``.
    """
    from matplotlib.patches import Rectangle
    figure_style()
    rows = list(ROWS)
    rows.append(('total', '', sum(r[2] for r in rows), '', sum(r[4] for r in rows), '', '0.2'))
    width = np.ceil(rows[-1][2] / gb_per_cell / nrows)  # in cells, one cell = 1 data unit
    gb_per_col = gb_per_cell * nrows  # cells fill column by column: x is proportional to size
    margin = 2.5  # data units each side, for the first and last tick labels
    mm = (width + 2 * margin) / width_mm  # data units per mm
    y0, step = 0.0, nrows + 4.2 * mm
    top = y0 + 9.5 * mm  # room for the reference labels above the first strip
    fig = plt.figure()
    ax = fig.add_axes((0, 0, 1, 1))
    for label, details, raw, raw_label, comp, package, color in rows:
        if label == 'total':
            y0 -= 1.0 * mm
        n_raw, n_comp = raw / gb_per_cell, comp / gb_per_cell
        for k in range(int(np.ceil(n_raw))):
            col, row = divmod(k, nrows)
            x, y = col, y0 - (row + 1)
            side = 1 - pad
            ax.add_patch(Rectangle((x, y), side, side, lw=0, fc=GREY_SQ))
            fill = np.clip(n_comp - k, 0, 1)
            if fill > 0:
                f = side * np.sqrt(fill)
                ax.add_patch(Rectangle((x, y + side - f), f, f, lw=0, fc=color))
        name = ax.text(0, y0 + 0.5 * mm, f'{label} · {package}' if package else label, ha='left', va='bottom',
                       fontsize=7, fontweight='bold' if label == 'total' else 'normal',
                       bbox=dict(boxstyle='square,pad=0.05', fc='white', lw=0))
        ratio = ax.annotate(f'  {fmt_size(comp)} · {fmt_ratio(raw / comp)} smaller', xy=(1, 0), xycoords=name,
                            va='bottom', fontsize=6, color=color, fontweight='bold',
                            bbox=dict(boxstyle='square,pad=0.05', fc='white', lw=0))
        ax.annotate(f'  (raw {fmt_size(raw)} {raw_label})'.replace(' )', ')'), xy=(1, 0), xycoords=ratio,
                    va='bottom', fontsize=5.5, color='0.4', bbox=dict(boxstyle='square,pad=0.05', fc='white', lw=0))
        y0 -= step
    bottom = y0 + step - nrows - 0.8 * mm
    short = {25: 'film', 150: 'video\ngame', 1000: 'laptop\ndisk'}
    for size, _ in REFERENCES:
        x = size / gb_per_col
        ax.plot([x, x], [bottom, top - 0.3 * mm], color='0.3', lw=0.5, ls=(0, (2, 2)), zorder=0)
        ax.text(x + (0.4 * mm if size < 1000 else 0), 4.8 * mm, short[size], ha='left' if size < 1000 else 'center',
                va='bottom', fontsize=5.5, color='0.3', linespacing=1.05)
    ax.text(width, top - 0.3 * mm, f'one square = {gb_per_cell} GB', ha='right', va='top', fontsize=5.5,
            color='0.4')
    ticks = np.arange(0, rows[-1][2] + 1, 500)
    ax.set_xticks(ticks / gb_per_col, [fmt_size(t) if t else '0' for t in ticks])
    ax.set_yticks([])
    for spine in ('left', 'top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_position(('data', bottom))
    ax.spines['bottom'].set_bounds(0, ticks[-1] / gb_per_col)
    ax.tick_params(axis='x', labelsize=6, length=2, pad=1.5)
    ylim = (bottom - 4.2 * mm, top)
    ax.set(xlim=(-margin, width + margin), ylim=ylim, aspect='equal')
    fig.set_size_inches(width_mm * MM_TO_INCH, (ylim[1] - ylim[0]) / mm * MM_TO_INCH)
    for ext in ('png', 'pdf'):
        fig.savefig(FIG_DIR.joinpath(f'{DATE}_bwm_dataset_sizes_strips.{ext}'), dpi=300)
    return fig

if __name__ == '__main__':
    make_figure()
    make_waffle_figure()
    make_raw_waffle_figure()
    make_strip_figure()
