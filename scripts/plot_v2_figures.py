"""Generate the 5 vector PDF figures for the V2 report.
All figures use embedded Times New Roman vector text (pdf.fonttype=42) and a unified academic palette.
"""
import argparse
import json
import re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd


PALETTE = {
    'cmrpatt': '#B82E2E',
    'patt2': '#1B5E91',
    'lcpatt2': '#D4820A',
    'sasrec': '#117A65',
    'caser': '#6C3483',
    'gru4rec': '#566573',
}

LABELS = {
    'cmrpatt': 'CMR-PAtt (Ours)',
    'patt2': 'PAtt$_2$',
    'lcpatt2': 'LC-PAtt$_2$',
    'sasrec': 'SASRec',
    'caser': 'Caser',
    'gru4rec': 'GRU4Rec',
}

MARKERS = {
    'cmrpatt': 'D',
    'patt2': 'o',
    'lcpatt2': 'v',
    'sasrec': 's',
    'caser': 'P',
    'gru4rec': '^',
}


def setup_rc():
    plt.rcParams.update({
        'font.family': 'Times New Roman',
        'mathtext.fontset': 'stix',
        'font.size': 9.5,
        'axes.titlesize': 10.5,
        'axes.labelsize': 9.5,
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5,
        'legend.fontsize': 8.3,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'savefig.dpi': 300,
    })


def draw_box(ax, x, y, w, h, text, fc='#F8F9FA', ec='#2C3E50', lw=1.1, fontsize=8.4, bold=False, tc='#1A252F'):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle='round,pad=0.012,rounding_size=0.02',
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha='center', va='center', fontsize=fontsize,
        fontweight='bold' if bold else 'normal', color=tc, linespacing=1.22,
    )


def draw_arrow(ax, x1, y1, x2, y2, color='#34495E', lw=1.15, style='-|>', rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=10,
        linewidth=lw, color=color,
        connectionstyle=f'arc3,rad={rad}',
    )
    ax.add_patch(arr)


def make_fig1_architecture(out_dir: Path):
    fig, ax = plt.subplots(figsize=(7.4, 3.65))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis('off')

    # Top lane: Vanilla PAtt2
    ax.text(0.01, 0.94, '(a) Vanilla PAtt$_2$: Unnormalized Pairwise Exponential Gate & Long-Sequence Dilution',
            fontsize=9.6, fontweight='bold', color='#1B5E91', va='center')
    draw_box(ax, 0.01, 0.72, 0.17, 0.16, 'Forward Pos\n$\\mathbf{e}_{v_t} + \\mathbf{p}_t$', fc='#EBF5FB', ec='#1B5E91')
    draw_box(ax, 0.22, 0.72, 0.17, 0.16, 'Single Sampler\n$\\mathbf{S}=\\mathbf{M}\\mathbf{W}_S,\\; \\mathbf{L}$', fc='#EBF5FB', ec='#1B5E91')
    draw_box(ax, 0.43, 0.72, 0.18, 0.16, '2-DPP Minors Only\n$p^{(2)}_{rt} \\propto L_{rr}L_{tt}-L_{rt}^2$', fc='#EBF5FB', ec='#1B5E91')
    draw_box(ax, 0.65, 0.72, 0.16, 0.16, 'Raw Gate\n$D_{rt}=e^{-\\lambda p^{(2)}_{rt}}$', fc='#FDEDEC', ec='#B03A2E')
    draw_box(ax, 0.84, 0.72, 0.15, 0.16, 'Unbounded Sum\n$\\|\\mathbf{DM}\\|_2/\\|\\mathbf{M}\\|_2 \\to 19\\times$', fc='#FADBD8', ec='#922B21', bold=True, tc='#78281F')
    for x1, x2 in [(0.18, 0.22), (0.39, 0.43), (0.61, 0.65), (0.81, 0.84)]:
        draw_arrow(ax, x1, 0.80, x2, 0.80, color='#1B5E91')

    # Divider
    ax.plot([0.01, 0.99], [0.64, 0.64], ls='--', lw=0.8, color='#BDC3C7')

    # Bottom lane: Proposed CMR-PAtt
    ax.text(0.01, 0.57, '(b) Proposed CMR-PAtt: Contracted Multi-Order Dependency & Variance-Stabilized Recency Gate',
            fontsize=9.6, fontweight='bold', color='#B82E2E', va='center')

    draw_box(ax, 0.01, 0.22, 0.16, 0.24, 'Target-Relative\nInput $\\mathbf{M}$\n$\\mathbf{e}_{v_t} + \\mathbf{p}_{n-t+1}$\nLN + Dropout',
             fc='#FEF9E7', ec='#B7950B', fontsize=8.0)
    draw_box(ax, 0.20, 0.22, 0.15, 0.24, 'Trace-Normalized\nSampler Kernel\n$\\mathbf{S}=\\mathbf{M}\\mathbf{W}_S$\n$\\mathbf{L}=\\mathbf{S}\\mathbf{S}^\\top/\\mathrm{tr}$',
             fc='#FDEDEC', ec='#B82E2E', fontsize=8.0)

    # Dual + Contracted Triple branches
    draw_box(ax, 0.39, 0.36, 0.21, 0.14, '2-DPP Pairwise Minor\n$M^{(2)}_{rt} = L_{rr}L_{tt} - L_{rt}^2$',
             fc='#Fdedec', ec='#B82E2E', fontsize=7.9)
    draw_box(ax, 0.39, 0.16, 0.21, 0.16, 'Exact 3-DPP Contraction\n$\\mathbf{G}=\\mathbf{L}^2 \\Rightarrow M^{(3)}_{rt}$ in $O(T^3)$\n(Zero Sampling Noise)',
             fc='#FADBD8', ec='#B82E2E', fontsize=7.7, bold=True, tc='#78281F')

    draw_box(ax, 0.64, 0.20, 0.17, 0.28, 'Stabilized Gate $\\tilde{\\mathbf{D}}$\n$\\tilde{p}=(1\\!-\\!\\alpha)p^{(2)}+\\alpha p^{(3)}$\n$e^{-\\lambda_n \\tilde{p}_{rt} - \\gamma(r-t)}$\n$\\ell_2$ Row Norm + LN',
             fc='#E8F8F5', ec='#117A65', fontsize=7.7)

    draw_box(ax, 0.84, 0.20, 0.15, 0.28, 'FFN, DualPool $\\mathbf{u}$\n& Debiased CL\n$(1\\!-\\!\\beta)\\mathbf{h}_n + \\beta\\bar{\\mathbf{h}}$\nSeen-Mask + LogQ',
             fc='#EBF5FB', ec='#1B5E91', fontsize=7.5, bold=True)

    draw_arrow(ax, 0.17, 0.34, 0.20, 0.34, color='#B82E2E')
    draw_arrow(ax, 0.35, 0.38, 0.39, 0.43, color='#B82E2E')
    draw_arrow(ax, 0.35, 0.30, 0.39, 0.24, color='#B82E2E')
    draw_arrow(ax, 0.60, 0.43, 0.64, 0.37, color='#117A65')
    draw_arrow(ax, 0.60, 0.24, 0.64, 0.31, color='#117A65')
    draw_arrow(ax, 0.81, 0.34, 0.84, 0.34, color='#1B5E91')

    # Value-free skip arrow from input M directly to gated residual aggregation (D_tilde M + M)
    draw_arrow(ax, 0.09, 0.22, 0.725, 0.20, color='#566573', lw=1.0, rad=0.20)
    ax.text(0.41, 0.04, 'Value-free direct aggregation & residual $\\tilde{\\mathbf{D}}\\mathbf{M} + \\mathbf{M}$ (preserves item embedding dot-product space)',
            ha='center', va='center', fontsize=8.0, color='#34495E', style='italic')

    fig.tight_layout(pad=0.3)
    for ext in ['pdf', 'png']:
        fig.savefig(out_dir / f'fig1_architecture.{ext}', bbox_inches='tight')
    plt.close(fig)


def parse_dev_curve(log_path: Path):
    epochs, vals = [], []
    for line in log_path.read_text(encoding='utf-8', errors='ignore').splitlines():
        m = re.search(r'Epoch\s+(\d+).*?NDCG@20:([0-9.]+)', line)
        if m:
            epochs.append(int(m.group(1)))
            vals.append(float(m.group(2)))
    return epochs, vals


def make_data_figures(root: Path, out_dir: Path):
    v2_dir = root / 'analysis/v2'
    summary = pd.read_csv(v2_dir / 'summary_metrics.csv')
    groups = pd.read_csv(v2_dir / 'group_summary.csv')
    mech = json.loads((v2_dir / 'mechanism_diagnostics.json').read_text(encoding='utf-8'))

    # --- Figure 2: Attention Mechanism Diagnostics (Ratio Curve + Dual Heatmaps) ---
    fig = plt.figure(figsize=(7.4, 2.85))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.34)

    ax0 = fig.add_subplot(gs[0, 0])
    curve = pd.DataFrame(mech['curve'])
    ax0.plot(curve['length'], curve['patt2_ratio_mean'], color=PALETTE['patt2'], marker='o',
             markersize=3.2, lw=1.5, label='PAtt$_2$ ($\\|\\mathbf{DM}\\|_2 / \\|\\mathbf{M}\\|_2$)')
    ax0.plot(curve['length'], curve['cmrpatt_ratio_mean'], color=PALETTE['cmrpatt'], marker='D',
             markersize=3.2, lw=1.6, label='CMR-PAtt ($\\|\\tilde{\\mathbf{D}}\\mathbf{M}\\|_2 / \\|\\mathbf{M}\\|_2$)')
    ax0.axhline(1.0, ls='--', lw=0.85, color='#7F8C8D', label='Unit residual scale')
    ax0.set_xlabel('Effective sequence length $n$')
    ax0.set_ylabel('Context-to-residual norm ratio')
    ax0.set_title('(a) Scale Drift vs. Stabilization', loc='left', fontweight='bold')
    ax0.grid(axis='y', alpha=0.22)
    ax0.legend(frameon=False, loc='upper left', fontsize=7.8)

    hm = mech['heatmap_sample']
    mat_p = np.array(hm['patt2_matrix'])
    mat_c = np.array(hm['cmrpatt_matrix'])
    mask_upper = np.triu(np.ones_like(mat_p, dtype=bool), k=1)

    for idx_panel, (mat, title_txt, cmap_name) in enumerate([
        (mat_p, '(b) PAtt$_2$ Causal Weights', 'Blues'),
        (mat_c, '(c) CMR-PAtt Causal Weights', 'Reds'),
    ]):
        axh = fig.add_subplot(gs[0, idx_panel + 1])
        disp = np.ma.masked_where(mask_upper, mat)
        im = axh.imshow(disp, cmap=cmap_name, vmin=0.0, vmax=1.0, aspect='equal', origin='upper')
        axh.set_title(title_txt, loc='left', fontweight='bold', fontsize=9.8)
        axh.set_xlabel('Historical position $t$')
        if idx_panel == 0:
            axh.set_ylabel('Query position $r$')
        axh.set_xticks([0, 4, 9, 14, 19], ['1', '5', '10', '15', '20'])
        axh.set_yticks([0, 4, 9, 14, 19], ['1', '5', '10', '15', '20'])
        cb = fig.colorbar(im, ax=axh, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=7.5)

    for ext in ['pdf', 'png']:
        fig.savefig(out_dir / f'fig2_mechanism_diagnostics.{ext}', bbox_inches='tight')
    plt.close(fig)

    # --- Figure 3: Validation Convergence (top) & Component Ablations (bottom) ---
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.15), gridspec_kw={'height_ratios': [1.0, 1.05]})
    for col, (ds_short, ds_title) in enumerate([('grocery', 'Grocery'), ('ml1m', 'MovieLens-1M')]):
        ax = axes[0, col]
        for m_key in ['cmrpatt', 'patt2', 'lcpatt2', 'sasrec', 'caser', 'gru4rec']:
            ep, val = parse_dev_curve(root / f'runs/final_{ds_short}_{m_key}_s14/train.log')
            lw = 1.8 if m_key == 'cmrpatt' else 1.15
            ls = '-' if m_key in ('cmrpatt', 'patt2', 'sasrec') else '--'
            ax.plot(ep, val, label=LABELS[m_key], color=PALETTE[m_key], lw=lw, ls=ls, alpha=0.92)
        ax.set_title(f'({"a" if col == 0 else "b"}) {ds_title}: Validation Trajectory', loc='left', fontweight='bold')
        ax.set_xlabel('Training epoch')
        ax.set_ylabel('Validation NDCG@20')
        ax.grid(axis='y', alpha=0.22)
        if col == 0:
            ax.legend(frameon=False, ncol=2, loc='lower right', fontsize=7.6)

    abl_order = [
        ('cmrpatt', 'CMR-PAtt (Full)'),
        ('cmrpatt_no3dpp', 'w/o 3-DPP Contraction'),
        ('cmrpatt_norelpool', 'w/o RelPos & DualPool'),
        ('cmrpatt_novarrec', 'w/o $\\ell_2$-Norm & Recency'),
        ('cmrpatt_bpronly', 'w/o Debiased CL (BPR)'),
        ('patt2', 'Base PAtt$_2$'),
    ]
    abl_colors = ['#B82E2E', '#D96B43', '#E09F3E', '#7F8C8D', '#5D6D7E', '#1B5E91']
    for col, (ds_short, ds_title) in enumerate([('grocery', 'Grocery'), ('ml1m', 'MovieLens-1M')]):
        ax = axes[1, col]
        sub = summary[(summary.dataset == ds_short) & (summary.metric == 'NDCG@20')].set_index('model')
        y_pos = np.arange(len(abl_order))[::-1]
        means = [sub.loc[k, 'mean'] for k, _ in abl_order]
        stds = [sub.loc[k, 'sample_std'] for k, _ in abl_order]
        bars = ax.barh(y_pos, means, xerr=stds, height=0.56, color=abl_colors, alpha=0.88, capsize=2.5, edgecolor='none')
        pts_all = {}
        right_edges = []
        for idx_y, (k, _) in enumerate(abl_order):
            pts = [sub.loc[k, f'seed{s}'] for s in [14, 42, 2026]]
            pts_all[k] = pts
            ax.scatter(pts, np.full(3, y_pos[idx_y]) + np.array([-0.11, 0.0, 0.11]),
                       color='#1C2833', s=10, zorder=4)
            right_edges.append(max(means[idx_y] + stds[idx_y], max(pts)))
        lo_x = min(means) - max(max(stds) * 2.2, 0.011)
        span_x = max(right_edges) - lo_x
        hi_x = max(right_edges) + span_x * 0.25
        ax.set_xlim(lo_x, hi_x)
        for idx_b, (bar, m_val, r_edge) in enumerate(zip(bars, means, right_edges)):
            ax.text(r_edge + span_x * 0.025, bar.get_y() + bar.get_height() / 2,
                    f'{m_val:.4f}', va='center', ha='left', fontsize=8.0,
                    fontweight='bold' if idx_b == 0 else 'normal')
        ax.set_yticks(y_pos, [lbl for _, lbl in abl_order] if col == 0 else [''] * len(abl_order))
        ax.set_xlabel('Test NDCG@20 (mean $\\pm$ SD, 3 seeds)')
        ax.set_title(f'({"c" if col == 0 else "d"}) {ds_title}: Component Ablation', loc='left', fontweight='bold')
        ax.grid(axis='x', alpha=0.22)
        ax.set_axisbelow(True)

    fig.tight_layout(pad=0.8)
    for ext in ['pdf', 'png']:
        fig.savefig(out_dir / f'fig3_convergence_and_ablation.{ext}', bbox_inches='tight')
    plt.close(fig)

    # --- Figure 4: History-Length Stratification & Evaluation Weighting ---
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.05))
    bin_order = ['1-5', '6-10', '11-20', '21-30']
    g_gro = groups[groups.dataset == 'grocery']
    counts_g = [int(g_gro[(g_gro.model == 'cmrpatt') & (g_gro.group == b)]['n'].iloc[0]) for b in bin_order]
    for m_key in ['cmrpatt', 'patt2', 'lcpatt2', 'sasrec', 'caser', 'gru4rec']:
        part = g_gro[g_gro.model == m_key].set_index('group').loc[bin_order]
        axes[0].errorbar(
            np.arange(4), part['mean'], yerr=part['sample_std'],
            label=LABELS[m_key], color=PALETTE[m_key], marker=MARKERS[m_key],
            lw=1.7 if m_key == 'cmrpatt' else 1.15, markersize=4.5, capsize=2.2,
        )
    axes[0].set_xticks(range(4), [f'{b}\n($n$={c:,})' for b, c in zip(bin_order, counts_g)], fontsize=8.2)
    axes[0].set_xlabel('Effective history length group')
    axes[0].set_ylabel('Test NDCG@20')
    axes[0].set_title('(a) Grocery: Length-Stratified Performance', loc='left', fontweight='bold')
    axes[0].grid(axis='y', alpha=0.22)
    axes[0].legend(frameon=False, ncol=2, loc='upper left', fontsize=7.6)

    m_order = ['cmrpatt', 'patt2', 'lcpatt2', 'sasrec', 'caser', 'gru4rec']
    x = np.arange(len(m_order))
    micro = summary[(summary.dataset == 'ml1m') & (summary.metric == 'NDCG@20')].set_index('model').loc[m_order]
    macro = groups[(groups.dataset == 'ml1m') & (groups.group == 'user-macro')].set_index('model').loc[m_order]
    w_bar = 0.35
    axes[1].bar(x - w_bar / 2, micro['mean'], yerr=micro['sample_std'], width=w_bar,
                color='#1B5E91', alpha=0.88, capsize=2.2, label='Per-interaction micro avg.')
    axes[1].bar(x + w_bar / 2, macro['mean'], yerr=macro['sample_std'], width=w_bar,
                color='#B82E2E', alpha=0.85, capsize=2.2, label='Per-user macro avg.')
    axes[1].set_xticks(x, ['CMR-\nPAtt', 'PAtt$_2$', 'LC-\nPAtt$_2$', 'SASRec', 'Caser', 'GRU4Rec'], fontsize=8.0)
    axes[1].set_ylim(0.34, 0.515)
    axes[1].set_ylabel('Test NDCG@20')
    axes[1].set_title('(b) MovieLens-1M: Aggregation Sensitivity', loc='left', fontweight='bold')
    axes[1].grid(axis='y', alpha=0.22)
    axes[1].set_axisbelow(True)
    axes[1].legend(frameon=False, loc='upper right', fontsize=8.0)

    fig.tight_layout(pad=0.8)
    for ext in ['pdf', 'png']:
        fig.savefig(out_dir / f'fig4_stratified_analysis.{ext}', bbox_inches='tight')
    plt.close(fig)

    # --- Figure 5: Accuracy vs. Diversity Trade-off Across Both Datasets ---
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.05))
    annot_cfg = {
        0: {
            'cmrpatt': (-4, -14, 'center'),
            'patt2': (6, 2, 'left'),
            'lcpatt2': (-5, 6, 'right'),
            'sasrec': (6, -3, 'left'),
            'gru4rec': (6, 5, 'left'),
            'caser': (6, 4, 'left'),
        },
        1: {
            'cmrpatt': (6, 3, 'left'),
            'lcpatt2': (-6, 6, 'right'),
            'patt2': (6, 4, 'left'),
            'sasrec': (7, 2, 'left'),
            'gru4rec': (6, -11, 'left'),
            'caser': (-7, 5, 'right'),
        },
    }
    for col, (ds_short, ds_title) in enumerate([('grocery', 'Grocery'), ('ml1m', 'MovieLens-1M')]):
        ax = axes[col]
        sub = summary[summary.dataset == ds_short].pivot(index='model', columns='metric', values='mean')
        sub_sd = summary[summary.dataset == ds_short].pivot(index='model', columns='metric', values='sample_std')
        for m_key in ['cmrpatt', 'patt2', 'lcpatt2', 'sasrec', 'caser', 'gru4rec']:
            xv = sub.loc[m_key, 'ILD_Jaccard_unique@20']
            yv = sub.loc[m_key, 'NDCG@20']
            xsd = sub_sd.loc[m_key, 'ILD_Jaccard_unique@20']
            ysd = sub_sd.loc[m_key, 'NDCG@20']
            ax.errorbar(
                xv, yv, xerr=xsd, yerr=ysd,
                fmt=MARKERS[m_key], color=PALETTE[m_key],
                markersize=7.0 if m_key == 'cmrpatt' else 5.8,
                capsize=2.5, lw=1.1, label=LABELS[m_key],
            )
            ox, oy, ha_align = annot_cfg[col][m_key]
            ax.annotate(
                LABELS[m_key].replace(' (Ours)', '*'),
                (xv, yv), xytext=(ox, oy),
                textcoords='offset points', ha=ha_align, fontsize=7.8,
                fontweight='bold' if m_key == 'cmrpatt' else 'normal',
                color=PALETTE[m_key],
            )
        if col == 0:
            ax.set_xlim(0.0758, 0.0938)
            ax.set_ylim(0.276, 0.412)
        else:
            ax.set_xlim(0.7845, 0.8130)
            ax.set_ylim(0.441, 0.499)
        ax.set_xlabel('Intra-List Jaccard Distance (ILD@20)')
        ax.set_ylabel('Accuracy (Test NDCG@20)')
        ax.set_title(f'({"a" if col == 0 else "b"}) {ds_title}: Accuracy vs. Diversity', loc='left', fontweight='bold')
        ax.grid(True, alpha=0.22)
        if col == 0:
            ax.legend(frameon=False, loc='upper left', fontsize=7.5)

    fig.tight_layout(pad=0.8)
    for ext in ['pdf', 'png']:
        fig.savefig(out_dir / f'fig5_accuracy_diversity.{ext}', bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arch-only', action='store_true')
    args = parser.parse_args()
    setup_rc()
    args.output.mkdir(parents=True, exist_ok=True)
    make_fig1_architecture(args.output)
    if not args.arch_only:
        make_data_figures(args.root.resolve(), args.output)
    print('V2_FIGURES_GENERATED', args.output)


if __name__ == '__main__':
    main()
