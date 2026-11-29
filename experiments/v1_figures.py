"""v1 figures and tables from results/v1/summary.json (+ deploy.json, lock.json, test caches).
Run from root after score-test (and deploy): python -m experiments.v1_figures
Writes PNGs and a Markdown results table to results/v1/figures/. No new scoring decisions.
Palette: reference categorical slots 1-2 (blue = GLC EGTEA anchor T, orange = GLC Ego4D anchor E).
"""
import numpy as np
import torch

from experiments import v1_common as c

OUT = c.ROOT / 'figures'
COLOR = {'T': '#257de0', 'E': '#f47230'}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
NAME = {'T': 'GLC (EGTEA-trained)', 'E': 'GLC (Ego4D-trained, transfer)'}


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                         'grid.linewidth': .8, 'axes.axisbelow': True, 'legend.frameon': False, 'savefig.dpi': 200})
    return plt


def data_efficiency(plt, s):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for a in c.ANCHORS:
        ks = sorted({int(n.split(':')[2][1:]) for n in s['rows'] if n.startswith(f'eff:{a}:')})
        vals = {k: [100 * r['adaptive_f1'] for n, r in s['rows'].items() if n.startswith(f'eff:{a}:k{k}:')] for k in ks}
        mean = [np.mean(vals[k]) for k in ks]
        ax.fill_between(ks, [min(vals[k]) for k in ks], [max(vals[k]) for k in ks], color=COLOR[a], alpha=.15, linewidth=0)
        ax.plot(ks, mean, color=COLOR[a], lw=2, marker='o', ms=6, label=NAME[a])
        base = 100 * s['rows'][a]['adaptive_f1']
        ax.axhline(base, color=COLOR[a], lw=1, ls='--')
        ax.annotate(f'{a} alone {base:.1f}', (ks[-1], base), xytext=(0, -11), textcoords='offset points', color=INK2, fontsize=8, ha='right')
        ax.annotate(f'{mean[-1]:.1f}', (ks[-1], mean[-1]), xytext=(6, 2), textcoords='offset points', color=INK, fontsize=9)
    ax.set_xticks([1, 2, 4, 6]); ax.set_xlabel('Training subjects used to fit the fusion (slice B)')
    ax.set_ylabel('Test F1 (%)'); ax.set_title('Fitting-data efficiency (band: range over subject subsets)', color=INK, fontsize=10, loc='left')
    ax.legend(loc='center right', fontsize=8); ax.margins(y=.08); fig.tight_layout(); fig.savefig(OUT / 'data_efficiency.png'); plt.close(fig)


def subsets(plt, s):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, a in zip(axes, c.ANCHORS):
        names = [n for n in s['rows'] if n.startswith(f'subset:{a}+')]
        base = s['rows'][a]['adaptive_f1']
        gains = sorted(((100 * (s['rows'][n]['adaptive_f1'] - base), n.split(':', 1)[1]) for n in names))
        ax.barh(range(len(gains)), [g for g, _ in gains], color=COLOR[a], height=.6)
        ax.set_yticks(range(len(gains))); ax.set_yticklabels([n for _, n in gains], fontsize=8)
        for i, (g, _) in enumerate(gains):   # labels sit right of the bar end or of zero, never over the category names
            ax.annotate(f'{g:+.2f}', (max(g, 0), i), xytext=(3, 0), textcoords='offset points', ha='left', va='center', fontsize=8, color=INK)
        ax.margins(x=.25); ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.axvline(0, color=INK2, lw=1); ax.set_xlabel(f'Test F1 gain over {a} alone (pp)')
        ax.set_title(NAME[a], color=INK, fontsize=10, loc='left'); ax.grid(axis='y', visible=False)
    fig.suptitle('Which cues matter (weights refit on slice B for each subset)', x=.01, ha='left', color=INK, fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / 'subset_ablation.png'); plt.close(fig)


def robustness(plt, s):
    if not s.get('robustness'):
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    label = {'': 'alone', '_tta': '+ flip averaging', '+v0_recipe': '+ cues, v0 weights', '_final': 'ensemble (locked)',
             '_final_aug_arm': 'ensemble, fusion fit on aug. maps'}
    for ax, a in zip(axes, c.ANCHORS):
        names = [n for n in s['robustness'] if n == a or n.startswith(a + '_') or n.startswith(a + '+')]
        drops = [s['robustness'][n]['drop_pp'] for n in names]
        ax.barh(range(len(names)), drops, color=COLOR[a], height=.6)
        ax.set_yticks(range(len(names))); ax.set_yticklabels([f'{a} {label.get(n[len(a):], n)}' for n in names], fontsize=8)
        for i, d in enumerate(drops):
            ax.annotate(f'{d:.2f}', (max(d, 0), i), xytext=(3, 0), textcoords='offset points', va='center', fontsize=8, color=INK)
        ax.margins(x=.25); ax.xaxis.set_major_locator(plt.MaxNLocator(5)); ax.axvline(0, color=INK2, lw=1)
        ax.set_xlabel('F1 drop on degraded video (pp)'); ax.set_title(NAME[a], color=INK, fontsize=10, loc='left')
        ax.grid(axis='y', visible=False)
    fig.suptitle('Robustness: F1 lost when test video is degraded (lower is more robust)', x=.01, ha='left', color=INK, fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / 'robustness.png'); plt.close(fig)


def cost(plt, s, dep):
    if not dep:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    display = {'T': 'GLC alone', 'T_final': 'GLC ensemble', 'E_final': 'Ego4D-GLC ensemble'}
    for key, e in dep['configs'].items():
        name, fmt = key.split(':'); a = 'E' if name.startswith('E') else 'T'
        f1 = 100 * s['rows'][name]['adaptive_f1'] + (e.get('subset_delta_fixed_pp', 0.) if fmt == 'fp16' else 0.)
        for k, (ax, x) in enumerate(zip(axes, (e['model_ms_mean'], e['total_file_mib']))):
            ax.scatter([x], [f1], s=60, color=COLOR[a] if fmt == 'fp16' else 'white', edgecolor=COLOR[a], linewidth=2, zorder=3)
            if fmt == 'fp16' or k == 1:      # AMP and FP16 overlap in time, so label the pair once there
                off = (6, -13) if name == 'T' else (6, 5)    # GLC alone sits just below the ensemble: label it underneath
                ax.annotate(display[name] if k == 0 else fmt.upper(), (x, f1), xytext=off, textcoords='offset points', fontsize=8, color=INK)
    for ax in axes:
        ax.margins(x=.15, y=.12)
    axes[0].set_xlabel('GPU time per clip, 8 frames (ms)'); axes[1].set_xlabel('Serialized weights (MiB)'); axes[0].set_ylabel('Test F1 (%)')
    fig.suptitle('Accuracy vs deployment cost (hollow = FP32 weights + AMP, filled = FP16 weights)', x=.01, ha='left', color=INK, fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / 'f1_vs_cost.png'); plt.close(fig)


def _video_frame(ds, clip, pos):
    sample = ds[clip]
    return sample['frames'][sample['scored'][pos]].permute(1, 2, 0).numpy()


def _overlay(ax, img, m):
    """Frame with the map drawn only where it is high (alpha follows the map), so the scene stays visible."""
    from matplotlib import cm
    up = torch.nn.functional.interpolate(m[None, None].float(), (256, 256), mode='bilinear', align_corners=False)[0, 0].numpy()
    norm = up / max(float(up.max()), 1e-12); rgba = cm.inferno(norm); rgba[..., 3] = np.clip(norm, 0, 1) ** 1.5 * .9
    ax.imshow(img); ax.imshow(rgba)


def qualitative(plt, lock, n_each=4, frame_fn=None):
    """Per anchor: largest per-frame F1 gains and losses of the locked ensemble vs the anchor alone, one frame per clip.
    Columns: frame + true gaze, anchor alone, ViNet-S, DINOv2 head, ensemble."""
    from experiments import v1_fusion as fu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = fu.SetData('test_clean'); P, _ = c.p_map_for('test')
    if frame_fn is None:
        from datasets.egtea_v1 import EGTEAProtocol
        ds = EGTEAProtocol(c.split_rows('test')); frame_fn = lambda clip, pos: _video_frame(ds, clip, pos)
    chosen = {}
    for a in c.ANCHORS:
        comp = data.components(a, P); alone, final = lock['anchor_alone'][a], lock['final'][a]
        base, fin = fu.spec_maps(alone, comp, device), fu.spec_maps(final, comp, device)

        def frame_f1(maps, spec):
            pr = fu.frame_pr(maps, data, device)[0]; j = fu.th_index(spec['threshold'])
            return (2 * pr[:, j, 0] * pr[:, j, 1] / (pr[:, j, 0] + pr[:, j, 1] + c.EPS)).numpy()
        gain = frame_f1(fin, final) - frame_f1(base, alone); order = np.argsort(gain)
        picks, seen = [], set()
        for candidates, keep in ((order[::-1], lambda g: g > 0), (order, lambda g: g < 0)):   # largest gains, then largest losses
            taken = 0
            for k in candidates:
                clip = int(data.flat[k] // 8)
                if clip in seen or not keep(gain[k]):
                    continue
                picks.append(int(k)); seen.add(clip); taken += 1
                if taken == n_each:
                    break
        cols = (('frame + true gaze', None), (f'{a} alone', base), ('ViNet-S cue', comp['S']), ('DINOv2 cue', comp['D']), ('ensemble', fin))
        fig, axes = plt.subplots(len(picks), len(cols), figsize=(2.1 * len(cols), 2.15 * len(picks)), squeeze=False)
        for r, k in enumerate(picks):
            img = frame_fn(int(data.flat[k] // 8), int(data.flat[k] % 8)); xy = data.xy[k].numpy() * 256
            for col, (title, maps) in enumerate(cols):
                ax = axes[r, col]
                if maps is None:
                    ax.imshow(img)
                else:
                    _overlay(ax, img, maps[k])
                ax.plot(*xy, marker='+', ms=13, mew=2.5, color='#00b894'); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                if r == 0:
                    ax.set_title(title, fontsize=9, color=INK)
            axes[r, 0].set_ylabel(f'{"gain" if gain[k] > 0 else "loss"} {100 * gain[k]:+.0f} pp', fontsize=8, color=INK2)
        fig.suptitle(f'{NAME[a]}: largest per-frame F1 gains (top) and losses (bottom); + = true gaze', x=.01, ha='left', color=INK, fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, .985)); fig.savefig(OUT / f'qualitative_{a}.png', dpi=130); plt.close(fig)
        chosen[a] = [(int(k), float(gain[k])) for k in picks]
    return chosen


def training_curves(plt, s):
    """Training and accuracy curves: S fine-tune loss, S slice F1 per epoch, test F1 vs threshold."""
    hist = c.read(c.ROOT / 's_finetune' / 'history.json'); choice = c.read(c.S_CHOICE)
    refit = c.read(c.ROOT / 's_refit' / 'complete.json') if (c.ROOT / 's_refit' / 'complete.json').is_file() else None
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    ep = [h['epoch'] for h in hist]
    ax = axes[0]
    ax.plot(ep, [h['train_kl'] for h in hist], color=INK, lw=2, marker='o', ms=6, label='26 subjects (part A)')
    if refit:
        ax.plot([h['epoch'] for h in refit['history']], [h['train_kl'] for h in refit['history']], color=INK2, lw=2, ls='--',
                marker='s', ms=6, label='all 32 subjects (refit)')
    ax.set_xticks(ep); ax.set_xlabel('Epoch'); ax.set_ylabel('Training KL'); ax.legend(fontsize=8)
    ax.set_title('ViNet-S fine-tuning loss', color=INK, fontsize=10, loc='left')
    ax = axes[1]
    f1 = [100 * h['b_subset']['adaptive_f1'] for h in hist]
    ax.plot(ep, f1, color=INK, lw=2, marker='o', ms=6, label='fine-tuned (letterbox)')
    for v, ls in (('stretched', ':'), ('letterbox', '--')):
        y = 100 * choice['scores'][v]['adaptive_f1']; ax.axhline(y, color=INK2, lw=1, ls=ls)
        ax.annotate(f'frozen {v} {y:.1f}', (ep[0], y), xytext=(0, 3), textcoords='offset points', fontsize=8, color=INK2)
    ax.annotate(f'{f1[-1]:.1f}', (ep[-1], f1[-1]), xytext=(6, 0), textcoords='offset points', fontsize=9, color=INK, va='center')
    ax.set_xticks(ep); ax.set_xlabel('Epoch'); ax.set_ylabel('Slice-B F1 (%)')
    ax.set_title('ViNet-S accuracy on held-out slice B', color=INK, fontsize=10, loc='left')
    ax = axes[2]; ts = c.thresholds()
    for a in c.ANCHORS:
        ax.plot(ts, [100 * v for v in s['rows'][a]['curve']], color=COLOR[a], lw=2, ls='--', label=f'{a} alone')
        ax.plot(ts, [100 * v for v in s['rows'][f'{a}_final']['curve']], color=COLOR[a], lw=2, label=f'{a} ensemble')
    ax.set_xlabel('Threshold on min-max scaled map'); ax.set_ylabel('Test F1 (%)'); ax.legend(fontsize=8, ncol=2, loc='best')
    ax.set_title('Test F1 vs decision threshold', color=INK, fontsize=10, loc='left')
    fig.tight_layout(); fig.savefig(OUT / 'training_and_accuracy_curves.png'); plt.close(fig)


def augmentation(plt, sa):
    """Augmentation study: cue models trained with vs without augmentation; fusion fitted on clean vs clean+aug."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    ax = axes[0]; names = ('S', 'D'); x = np.arange(2)
    for k, (suffix, fill) in enumerate((('clean_trained', 'white'), ('aug_trained', INK))):
        vals = [100 * sa['rows'][f'{n}_{suffix}']['adaptive_f1'] for n in names]
        ax.bar(x + (k - .5) * .36, vals, width=.34, color=fill, edgecolor=INK, linewidth=1.5, label='trained clean' if k == 0 else 'trained with augmentation')
        for xi, v in zip(x + (k - .5) * .36, vals):
            ax.annotate(f'{v:.1f}', (xi, v), xytext=(0, 3), textcoords='offset points', ha='center', fontsize=8, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(['ViNet-S', 'DINOv2 head']); ax.set_ylabel('Test F1 (%)')
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45); ax.legend(fontsize=8, loc='upper left', ncol=1)
    ax.set_title('Cue models alone', color=INK, fontsize=10, loc='left'); ax.grid(axis='x', visible=False)
    for ax, a in zip(axes[1:], c.ANCHORS):   # dot plot: differences are small, so a non-zero axis is used (bars would mislead)
        order = [a, f'{a}_final_clean_cues', f'{a}_final_aug_cues'] + [f'{a}_bothfit_{k}_cues' for k in ('clean', 'aug') if f'{a}_bothfit_{k}_cues' in sa['rows']]
        labels = {a: f'{a} alone', f'{a}_final_clean_cues': 'clean-trained cues', f'{a}_final_aug_cues': 'aug-trained cues',
                  f'{a}_bothfit_clean_cues': 'clean cues, fit clean+aug', f'{a}_bothfit_aug_cues': 'aug cues, fit clean+aug'}
        vals = [100 * sa['rows'][n]['adaptive_f1'] for n in order][::-1]; order = order[::-1]
        ax.hlines(range(len(order)), min(vals), vals, color=GRID, lw=1.5)
        ax.scatter(vals, range(len(order)), s=64, zorder=3, color=[INK2 if n == a else COLOR[a] for n in order])
        for i, v in enumerate(vals):
            ax.annotate(f'{v:.2f}', (v, i), xytext=(7, 0), textcoords='offset points', va='center', fontsize=8, color=INK)
        ax.set_yticks(range(len(order))); ax.set_yticklabels([labels[n] for n in order], fontsize=8); ax.grid(axis='y', visible=False)
        span = max(vals) - min(vals); ax.set_xlim(min(vals) - .1 * span - .05, max(vals) + .35 * span + .1)
        ax.set_xlabel('Test F1 (%)'); ax.set_title(f'{a} ensembles' + (' (transfer)' if a == 'E' else ''), color=INK, fontsize=10, loc='left')
    fig.tight_layout(); fig.savefig(OUT / 'augmentation_study.png'); plt.close(fig)


def aug_table(sa):
    lines = ['', '## Augmentation study (test)', '', '| Configuration | Adaptive F1 % | Fixed F1 % |', '|---|---:|---:|']
    for n, r in sa['rows'].items():
        lines.append(f'| {n} | {100 * r["adaptive_f1"]:.3f} | {100 * r["fixed_f1"]:.3f} |')
    lines += ['', '| Comparison | Δ F1 (pp) | 95% CI | Holm p |', '|---|---:|---|---:|']
    for x in sa['comparisons']:
        lines.append(f'| {x["candidate"]} vs {x["comparator"]} | {x["delta_pp"]:+.3f} | [{x["ci95_pp"][0]:+.3f}, {x["ci95_pp"][1]:+.3f}] | {x["p_holm"]:.4f} |')
    if sa.get('robustness'):
        lines += ['', '| Robustness (degraded test) | clean F1 % | degraded F1 % | drop pp |', '|---|---:|---:|---:|']
        for n, r in sa['robustness'].items():
            lines.append(f'| {n} | {100 * r["clean_f1"]:.3f} | {100 * r["aug_f1"]:.3f} | {r["drop_pp"]:+.3f} |')
    with (OUT / 'results_tables.md').open('a', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def table(s, dep):
    lines = ['| Method | F1 % | Precision % | Recall % | Note |', '|---|---:|---:|---:|---|']
    for r in s['literature']:
        p = f'{r["precision"]:.2f}' if 'precision' in r else ''; rc = f'{r["recall"]:.2f}' if 'recall' in r else ''
        lines.append(f'| {r["method"]} | {r["f1"]:.2f} | {p} | {rc} | {r["note"]} |')
    lines += ['', '| Comparison | Δ F1 (pp) | 95% CI | Holm p |', '|---|---:|---|---:|']
    for x in s['comparisons']:
        lines.append(f'| {x["candidate"]} vs {x["comparator"]} | {x["delta_pp"]:+.3f} | [{x["ci95_pp"][0]:+.3f}, {x["ci95_pp"][1]:+.3f}] | {x["p_holm"]:.4f} |')
    lines += ['', '| Learned fusion (test F1 %, mean ± SD over 3 seeds) | value |', '|---|---:|']
    for k, v in s['learned_summary'].items():
        lines.append(f'| {k} | {100 * v["mean"]:.3f} ± {100 * v["sd"]:.3f} |')
    if dep:
        lines += ['', '| Deployment config | files MiB | params M | peak alloc MiB | device MiB | GPU ms/clip | E2E ms/clip |', '|---|---:|---:|---:|---:|---:|---:|']
        for k, e in dep['configs'].items():
            lines.append(f'| {k} | {e["total_file_mib"]:.1f} | {e["parameters"] / 1e6:.1f} | {e["peak_allocated_mib"]:.0f} | {e["device_used_peak_mib"]:.0f} | {e["model_ms_mean"]:.0f} | {e["e2e_ms_mean"]:.0f} |')
    (OUT / 'results_tables.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    s = c.read(c.ROOT / 'summary.json'); lock = c.read(c.LOCK)
    dep = c.read(c.ROOT / 'deploy' / 'deploy.json') if (c.ROOT / 'deploy' / 'deploy.json').is_file() else None
    OUT.mkdir(parents=True, exist_ok=True); plt = _plt()
    data_efficiency(plt, s); subsets(plt, s); robustness(plt, s); cost(plt, s, dep); table(s, dep); training_curves(plt, s)
    if (c.ROOT / 'summary_aug.json').is_file():
        sa = c.read(c.ROOT / 'summary_aug.json'); augmentation(plt, sa); aug_table(sa)
    qualitative(plt, lock)
    print(f'PASS: figures and tables in {OUT}', flush=True)


if __name__ == '__main__':
    main()
