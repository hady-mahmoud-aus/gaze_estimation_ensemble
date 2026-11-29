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
NAME = {'T': 'GLC', 'E': 'Ego4D-GLC'}
SHORT = {'T': 'GLC', 'E': 'Ego4D-GLC'}
CUE = {'S': 'ViNet-S', 'D': 'DINOv2', 'P': 'prior'}
PRETTY = {'T': 'GLC', 'T_tta': 'GLC + flip averaging', 'T+v0_recipe': 'GLC + cues (fixed v0 weights)', 'T_final': 'GLC + cues (main result)',
          'T_final_aug_arm': 'GLC + cues (fusion fitted on augmented maps)', 'E': 'Ego4D-GLC', 'E_tta': 'Ego4D-GLC + flip averaging',
          'E+v0_recipe': 'Ego4D-GLC + cues (fixed v0 weights)', 'E_final': 'Ego4D-GLC + cues (main result)',
          'E_final_aug_arm': 'Ego4D-GLC + cues (fusion fitted on augmented maps)',
          'S_clean_trained': 'ViNet-S, trained clean', 'S_aug_trained': 'ViNet-S, trained with augmentation',
          'D_clean_trained': 'DINOv2 head, trained clean', 'D_aug_trained': 'DINOv2 head, trained with augmentation',
          'T_final_clean_cues': 'GLC + clean-trained cues', 'T_final_aug_cues': 'GLC + augmentation-trained cues',
          'T_bothfit_clean_cues': 'GLC + clean-trained cues, fusion fitted on clean + augmented maps',
          'T_bothfit_aug_cues': 'GLC + augmentation-trained cues, fusion fitted on clean + augmented maps',
          'E_final_clean_cues': 'Ego4D-GLC + clean-trained cues', 'E_final_aug_cues': 'Ego4D-GLC + augmentation-trained cues',
          'E_bothfit_clean_cues': 'Ego4D-GLC + clean-trained cues, fusion fitted on clean + augmented maps',
          'E_bothfit_aug_cues': 'Ego4D-GLC + augmentation-trained cues, fusion fitted on clean + augmented maps',
          'ours: T': 'ours: GLC (reproduced)', 'ours: T_tta': 'ours: GLC + flip averaging', 'ours: T_final': 'ours: GLC + cues (main result)',
          'ours: E': 'ours: Ego4D-GLC', 'ours: E_final': 'ours: Ego4D-GLC + cues (main result)'}
METHOD = {'static': 'static weights', 'logpool': 'log-pool', 'cnn': 'CNN', 'multiscale': 'multiscale CNN',
          'anchored_kl': 'anchored residual (KL)', 'anchored_klf1': 'anchored residual (KL + soft-F1)'}


def pretty(name):
    if name.count(':') == 2 and name.split(':')[0] in SHORT:          # learned-fusion key, e.g. 'T:clean:cnn'
        a, arm, m = name.split(':')
        return f'{SHORT[a]}, {METHOD.get(m, m)}, fitted on {"augmented" if arm == "aug" else "clean"} maps'
    return PRETTY.get(name, name)


def cue_label(subset):
    """'T+S+D' -> '+ ViNet-S + DINOv2'."""
    return '+ ' + ' + '.join(CUE[p] for p in subset.split('+')[1:])


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                         'grid.linewidth': .8, 'axes.axisbelow': True, 'legend.frameon': False, 'savefig.dpi': 300})
    return plt


def data_efficiency(plt, s):
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for a in c.ANCHORS:
        ks = sorted({int(n.split(':')[2][1:]) for n in s['rows'] if n.startswith(f'eff:{a}:')})
        vals = {k: [100 * r['adaptive_f1'] for n, r in s['rows'].items() if n.startswith(f'eff:{a}:k{k}:')] for k in ks}
        mean = [np.mean(vals[k]) for k in ks]
        ax.fill_between(ks, [min(vals[k]) for k in ks], [max(vals[k]) for k in ks], color=COLOR[a], alpha=.15, linewidth=0)
        ax.plot(ks, mean, color=COLOR[a], lw=2, marker='o', ms=6, label=NAME[a])
        base = 100 * s['rows'][a]['adaptive_f1']
        ax.axhline(base, color=COLOR[a], lw=1, ls='--')
        ax.annotate(f'{SHORT[a]} alone {base:.1f}', (ks[-1], base), xytext=(0, -11), textcoords='offset points', color=INK2, fontsize=7, ha='right')
        ax.annotate(f'{mean[-1]:.1f}', (ks[-1], mean[-1]), xytext=(6, 2), textcoords='offset points', color=INK, fontsize=7.5)
    ax.set_xticks([1, 2, 4, 6]); ax.set_xlabel('Fitting subjects')
    ax.set_ylabel('Test F1 (%)')
    ax.legend(loc='center right', fontsize=7); ax.margins(y=.08); fig.tight_layout(); fig.savefig(OUT / 'data_efficiency.png'); plt.close(fig)


def subsets(plt, s):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3))
    for ax, a in zip(axes, c.ANCHORS):
        names = [n for n in s['rows'] if n.startswith(f'subset:{a}+')]
        base = s['rows'][a]['adaptive_f1']
        gains = sorted(((100 * (s['rows'][n]['adaptive_f1'] - base), n.split(':', 1)[1]) for n in names))
        ax.barh(range(len(gains)), [g for g, _ in gains], color=COLOR[a], height=.6)
        ax.set_yticks(range(len(gains))); ax.set_yticklabels([cue_label(n) for _, n in gains], fontsize=7)
        for i, (g, _) in enumerate(gains):   # labels sit right of the bar end or of zero, never over the category names
            ax.annotate(f'{g:+.2f}', (max(g, 0), i), xytext=(3, 0), textcoords='offset points', ha='left', va='center', fontsize=7, color=INK)
        ax.margins(x=.25); ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.axvline(0, color=INK2, lw=1); ax.set_xlabel('F1 gain (pp)')
        ax.set_title(NAME[a], color=INK, fontsize=7.5, loc='left'); ax.grid(axis='y', visible=False)
    fig.tight_layout(); fig.savefig(OUT / 'subset_ablation.png'); plt.close(fig)


def robustness(plt, s, sa=None):
    """F1 drop on degraded test video. With the augmentation study (sa): anchor alone vs clean-trained vs
    augmentation-trained cues (the report's comparison). Without it: the main run's configurations."""
    rob = sa.get('robustness') if sa else None
    if rob:
        suffixes = ['', '_final_clean_cues', '_final_aug_cues']
        label = {'': 'alone', '_final_clean_cues': '+ cues (clean-trained)', '_final_aug_cues': '+ cues (aug-trained)'}
    else:
        rob = s.get('robustness')
        if not rob:
            return
        suffixes = None
        label = {'': 'alone', '_tta': '+ flip averaging', '+v0_recipe': '+ cues (hand-set weights)', '_final': '+ cues',
                 '_final_aug_arm': '+ cues (fitted on augmented maps)'}
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.0 if suffixes else 4.2))   # one column, panels stacked
    for ax, a in zip(axes, c.ANCHORS):
        if suffixes:
            names = [a + k for k in suffixes if a + k in rob]                # bottom to top: alone, clean cues, aug cues
        else:
            names = [n for n in rob if n == a or n.startswith(a + '_') or n.startswith(a + '+')]
        drops = [rob[n]['drop_pp'] for n in names]
        ax.barh(range(len(names)), drops, color=COLOR[a], height=.6)
        ax.set_yticks(range(len(names))); ax.set_yticklabels([label.get(n[len(a):], n) for n in names], fontsize=7)
        for i, d in enumerate(drops):
            ax.annotate(f'{d:.2f}', (max(d, 0), i), xytext=(3, 0), textcoords='offset points', va='center', fontsize=7, color=INK)
        ax.margins(x=.25); ax.xaxis.set_major_locator(plt.MaxNLocator(5)); ax.axvline(0, color=INK2, lw=1)
        ax.set_xlabel('F1 drop (pp)'); ax.set_title(NAME[a], color=INK, fontsize=7.5, loc='left')
        ax.grid(axis='y', visible=False)
    fig.tight_layout(); fig.savefig(OUT / 'robustness.png'); plt.close(fig)


def cost(plt, s, dep):
    """One column: test F1 vs GPU time per clip (weight sizes are in the deployment table)."""
    if not dep:
        return
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    display = {'T': 'GLC', 'T_final': 'GLC + cues', 'E_final': 'Ego4D-GLC + cues'}
    for key, e in dep['configs'].items():
        name, fmt = key.split(':'); a = 'E' if name.startswith('E') else 'T'
        f1 = 100 * s['rows'][name]['adaptive_f1'] + (e.get('subset_delta_fixed_pp', 0.) if fmt == 'fp16' else 0.)
        ax.scatter([e['model_ms_mean']], [f1], s=36, color=COLOR[a] if fmt == 'fp16' else 'white', edgecolor=COLOR[a], linewidth=1.5, zorder=3)
        if fmt == 'fp16':
            off = (0, -11) if name == 'T' else (0, 6)
            ax.annotate(display[name], (e['model_ms_mean'], f1), xytext=off, textcoords='offset points', fontsize=7, color=INK, ha='center')
    ax.margins(x=.12, y=.2); ax.set_xlabel('GPU time per clip (ms)'); ax.set_ylabel('Test F1 (%)')
    fig.tight_layout(pad=.3); fig.savefig(OUT / 'f1_vs_cost.png'); plt.close(fig)


def _video_frame(ds, clip, pos):
    sample = ds[clip]
    return sample['frames'][sample['scored'][pos]].permute(1, 2, 0).numpy()


def _overlay(ax, img, m):
    """Frame with the map drawn only where it is high (alpha follows the map), so the scene stays visible."""
    from matplotlib import cm
    up = torch.nn.functional.interpolate(m[None, None].float(), (256, 256), mode='bilinear', align_corners=False)[0, 0].numpy()
    norm = up / max(float(up.max()), 1e-12); rgba = cm.inferno(norm); rgba[..., 3] = np.clip(norm, 0, 1) ** 1.5 * .9
    ax.imshow(img); ax.imshow(rgba)


def qualitative(plt, lock, n_each=2, frame_fn=None):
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
        cols = (('frame', None), (SHORT[a], base), ('ViNet-S', comp['S']), ('DINOv2', comp['D']), ('fused', fin))
        fig, axes = plt.subplots(len(picks), len(cols), figsize=(0.7 * len(cols), 0.72 * len(picks)), squeeze=False)
        for r, k in enumerate(picks):
            img = frame_fn(int(data.flat[k] // 8), int(data.flat[k] % 8)); xy = data.xy[k].numpy() * 256
            for col, (title, maps) in enumerate(cols):
                ax = axes[r, col]
                if maps is None:
                    ax.imshow(img)
                else:
                    _overlay(ax, img, maps[k])
                ax.plot(*xy, marker='+', ms=6, mew=1.3, color='#00b894'); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if r == 0:
                    ax.set_title(title, fontsize=6.5, color=INK, pad=2)
            axes[r, 0].set_ylabel(f'{100 * gain[k]:+.0f} pp', fontsize=6.5, color=INK2, labelpad=2)
        fig.tight_layout(pad=.3, w_pad=.15, h_pad=.25); fig.savefig(OUT / f'qualitative_{a}.png', dpi=300); plt.close(fig)
        chosen[a] = [(int(k), float(gain[k])) for k in picks]
    return chosen


def training_curves(plt, s):
    """One column: ViNet-S training loss and F1 on the fitting subjects per epoch."""
    hist = c.read(c.ROOT / 's_finetune' / 'history.json'); choice = c.read(c.S_CHOICE)
    refit = c.read(c.ROOT / 's_refit' / 'complete.json') if (c.ROOT / 's_refit' / 'complete.json').is_file() else None
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9))
    ep = [h['epoch'] for h in hist]
    ax = axes[0]
    ax.plot(ep, [h['train_kl'] for h in hist], color=INK, lw=1.5, marker='o', ms=4, label='26 subjects')
    if refit:
        ax.plot([h['epoch'] for h in refit['history']], [h['train_kl'] for h in refit['history']], color=INK2, lw=1.5, ls='--',
                marker='s', ms=4, label='32 subjects')
    ax.set_xticks(ep); ax.set_xlabel('Epoch'); ax.set_ylabel('Training KL'); ax.legend(fontsize=6.5)
    ax = axes[1]
    f1 = [100 * h['b_subset']['adaptive_f1'] for h in hist]
    ax.plot(ep, f1, color=INK, lw=1.5, marker='o', ms=4)
    for v, ls in (('stretched', ':'), ('letterbox', '--')):
        y = 100 * choice['scores'][v]['adaptive_f1']; ax.axhline(y, color=INK2, lw=1, ls=ls)
        ax.annotate(f'frozen, {"stretched" if v == "stretched" else "letterboxed"}', (ep[-1], y),
                    xytext=(0, -9) if v == 'stretched' else (0, 3), textcoords='offset points', fontsize=6, color=INK2, ha='right')
    ax.set_xticks(ep); ax.set_xlabel('Epoch'); ax.set_ylabel('F1 (%)')
    fig.tight_layout(pad=.3, w_pad=.8); fig.savefig(OUT / 'training_and_accuracy_curves.png'); plt.close(fig)


def augmentation(plt, sa):
    """Augmentation study: cue models trained with vs without augmentation; fusion fitted on clean vs clean+aug."""
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.4))
    ax = axes[0]; names = ('S', 'D'); x = np.arange(2)
    for k, (suffix, fill) in enumerate((('clean_trained', 'white'), ('aug_trained', INK))):
        vals = [100 * sa['rows'][f'{n}_{suffix}']['adaptive_f1'] for n in names]
        ax.bar(x + (k - .5) * .36, vals, width=.34, color=fill, edgecolor=INK, linewidth=1.5, label='trained clean' if k == 0 else 'trained with augmentation')
        for xi, v in zip(x + (k - .5) * .36, vals):
            ax.annotate(f'{v:.1f}', (xi, v), xytext=(0, 3), textcoords='offset points', ha='center', fontsize=7, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(['ViNet-S', 'DINOv2 head']); ax.set_ylabel('Test F1 (%)')
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45); ax.legend(fontsize=7, loc='upper left', ncol=1)
    ax.set_title('Cue models alone', color=INK, fontsize=7.5, loc='left'); ax.grid(axis='x', visible=False)
    for ax, a in zip(axes[1:], c.ANCHORS):   # dot plot: differences are small, so a non-zero axis is used (bars would mislead)
        order = [a, f'{a}_final_clean_cues', f'{a}_final_aug_cues'] + [f'{a}_bothfit_{k}_cues' for k in ('clean', 'aug') if f'{a}_bothfit_{k}_cues' in sa['rows']]
        labels = {a: f'{SHORT[a]} alone', f'{a}_final_clean_cues': '+ clean-trained cues', f'{a}_final_aug_cues': '+ aug-trained cues',
                  f'{a}_bothfit_clean_cues': '+ clean-trained cues*', f'{a}_bothfit_aug_cues': '+ aug-trained cues*'}
        vals = [100 * sa['rows'][n]['adaptive_f1'] for n in order][::-1]; order = order[::-1]
        ax.hlines(range(len(order)), min(vals), vals, color=GRID, lw=1.5)
        ax.scatter(vals, range(len(order)), s=64, zorder=3, color=[INK2 if n == a else COLOR[a] for n in order])
        for i, v in enumerate(vals):
            ax.annotate(f'{v:.2f}', (v, i), xytext=(7, 0), textcoords='offset points', va='center', fontsize=7, color=INK)
        ax.set_yticks(range(len(order))); ax.set_yticklabels([labels[n] for n in order], fontsize=7); ax.grid(axis='y', visible=False)
        span = max(vals) - min(vals); ax.set_xlim(min(vals) - .1 * span - .05, max(vals) + .35 * span + .1)
        ax.set_xlabel('Test F1 (%)'); ax.set_title(f'{SHORT[a]} ensembles' + (' (transfer)' if a == 'E' else ''), color=INK, fontsize=7.5, loc='left')
    fig.text(.99, .01, '* fusion weights fitted on clean + augmented maps', ha='right', fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(OUT / 'augmentation_study.png'); plt.close(fig)


def extra_round(plt, sx, se):
    """Post-hoc extra round: how the fitting data changes the gain (slice vs test-CV), extra cues, gating, Ego4D fine-tune.
    Every value uses a threshold chosen without the frames being scored. Filled = fitted on the 6 held-out training subjects, hollow = test-CV."""
    r, ref, e = sx['rows'], sx['reference'], (se or {}).get('rows', {})
    panels = {'T': [('GLC alone', r['T alone (B threshold)'], 'slice', True),
                    ('+ cues', ref['T_final (locked, fixed threshold)'], 'slice', False),
                    ('+ cues (test-CV)', r['T cues [test-CV]'], 'cv', False),
                    ('+ cues + Ego4D-GLC (test-CV)', r['T cues+E [test-CV]'], 'cv', False),
                    ('+ cues, gated (test-CV)', r['T cues+E, gated [test-CV]'], 'cv', False)],
              'E': [('Ego4D-GLC alone', r['E alone (B threshold)'], 'slice', True),
                    ('+ cues', ref['E_final (locked, fixed threshold)'], 'slice', False),
                    ('+ cues, wider range', r['E wide grid + sharpness [B-fit]'], 'slice', False),
                    ('+ cues, wider range (test-CV)', r['E wide grid + sharpness [test-CV]'], 'cv', False)]}
    if e:
        panels['E'] += [('fine-tuned, alone (test-CV)', e['fine-tuned Ego4D alone'], 'cv', True),
                        ('fine-tuned + cues (test-CV)', e['fine-tuned Ego4D + cues'], 'cv', False)]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6))
    for ax, (a, items) in zip(axes, panels.items()):
        items = items[::-1]; ys = range(len(items)); vals = [v for _, v, _, _ in items]
        base = items[-1][1]
        ax.axvline(base, color=INK2, lw=1, ls=':')
        for y, (label, v, fit, alone) in zip(ys, items):
            col = INK2 if alone else COLOR[a]
            ax.scatter([v], [y], s=70, zorder=3, color=col if fit == 'slice' else 'white', edgecolor=col, linewidth=2)
            ax.annotate(f'{v:.2f}', (v, y), xytext=(8, 0), textcoords='offset points', va='center', fontsize=7, color=INK)
        if a == 'T':
            ax.axvline(44.8, color=INK2, lw=1, ls='--'); ax.annotate('published\nGLC 44.8', (44.8, 1.5), xytext=(4, 0),
                                                                  textcoords='offset points', fontsize=7, color=INK2, va='center')
        ax.set_yticks(list(ys)); ax.set_yticklabels([lab for lab, _, _, _ in items], fontsize=7); ax.grid(axis='y', visible=False)
        lo, hi = min(vals + ([44.8] if a == 'T' else [])), max(vals); span = hi - lo
        ax.set_xlim(lo - .08 * span, hi + .18 * span); ax.set_xlabel('Test F1 (%)')
        ax.set_title(NAME[a], color=INK, fontsize=7.5, loc='left')
    fig.tight_layout(); fig.savefig(OUT / 'extra_round.png'); plt.close(fig)


def method_overview(plt):
    """Diagram: how a prediction is made (top) and how data is used (bottom)."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(13, 6.2)); ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis('off')

    def box(x, y, w, h, text, fc='#f4f4f4', ec=INK2, bold=False, fs=8.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12', fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=INK, fontweight='bold' if bold else 'normal', wrap=True)

    def arrow(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='->', color=INK2, lw=1.2))
    ax.text(.1, 6.0, 'How a gaze map is predicted', fontsize=11, color=INK, fontweight='bold', va='top')
    box(.2, 3.85, 1.9, 1.3, 'Video clip\n(8 scored frames,\n256×256 crop)')
    rows = [(4.75, 'Anchor gaze model\nGLC (EGTEA) or Ego4D-GLC', '#dbe9fa', '#257de0'),
            (4.05, 'ViNet-S video saliency\n(fine-tuned, undistorted input)', '#f4f4f4', INK2),
            (3.35, 'DINOv2 features + small head\n(semantic cue)', '#f4f4f4', INK2),
            (2.65, 'Prior: where people\nusually look (from training data)', '#f4f4f4', INK2)]
    for y, text, fc, ec in rows:
        box(3.0, y, 3.0, .6, text, fc=fc, ec=ec)
        if y > 2.7:
            arrow(2.1, 4.5, 3.0, y + .3)
        arrow(6.0, y + .3, 7.0, 4.05)
    box(7.0, 3.35, 3.0, 1.4, 'Weighted fusion\nanchor × exp(Σ wᵢ · log-evidenceᵢ)\n+ flip averaging\n(weights fitted on 6 subjects)', fc='#eeeeee', ec=INK, bold=False)
    arrow(10.0, 4.05, 10.8, 4.05)
    box(10.8, 3.55, 2.0, 1.0, 'Gaze map\n64×64, scored by F1', fc='#dbe9fa', ec='#257de0')
    ax.text(.1, 2.25, 'How the data is used (official EGTEA Gaze+ split)', fontsize=11, color=INK, fontweight='bold', va='top')
    box(.2, .3, 2.2, 1.5, '32 training subjects\n(8,299 clips)\n\nreleased GLC was trained\non all of them')
    box(3.0, 1.05, 2.9, .75, '26 subjects: train the cue models\n(ViNet-S, DINOv2 head, prior)')
    box(3.0, .2, 2.9, .75, '6 fitting subjects: choose cue\nversions, weights and thresholds')
    arrow(2.4, 1.05, 3.0, 1.42); arrow(2.4, 1.05, 3.0, .58)
    box(6.6, .55, 2.6, .95, 'Fix all choices, then\nretrain every cue model\non all 32 subjects')
    arrow(5.9, 1.42, 6.6, 1.02); arrow(5.9, .58, 6.6, 1.02)
    box(9.9, .55, 2.9, .95, 'Official test set\n(2,021 clips, 26 subjects)\nscored once', fc='#dbe9fa', ec='#257de0')
    arrow(9.2, 1.02, 9.9, 1.02)
    fig.savefig(OUT / 'method_overview.png', bbox_inches='tight'); plt.close(fig)


def train_test_gap(plt, s, sx):
    """One column: anchor F1 on the 6 fitting subjects vs the test set. GLC was trained on the fitting subjects' clips;
    Ego4D-GLC never saw EGTEA. (The official split separates clips, not people.)"""
    mem = s['memorization']
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    for a in c.ANCHORS:
        y0, y1 = 100 * mem[a]['B_clean'], 100 * mem[a]['test_clean']
        ax.plot([0, 1], [y0, y1], color=COLOR[a], lw=2, marker='o', ms=5)
        ax.annotate(f'{y0:.1f}', (0, y0), xytext=(-6, 0), textcoords='offset points', ha='right', va='center', fontsize=7, color=INK)
        ax.annotate(f'{y1:.1f}  {SHORT[a]}', (1, y1), xytext=(6, 0), textcoords='offset points', va='center', fontsize=7, color=INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['6 fitting subjects', 'test set'])
    ax.set_xlim(-.35, 1.75); ax.set_ylabel('F1 (%)'); ax.grid(axis='x', visible=False)
    fig.tight_layout(pad=.3); fig.savefig(OUT / 'train_test_gap.png'); plt.close(fig)


def learned_vs_simple(plt, s):
    """Simple weighted fusion (main result) vs six learned fusion networks (mean ± SD over 3 seeds, clean fitting maps)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5))
    for ax, a in zip(axes, c.ANCHORS):
        items = [(f'{SHORT[a]} alone', 100 * s['rows'][a]['adaptive_f1'], 0., 'alone'),
                 ('weighted fusion (ours)', 100 * s['rows'][f'{a}_final']['adaptive_f1'], 0., 'simple')]
        for m, label in METHOD.items():
            v = s['learned_summary'][f'{a}:clean:{m}']; items.append((label, 100 * v['mean'], 100 * v['sd'], 'learned'))
        items.sort(key=lambda t: t[1])
        for y, (label, v, sd, kind) in enumerate(items):
            col = INK2 if kind == 'alone' else COLOR[a]
            if kind == 'learned':
                ax.errorbar(v, y, xerr=sd, fmt='o', ms=7, color='white', mec=col, mew=2, ecolor=col, elinewidth=1.5, capsize=3, zorder=3)
            else:
                ax.scatter([v], [y], s=70, color=col, zorder=3)
            ax.annotate(f'{v:.1f}', (v + sd, y), xytext=(7, 0), textcoords='offset points', va='center', fontsize=7, color=INK)
        ax.axvline(items[[k for k, t in enumerate(items) if t[3] == 'alone'][0]][1], color=INK2, lw=1, ls=':')
        ax.set_yticks(range(len(items))); ax.set_yticklabels([t[0] for t in items], fontsize=7); ax.grid(axis='y', visible=False)
        ax.set_xlabel('Test F1 (%)'); ax.set_title(NAME[a], color=INK, fontsize=7.5, loc='left'); ax.margins(x=.12)
    fig.tight_layout(); fig.savefig(OUT / 'learned_vs_simple.png'); plt.close(fig)


def _weights(text):
    import ast, re
    m = re.search(r'\{.*\}', text); w = ast.literal_eval(m.group(0)) if m else {}
    return [float(w.get(k, 0.)) for k in ('S', 'D', 'P')]


def fusion_weights(plt, sx):
    """Cue weights chosen when fitting on the 6 held-out training subjects vs in each of the 5 test-CV folds."""
    ch = sx.get('chosen', {})
    keys = {'T': ('T cues [B-fit]', 'T cues [test-CV]'), 'E': ('E wide grid + sharpness [B-fit]', 'E wide grid + sharpness [test-CV]')}
    if not all(k in ch for pair in keys.values() for k in pair):
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.2)); x = np.arange(3)
    for ax, a in zip(axes, c.ANCHORS):
        slice_w = _weights(ch[keys[a][0]]); folds = np.array([_weights(f[0]) for f in ch[keys[a][1]]])
        ax.bar(x - .2, slice_w, width=.36, color=COLOR[a], label='fitted on 6 subjects')
        ax.bar(x + .2, folds.mean(0), width=.36, color='white', edgecolor=COLOR[a], linewidth=2, label='test-CV (dots = folds)')
        for j in range(3):
            ax.scatter(np.full(len(folds), x[j] + .2) + np.linspace(-.1, .1, len(folds)), folds[:, j], s=14, color=INK, zorder=3)
        for xi, v in zip(x - .2, slice_w):
            ax.annotate(f'{v:g}', (xi, v), xytext=(0, 3), textcoords='offset points', ha='center', fontsize=7, color=INK)
        ax.set_xticks(x); ax.set_xticklabels(['ViNet-S', 'DINOv2', 'prior']); ax.set_ylabel('Cue weight'); ax.grid(axis='x', visible=False)
        ax.set_ylim(0, max(folds.max(), max(slice_w)) * 1.35 + 1e-6); ax.set_title(NAME[a], color=INK, fontsize=7.5, loc='left')
        ax.legend(fontsize=7, loc='upper right')
    fig.tight_layout(); fig.savefig(OUT / 'fusion_weights.png'); plt.close(fig)


def aug_table(sa):
    lines = ['', '## Augmentation study (test)', '', '| Configuration | Adaptive F1 % | Fixed F1 % |', '|---|---:|---:|']
    for n, r in sa['rows'].items():
        lines.append(f'| {pretty(n)} | {100 * r["adaptive_f1"]:.3f} | {100 * r["fixed_f1"]:.3f} |')
    lines += ['', '| Comparison | Δ F1 (pp) | 95% CI | Holm p |', '|---|---:|---|---:|']
    for x in sa['comparisons']:
        lines.append(f'| {pretty(x["candidate"])} vs {pretty(x["comparator"])} | {x["delta_pp"]:+.3f} | [{x["ci95_pp"][0]:+.3f}, {x["ci95_pp"][1]:+.3f}] | {x["p_holm"]:.4f} |')
    if sa.get('robustness'):
        lines += ['', '| Robustness (degraded test) | clean F1 % | degraded F1 % | drop pp |', '|---|---:|---:|---:|']
        for n, r in sa['robustness'].items():
            lines.append(f'| {pretty(n)} | {100 * r["clean_f1"]:.3f} | {100 * r["aug_f1"]:.3f} | {r["drop_pp"]:+.3f} |')
    with (OUT / 'results_tables.md').open('a', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def table(s, dep):
    lines = ['| Method | F1 % | Precision % | Recall % | Note |', '|---|---:|---:|---:|---|']
    for r in s['literature']:
        p = f'{r["precision"]:.2f}' if 'precision' in r else ''; rc = f'{r["recall"]:.2f}' if 'recall' in r else ''
        lines.append(f'| {pretty(r["method"])} | {r["f1"]:.2f} | {p} | {rc} | {r["note"]} |')
    lines += ['', '| Comparison | Δ F1 (pp) | 95% CI | Holm p |', '|---|---:|---|---:|']
    for x in s['comparisons']:
        lines.append(f'| {pretty(x["candidate"])} vs {pretty(x["comparator"])} | {x["delta_pp"]:+.3f} | [{x["ci95_pp"][0]:+.3f}, {x["ci95_pp"][1]:+.3f}] | {x["p_holm"]:.4f} |')
    lines += ['', '| Learned fusion (test F1 %, mean ± SD over 3 seeds) | value |', '|---|---:|']
    for k, v in s['learned_summary'].items():
        lines.append(f'| {pretty(k)} | {100 * v["mean"]:.3f} ± {100 * v["sd"]:.3f} |')
    if dep:
        lines += ['', '| Deployment config | files MiB | params M | peak alloc MiB | device MiB | GPU ms/clip | E2E ms/clip |', '|---|---:|---:|---:|---:|---:|---:|']
        names = {'T': 'GLC alone', 'T_final': 'GLC + cues', 'E_final': 'Ego4D-GLC + cues'}
        for k, e in dep['configs'].items():
            cfg, fmt = k.split(':'); label = f'{names.get(cfg, cfg)} ({"FP32 weights + AMP" if fmt == "amp" else "FP16 weights"})'
            lines.append(f'| {label} | {e["total_file_mib"]:.1f} | {e["parameters"] / 1e6:.1f} | {e["peak_allocated_mib"]:.0f} | {e["device_used_peak_mib"]:.0f} | {e["model_ms_mean"]:.0f} | {e["e2e_ms_mean"]:.0f} |')
    (OUT / 'results_tables.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    s = c.read(c.ROOT / 'summary.json'); lock = c.read(c.LOCK)
    dep = c.read(c.ROOT / 'deploy' / 'deploy.json') if (c.ROOT / 'deploy' / 'deploy.json').is_file() else None
    OUT.mkdir(parents=True, exist_ok=True); plt = _plt()
    sa = c.read(c.ROOT / 'summary_aug.json') if (c.ROOT / 'summary_aug.json').is_file() else None
    data_efficiency(plt, s); subsets(plt, s); robustness(plt, s, sa); cost(plt, s, dep); table(s, dep); training_curves(plt, s)
    if sa:
        augmentation(plt, sa); aug_table(sa)
    method_overview(plt); learned_vs_simple(plt, s)
    if (c.ROOT / 'extra' / 'summary_extra.json').is_file():
        se = c.read(c.ROOT / 'extra' / 'summary_eft.json') if (c.ROOT / 'extra' / 'summary_eft.json').is_file() else None
        sx = c.read(c.ROOT / 'extra' / 'summary_extra.json')
        extra_round(plt, sx, se); train_test_gap(plt, s, sx); fusion_weights(plt, sx)
    qualitative(plt, lock)
    print(f'PASS: figures and tables in {OUT}', flush=True)


if __name__ == '__main__':
    main()
