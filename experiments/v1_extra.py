"""v1 extra round (post-hoc, 2026-11-29). Uses cached maps only; the locked v1 result stays the headline.
Tries: (1) GLC + Ego4D-GLC combined (E as an extra cue on the GLC anchor), (2) confidence-gated fusion
(separate weights for frames where the anchor's peak is low vs high), (3) a wider Ego4D grid with a fitted
anchor sharpness. Each is fitted (a) on slice B as before and (b) by 5-fold subject cross-validation on test
(fit on 4/5 of the test subjects, score the held-out 1/5, rotate; thresholds chosen on the training folds too).
Run from root: python -m experiments.v1_extra   (GPU recommended; about 10 min)   |   --self-test
"""
import argparse
import time

import numpy as np
import torch

from experiments import v1_common as c

OUT = c.ROOT / 'extra'
T_GRID = dict(S=(0., .1, .2, .3, .45, .6, .8, 1., 1.3), D=(0., .05, .1, .2, .3, .45, .6), P=(0., .05, .1, .2, .3, .45),
              E=(0., .1, .2, .3, .5, .8))
E_GRID = dict(S=(0., .2, .45, .8, 1.3, 1.8, 2.5), D=(0., .1, .3, .6, .9, 1.2), P=(0., .1, .2, .3, .45, .6), G=(.6, .8, 1.))
FOLDS, BINS = 5, 2


def configs(anchor, cue='E'):
    """anchor 'T': GLC + cues + one extra GLC-family cue (`cue`: 'E' original Ego4D model, 'Eft' fine-tuned one);
    anchor 'E' or 'Eft': that model + cues, wide grid and fitted sharpness (gamma)."""
    out = []
    for at in (False, True):
        for st in (False, True):
            if anchor == 'T':
                for s in T_GRID['S']:
                    if st and not s:
                        continue
                    for d in T_GRID['D']:
                        for p in T_GRID['P']:
                            for e in T_GRID['E']:
                                out.append(dict(anchor='T', cue=cue, anchor_tta=at, s_tta=st, gamma=1., w=dict(S=s, D=d, P=p, E=e)))
            else:
                for s in E_GRID['S']:
                    if st and not s:
                        continue
                    for d in E_GRID['D']:
                        for p in E_GRID['P']:
                            for g in E_GRID['G']:
                                out.append(dict(anchor=anchor, cue=cue, anchor_tta=at, s_tta=st, gamma=g, w=dict(S=s, D=d, P=p, E=0.)))
    return out


def is_alone(cfg):
    return not cfg['anchor_tta'] and cfg['gamma'] == 1. and not any(cfg['w'].values())


def prepare(data, P, device, eft=None):
    """Anchor maps and clipped log-evidence terms on the device; label-free confidence bins (anchor peak vs median).
    eft = (maps, flipped maps) of the fine-tuned Ego4D model on the same frames, or None."""
    m = data.maps; g = lambda k: m[k].to(device)
    A = {'T': g('T'), 'Ttta': c.tta(g('T'), g('Tf')), 'E': g('E'), 'Etta': c.tta(g('E'), g('Ef'))}
    L = {'S': c.log_ratio(g('S')), 'Stta': c.log_ratio(c.tta(g('S'), g('Sf'))), 'D': c.log_ratio(g('D')),
         'P': c.log_ratio(P.to(device))[None], 'E': c.log_ratio(A['Etta'])}
    if eft is not None:
        A['Eft'] = eft[0].to(device); A['Efttta'] = c.tta(A['Eft'], eft[1].to(device)); L['Eft'] = c.log_ratio(A['Efttta'])
    bins = {}
    for a in [k for k in A if not k.endswith('tta')]:
        peak = A[a].amax((-2, -1)); bins[a] = (peak > peak.median()).long().cpu()
    return A, L, bins


def fused(cfg, A, L):
    a = A[cfg['anchor'] + ('tta' if cfg['anchor_tta'] else '')]
    z = None
    for k, w in cfg['w'].items():
        if w:
            term = w * L[('Stta' if cfg['s_tta'] else 'S') if k == 'S' else (cfg.get('cue', 'E') if k == 'E' else k)]
            z = term if z is None else z + term
    logp = cfg['gamma'] * a.clamp_min(1e-30).log() + (0 if z is None else z)
    return torch.softmax(logp.flatten(1), 1).view_as(a)     # normalise anchor^gamma * exp(sum w * log-evidence)


def all_sums(cfgs, data, A, L, bins, device):
    """Per-config precision/recall sums per (subject, bin): [C, S*BINS, 11, 2] float64 on CPU."""
    S = len(data.subject_names); idx = (data.subj * BINS + bins).to(device); gt = data.gt.to(device)
    out = np.zeros((len(cfgs), S * BINS, 11, 2)); t0 = time.time()
    for k, cfg in enumerate(cfgs):
        pr = c.pr_frames(fused(cfg, A, L), gt)
        out[k] = torch.zeros(S * BINS, 11, 2, dtype=torch.float64, device=device).index_add_(0, idx, pr).cpu().numpy()
        if (k + 1) % 1000 == 0 or k + 1 == len(cfgs):
            print(f'  {data.name}/{cfgs[0]["anchor"]}: {k + 1}/{len(cfgs)} configs ({time.time() - t0:.0f}s)', flush=True)
    counts = np.bincount((data.subj * BINS + bins).numpy(), minlength=S * BINS).astype(np.float64)
    return out, counts


def f1(m):
    return 2 * m[..., 0] * m[..., 1] / (m[..., 0] + m[..., 1] + c.EPS)


def choose(sums, counts, groups, mask):
    """Best (config, threshold) by pooled F1 over the given (subject, bin) groups, among configs in mask."""
    g = list(groups); n = counts[g].sum()
    curves = f1(sums[:, g].sum(1) / max(n, 1.))            # [C, 11]
    curves[~mask] = -1
    k, j = np.unravel_index(int(np.argmax(curves)), curves.shape)
    return int(k), int(j)


def subject_pr(sums, counts, k, j, subjects, bins=range(BINS)):
    """[n_subjects, 2] precision/recall sums and [n_subjects] frame counts at config k, threshold j."""
    pr = np.stack([sum(sums[k, s * BINS + b, j] for b in bins) for s in subjects])
    n = np.array([sum(counts[s * BINS + b] for b in bins) for s in subjects])
    return pr, n


def cv(sums, counts, n_subj, mask, gated=False):
    """5-fold subject CV on one set: out-of-fold [S,2] sums, [S] counts, chosen configs per fold."""
    oof, cnt, picks = np.zeros((n_subj, 2)), np.zeros(n_subj), []
    for f in range(FOLDS):
        held = [s for s in range(n_subj) if s % FOLDS == f]; train = [s for s in range(n_subj) if s % FOLDS != f]
        if not gated:
            k, j = choose(sums, counts, [s * BINS + b for s in train for b in range(BINS)], mask)
            pr, n = subject_pr(sums, counts, k, j, held); picks.append([(k, j)])
        else:
            pr, n, fold_picks = 0, 0, []
            for b in range(BINS):
                k, j = choose(sums, counts, [s * BINS + b for s in train], mask)
                p_b, n_b = subject_pr(sums, counts, k, j, held, bins=[b]); pr, n = pr + p_b, n + n_b; fold_picks.append((k, j))
            picks.append(fold_picks)
        oof[held], cnt[held] = pr, n
    return oof, cnt, picks


def boot(a, b, n, seed=42, reps=10000):
    """Paired subject bootstrap of F1 difference (pp) from per-subject [S,2] sums."""
    rng = np.random.default_rng(seed); S = len(n); w = rng.multinomial(S, np.full(S, 1 / S), size=reps).astype(np.float64)
    fa = 100 * f1((w @ a) / (w @ n)[:, None]); fb = 100 * f1((w @ b) / (w @ n)[:, None])
    d = fa - fb; point = 100 * (f1(a.sum(0) / n.sum()) - f1(b.sum(0) / n.sum()))
    return dict(delta_pp=float(point), ci95_pp=np.percentile(d, [2.5, 97.5]).tolist(), p_two_sided=float(min(1., 2 * min((d <= 0).mean(), (d >= 0).mean()))))


def describe(cfg, j=None):
    w = {(cfg.get('cue', 'E') if k == 'E' else k): v for k, v in cfg['w'].items() if v}
    text = cfg['anchor'] + (' tta' if cfg['anchor_tta'] else '') + (f' gamma {cfg["gamma"]}' if cfg['gamma'] != 1 else '')
    text += f' {w}' + (' sTTA' if cfg['s_tta'] and 'S' in w else '')
    return text + ('' if j is None else f' thr {c.thresholds()[j]:.3f}')


def run():
    from experiments import v1_fusion as fu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); OUT.mkdir(parents=True, exist_ok=True)
    B, T = fu.SetData('B_clean'), fu.SetData('test_clean'); PB, _ = c.p_map_for('B'); PT, _ = c.p_map_for('test')
    c.require(len(T.subject_names) >= FOLDS, 'Too few test subjects for CV')
    rows, comparisons, report = {}, [], {}
    for anchor in ('T', 'E'):
        cfgs = configs(anchor); alone = next(i for i, x in enumerate(cfgs) if is_alone(x))
        print(f'== {anchor}: {len(cfgs)} configurations', flush=True)
        A, L, bins = prepare(B, PB, device); sB, nB = all_sums(cfgs, B, A, L, bins[anchor], device); del A, L
        A, L, bins = prepare(T, PT, device); sT, nT = all_sums(cfgs, T, A, L, bins[anchor], device); del A, L
        torch.cuda.empty_cache() if device.type == 'cuda' else None
        all_mask = np.ones(len(cfgs), bool); S_T = len(T.subject_names); test_subj = list(range(S_T))
        noE = np.array([x['w']['E'] == 0 for x in cfgs]); alone_mask = np.array([is_alone(x) for x in cfgs])
        # (a) B-fit: choose on all B groups, apply to test at the B-chosen threshold
        bgroups = range(len(B.subject_names) * BINS)
        variants = {'cues': noE, 'cues+E': all_mask} if anchor == 'T' else {'wide grid + sharpness': all_mask}
        k0, j0 = choose(sB, nB, bgroups, alone_mask); base_b, n_b = subject_pr(sT, nT, k0, j0, test_subj)
        rows[f'{anchor} alone (B threshold)'] = 100 * f1(base_b.sum(0) / n_b.sum())
        for name, mask in variants.items():
            k, j = choose(sB, nB, bgroups, mask); pr, n = subject_pr(sT, nT, k, j, test_subj)
            key = f'{anchor} {name} [B-fit]'; rows[key] = 100 * f1(pr.sum(0) / n.sum()); report[key] = describe(cfgs[k], j)
            comparisons.append(dict(candidate=key, comparator=f'{anchor} alone (B threshold)', **boot(pr, base_b, n)))
        # (b) 5-fold subject CV on test
        base_cv, n_cv, _ = cv(sT, nT, S_T, alone_mask); rows[f'{anchor} alone [test-CV]'] = 100 * f1(base_cv.sum(0) / n_cv.sum())
        cv_variants = dict(variants)
        cv_variants[('cues+E' if anchor == 'T' else 'wide grid + sharpness') + ', gated'] = all_mask
        for name, mask in cv_variants.items():
            oof, n, picks = cv(sT, nT, S_T, mask, gated=name.endswith('gated'))
            key = f'{anchor} {name} [test-CV]'; rows[key] = 100 * f1(oof.sum(0) / n.sum())
            report[key] = [[describe(cfgs[k], j) for k, j in fold] for fold in picks]
            comparisons.append(dict(candidate=key, comparator=f'{anchor} alone [test-CV]', **boot(oof, base_cv, n)))
        del sB, sT
    for x, p in zip(comparisons, c.holm([x['p_two_sided'] for x in comparisons])):
        x['p_holm'] = p
    summary = c.read(c.ROOT / 'summary.json')
    ref = {f'{a}_final (locked, fixed threshold)': 100 * summary['rows'][f'{a}_final']['fixed_f1'] for a in ('T', 'E')}
    c.save(OUT / 'summary_extra.json', dict(note='post-hoc extra round; test-CV rows are cross-validated on the test set', rows=rows,
                                            reference=ref, comparisons=comparisons, chosen=report, t_grid=T_GRID, e_grid=E_GRID,
                                            folds=FOLDS, bins='anchor peak above/below its median (label-free)', script_sha256=c.sha(__file__)))
    print('\n=== EXTRA ROUND (post-hoc; F1 % at a threshold chosen without the scored frames) ===', flush=True)
    for k, v in ref.items():
        print(f'{k:44s} {v:7.3f}   (reference)', flush=True)
    for k, v in rows.items():
        print(f'{k:44s} {v:7.3f}', flush=True)
    for x in comparisons:
        print(f'{x["candidate"]} vs {x["comparator"]}: {x["delta_pp"]:+.3f} pp, 95% CI [{x["ci95_pp"][0]:+.3f}, {x["ci95_pp"][1]:+.3f}], Holm p {x["p_holm"]:.4f}', flush=True)
    for k, v in report.items():
        print(f'chosen {k}: {v if isinstance(v, str) else v[0]}', flush=True)
    print(f'PASS: extra round written to {OUT / "summary_extra.json"}', flush=True)


def run_eft():
    """Fine-tuned Ego4D GLC (Eft, trained on all 32 training subjects): all fitting by 5-fold subject CV on test."""
    from experiments import v1_fusion as fu
    from experiments.v1_finetune_e import with_eft, CHOICE
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); OUT.mkdir(parents=True, exist_ok=True)
    T = fu.SetData('test_clean'); PT, _ = c.p_map_for('test'); S_T = len(T.subject_names)
    A, L, bins = prepare(T, PT, device, eft=with_eft(T, 'test_clean'))
    fams = {'T': configs('T', cue='Eft'), 'Eft': configs('Eft'), 'E': configs('E')}
    oof, rows, report, comparisons = {}, {}, {}, []

    def record(key, fam, mask, gated=False):
        cfgs, (sums, counts) = fams[fam], stats[fam]
        o, n, picks = cv(sums, counts, S_T, mask, gated); oof[key] = (o, n); rows[key] = 100 * f1(o.sum(0) / n.sum())
        report[key] = [[describe(cfgs[k], j) for k, j in fold] for fold in picks]

    stats = {}
    for fam, cfgs in fams.items():
        print(f'== {fam}: {len(cfgs)} configurations', flush=True)
        stats[fam] = all_sums(cfgs, T, A, L, bins[cfgs[0]['anchor']], device)
    alone = lambda fam: np.array([is_alone(x) for x in fams[fam]])
    no_x = np.array([x['w']['E'] == 0 for x in fams['T']]); every = lambda fam: np.ones(len(fams[fam]), bool)
    record('T alone', 'T', alone('T')); record('T + cues', 'T', no_x)
    record('T + cues + fine-tuned Ego4D', 'T', every('T')); record('T + cues + fine-tuned Ego4D, gated', 'T', every('T'), gated=True)
    record('E alone', 'E', alone('E')); record('E + cues', 'E', every('E'))
    record('fine-tuned Ego4D alone', 'Eft', alone('Eft')); record('fine-tuned Ego4D + cues', 'Eft', every('Eft'))
    record('fine-tuned Ego4D + cues, gated', 'Eft', every('Eft'), gated=True)
    pairs = [('T + cues + fine-tuned Ego4D', 'T alone'), ('T + cues + fine-tuned Ego4D', 'T + cues'),
             ('T + cues + fine-tuned Ego4D, gated', 'T alone'), ('fine-tuned Ego4D alone', 'E alone'),
             ('fine-tuned Ego4D alone', 'E + cues'), ('fine-tuned Ego4D + cues', 'fine-tuned Ego4D alone'),
             ('fine-tuned Ego4D + cues', 'E + cues'), ('fine-tuned Ego4D + cues, gated', 'fine-tuned Ego4D alone')]
    for a_, b_ in pairs:
        comparisons.append(dict(candidate=a_, comparator=b_, **boot(oof[a_][0], oof[b_][0], oof[a_][1])))
    for x, p in zip(comparisons, c.holm([x['p_two_sided'] for x in comparisons])):
        x['p_holm'] = p
    c.save(OUT / 'summary_eft.json', dict(note='all rows: 5-fold subject cross-validation on test (fine-tuned Ego4D saw all training subjects)',
                                          eft_choice=c.read(CHOICE), rows=rows, comparisons=comparisons, chosen=report, script_sha256=c.sha(__file__)))
    print('\n=== FINE-TUNED EGO4D ROUND (all rows cross-validated on test; F1 %) ===', flush=True)
    for k, v in rows.items():
        print(f'{k:40s} {v:7.3f}', flush=True)
    for x in comparisons:
        print(f'{x["candidate"]} vs {x["comparator"]}: {x["delta_pp"]:+.3f} pp, 95% CI [{x["ci95_pp"][0]:+.3f}, {x["ci95_pp"][1]:+.3f}], Holm p {x["p_holm"]:.4f}', flush=True)
    for k in ('T + cues + fine-tuned Ego4D', 'fine-tuned Ego4D + cues'):
        print(f'chosen {k} (fold 1): {report[k][0]}', flush=True)
    print(f'PASS: fine-tuned Ego4D round written to {OUT / "summary_eft.json"}', flush=True)


def self_test():
    assert len(configs('T')) == 2 * 17 * 7 * 6 * 6 and len(configs('E')) == 2 * 13 * 6 * 6 * 3
    assert sum(is_alone(x) for x in configs('T')) == 1 and sum(is_alone(x) for x in configs('E')) == 1
    torch.manual_seed(0); M = 40
    nrm = lambda x: x / x.sum((-2, -1), keepdim=True)
    A = {k: nrm(torch.rand(M, 64, 64)) for k in ('T', 'Ttta', 'E', 'Etta')}
    L = {k: c.log_ratio(nrm(torch.rand(M, 64, 64))) for k in ('S', 'Stta', 'D', 'E')}; L['P'] = c.log_ratio(torch.full((1, 64, 64), 1 / 4096))
    a0 = next(x for x in configs('T') if is_alone(x)); torch.testing.assert_close(fused(a0, A, L), A['T'], rtol=1e-5, atol=1e-9)
    g = dict(a0, gamma=.5, anchor='E'); p = fused(g, A, L); q = A['E'].sqrt(); torch.testing.assert_close(p, q / q.sum((-2, -1), keepdim=True), rtol=1e-4, atol=1e-9)
    # CV picks the best config on training folds; gated variant combines bins
    rng = np.random.default_rng(0); C, S = 6, 10
    sums = rng.random((C, S * BINS, 11, 2)); counts = np.full(S * BINS, 5.); sums[3] *= 3   # config 3 dominates
    oof, n, picks = cv(sums, counts, S, np.ones(C, bool)); assert all(p[0][0] == 3 for p in picks) and n.sum() == counts.sum()
    oof_g, n_g, picks_g = cv(sums, counts, S, np.ones(C, bool), gated=True); assert all(len(p) == BINS for p in picks_g) and n_g.sum() == counts.sum()
    b = boot(oof, oof, n, reps=200); assert b['delta_pp'] == 0 and b['ci95_pp'] == [0., 0.]
    print('PASS: v1_extra grids, fusion identity and sharpness, CV selection, gating, bootstrap', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--self-test', action='store_true')
    p.add_argument('--with-eft', action='store_true', help='fine-tuned Ego4D round (after v1_finetune_e train + Eft test cache)')
    a = p.parse_args(); torch.set_num_threads(4)
    self_test() if a.self_test else (self_test(), run_eft() if a.with_eft else run())
