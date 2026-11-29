"""v1 extra round 2 (post-hoc, 2026-11-29): other ways to combine the same cached maps.
All fitting is 5-fold subject cross-validation on test, exactly as in v1_extra (thresholds chosen on the training folds too).
These rows sit next to the earlier test-CV rows; they never replace the locked headline.

Families, for each anchor (GLC 'T', Ego4D-GLC 'E', fine-tuned Ego4D-GLC 'Eft'):
  loglinear       the earlier log-linear grid; must reproduce results/v1/extra/summary_eft.json (checked)
  loglinear_wide  wider cue weights + anchor sharpness gamma (GLC had no gamma before)
  linear          weighted average of the maps (linear opinion pool), then an optional power rho
  rank            each map -> per-frame percentile rank; anchor rank + weighted cue ranks, sharpened by temperature tau
  spatial         log-linear with separate cue weights inside / outside the prior's high region (P above its median)
  any             CV picks among all of the above on the training folds
Run from root: python -m experiments.v1_extra2   (GPU; about 30-45 min)   |   --self-test
Needs: test_clean caches (T, E, S, D, Eft) and results/v1/extra/summary_eft.json.
"""
import argparse
import itertools
import time

import numpy as np
import torch

from experiments import v1_common as c
from experiments import v1_extra as x

OUT = x.OUT
ANCHORS = ('T', 'E', 'Eft')
NAMES = {'T': 'GLC', 'E': 'Ego4D-GLC', 'Eft': 'fine-tuned Ego4D-GLC'}
PREV = {'T': ('T alone', 'T + cues'), 'E': ('E alone', 'E + cues'), 'Eft': ('fine-tuned Ego4D alone', 'fine-tuned Ego4D + cues')}
FAMILIES = ('loglinear', 'loglinear_wide', 'linear', 'rank', 'spatial')
WIDE = {'T': dict(S=(0., .2, .45, .8, 1.3, 1.8, 2.5), D=(0., .1, .2, .3, .45, .6, .9), P=(0., .05, .1, .2, .3, .45, .6), G=(.6, .8, 1., 1.25, 1.5)),
        'E': dict(S=(0., .45, .8, 1.3, 1.8, 2.5, 3.2, 4.), D=(0., .3, .6, .9, 1.2, 1.6, 2.), P=(0., .2, .45, .6, .8, 1.), G=(.4, .6, .8, 1.))}
LIN = dict(a=(0., .05, .1, .2, .3, .45), max_sum=.9, rho=(.5, 1., 2.))
RANK = dict(S=(0., .1, .2, .35, .5, .75, 1.), D=(0., .1, .2, .35, .5, .75), P=(0., .1, .2, .35, .5), tau=(4., 8., 16., 32., 64.))
SPATIAL = {'T': dict(S=(0., .3, .8, 1.3), D=(0., .1, .3, .6), P=(0., .1, .3)),
           'E': dict(S=(0., .8, 1.8, 3.), D=(0., .3, .9, 1.5), P=(0., .2, .6))}


def family_configs(anchor):
    g = 'T' if anchor == 'T' else 'E'
    out = [dict(y, method='loglinear') for y in x.configs(anchor) if y['w']['E'] == 0]
    W, Z = WIDE[g], SPATIAL[g]
    for at, st in itertools.product((False, True), repeat=2):
        base = dict(anchor=anchor, anchor_tta=at, s_tta=st)
        for s, d, p, gam in itertools.product(W['S'], W['D'], W['P'], W['G']):
            if not (st and not s):
                out.append(dict(base, method='loglinear_wide', gamma=gam, w=dict(S=s, D=d, P=p, E=0.)))
        for s, d, p, rho in itertools.product(LIN['a'], LIN['a'], LIN['a'], LIN['rho']):
            if not (st and not s) and s + d + p <= LIN['max_sum'] + 1e-9:
                out.append(dict(base, method='linear', rho=rho, w=dict(S=s, D=d, P=p)))
        for s, d, p, tau in itertools.product(RANK['S'], RANK['D'], RANK['P'], RANK['tau']):
            if not (st and not s):
                out.append(dict(base, method='rank', tau=tau, w=dict(S=s, D=d, P=p)))
        for sc, so, dc, do, pc, po in itertools.product(Z['S'], Z['S'], Z['D'], Z['D'], Z['P'], Z['P']):
            if not (st and not (sc or so)):
                out.append(dict(base, method='spatial', w=dict(S=(sc, so), D=(dc, do), P=(pc, po))))
    return out


def ranks(m, chunk=1024):
    """Per-frame percentile rank of every pixel, in [0, 1]."""
    flat = m.float().flatten(1); out = torch.empty_like(flat)
    for i in range(0, len(flat), chunk):
        out[i:i + chunk] = flat[i:i + chunk].argsort(1).argsort(1).float() / (flat.shape[1] - 1)
    return out.view_as(m)


def fuse(cfg, A, L, M, R, Mc):
    m, sk = cfg['method'], ('Stta' if cfg['s_tta'] else 'S')
    key = lambda k: sk if k == 'S' else k
    a = A[cfg['anchor'] + ('tta' if cfg['anchor_tta'] else '')]
    if m in ('loglinear', 'loglinear_wide'):
        return x.fused(cfg, A, L)
    if m == 'linear':
        p = (1 - sum(cfg['w'].values())) * a.float()
        for k, v in cfg['w'].items():
            if v:
                p = p + v * M[key(k)]
        if cfg['rho'] != 1:
            p = p.clamp_min(0) ** cfg['rho']
        return p / p.sum((-2, -1), keepdim=True)
    if m == 'rank':
        z = R['atta' if cfg['anchor_tta'] else 'a']
        for k, v in cfg['w'].items():
            if v:
                z = z + v * R[key(k)]
        return torch.softmax(cfg['tau'] * z.flatten(1), 1).view_as(a)
    if m == 'spatial':
        z = None
        for k, (wc, wo) in cfg['w'].items():
            if wc or wo:
                t = (wc * Mc + wo * (1 - Mc)) * L[key(k)]
                z = t if z is None else z + t
        logp = a.float().clamp_min(1e-30).log() + (0 if z is None else z)
        return torch.softmax(logp.flatten(1), 1).view_as(a)
    raise ValueError(m)


def all_sums(cfgs, data, A, L, M, R, Mc, bins, device):
    """Same output as v1_extra.all_sums ([C, S*BINS, 11, 2] precision/recall sums), for any family."""
    S, BINS = len(data.subject_names), x.BINS; idx = (data.subj * BINS + bins).to(device); gt = data.gt.to(device)
    out = np.zeros((len(cfgs), S * BINS, 11, 2)); t0 = time.time()
    for k, cfg in enumerate(cfgs):
        pr = c.pr_frames(fuse(cfg, A, L, M, R, Mc), gt)
        out[k] = torch.zeros(S * BINS, 11, 2, dtype=torch.float64, device=device).index_add_(0, idx, pr).cpu().numpy()
        if (k + 1) % 2000 == 0 or k + 1 == len(cfgs):
            print(f'  {cfgs[0]["anchor"]}: {k + 1}/{len(cfgs)} configs ({time.time() - t0:.0f}s)', flush=True)
    counts = np.bincount((data.subj * BINS + bins).numpy(), minlength=S * BINS).astype(np.float64)
    return out, counts


def describe(cfg, j):
    m = cfg['method']
    if m.startswith('loglinear'):
        return f'{m}: ' + x.describe(cfg, j)
    w = {k: v for k, v in cfg['w'].items() if (any(v) if isinstance(v, tuple) else v)}
    tail = {'linear': f' power {cfg.get("rho")}', 'rank': f' temperature {cfg.get("tau")}', 'spatial': ' (centre, edge)'}[m]
    return (f'{m}: {cfg["anchor"]}{" tta" if cfg["anchor_tta"] else ""} {w}{" sTTA" if cfg["s_tta"] and "S" in w else ""}'
            f'{tail} thr {c.thresholds()[j]:.3f}')


def run():
    from experiments import v1_fusion as fu
    from experiments.v1_finetune_e import with_eft
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); OUT.mkdir(parents=True, exist_ok=True)
    prev = c.read(OUT / 'summary_eft.json')['rows']
    T = fu.SetData('test_clean'); PT, _ = c.p_map_for('test'); S_T = len(T.subject_names)
    A, L, bins = x.prepare(T, PT, device, eft=with_eft(T, 'test_clean'))
    g = lambda k: T.maps[k].to(device).float(); nrm = lambda m: m / m.sum((-2, -1), keepdim=True)
    M = {'S': nrm(g('S')), 'D': nrm(g('D')), 'P': nrm(PT.to(device).float())[None]}
    M['Stta'] = c.tta(M['S'], nrm(g('Sf')))
    Pd = PT.to(device).float(); Mc = (Pd > Pd.median()).float()[None]
    print(f'centre region (prior above its median): {100 * Mc.mean().item():.1f}% of pixels', flush=True)
    R_cues = {k: ranks(v) for k, v in M.items()}
    rows, chosen, oof, comparisons = {}, {}, {}, []
    for anchor in ANCHORS:
        cfgs = family_configs(anchor); method = np.array([y['method'] for y in cfgs])
        print(f'== {NAMES[anchor]}: {len(cfgs)} configurations '
              f'({", ".join(f"{f} {int((method == f).sum())}" for f in FAMILIES)})', flush=True)
        R = dict(R_cues, a=ranks(A[anchor]), atta=ranks(A[anchor + 'tta']))
        sums, counts = all_sums(cfgs, T, A, L, M, R, Mc, bins[anchor], device); del R
        torch.cuda.empty_cache() if device.type == 'cuda' else None
        alone = np.array([y['method'] == 'loglinear' and x.is_alone(y) for y in cfgs]); c.require(alone.sum() == 1, 'alone config')
        masks = {'alone': alone, **{f: method == f for f in FAMILIES}, 'any': np.ones(len(cfgs), bool)}
        for f, mask in masks.items():
            o, n, picks = x.cv(sums, counts, S_T, mask); key = f'{NAMES[anchor]} {f}'
            rows[key] = 100 * x.f1(o.sum(0) / n.sum()); oof[key] = (o, n)
            chosen[key] = [describe(cfgs[k], j) for fold in picks for k, j in fold]
        for f, ref in zip(('alone', 'loglinear'), PREV[anchor]):
            got = rows[f'{NAMES[anchor]} {f}']
            c.require(abs(got - prev[ref]) < 1e-3, f'{NAMES[anchor]} {f}: {got:.4f} does not reproduce summary_eft "{ref}" {prev[ref]:.4f}')
        print(f'  reproduced earlier test-CV numbers: alone {rows[NAMES[anchor] + " alone"]:.3f}, '
              f'log-linear {rows[NAMES[anchor] + " loglinear"]:.3f}', flush=True)
        base = f'{NAMES[anchor]} loglinear'
        for f in FAMILIES[1:] + ('any',):
            cand = f'{NAMES[anchor]} {f}'
            comparisons.append(dict(candidate=cand, comparator=base, **x.boot(oof[cand][0], oof[base][0], oof[cand][1])))
        del sums
    for y, p in zip(comparisons, c.holm([y['p_two_sided'] for y in comparisons])):
        y['p_holm'] = p
    c.save(OUT / 'summary_extra2.json', dict(
        note='post-hoc; all rows 5-fold subject cross-validation on test; compare only with other test-CV rows',
        rows=rows, comparisons=comparisons, chosen=chosen,
        grids=dict(wide=WIDE, linear=LIN, rank=RANK, spatial=SPATIAL), centre_region='refit prior P above its median',
        script_sha256=c.sha(__file__)))
    print('\n=== FUSION METHODS ROUND (post-hoc; all rows cross-validated on test; F1 %) ===', flush=True)
    for k, v in rows.items():
        print(f'{k:42s} {v:7.3f}', flush=True)
    for y in comparisons:
        print(f'{y["candidate"]} vs {y["comparator"]}: {y["delta_pp"]:+.3f} pp, 95% CI [{y["ci95_pp"][0]:+.3f}, '
              f'{y["ci95_pp"][1]:+.3f}], Holm p {y["p_holm"]:.4f}', flush=True)
    for a in ANCHORS:
        for f in FAMILIES[1:] + ('any',):
            print(f'chosen {NAMES[a]} {f} (fold 1): {chosen[f"{NAMES[a]} {f}"][0]}', flush=True)
    print(f'PASS: fusion methods round written to {OUT / "summary_extra2.json"}', flush=True)


def self_test():
    for a in ANCHORS:
        cfgs = family_configs(a); method = [y['method'] for y in cfgs]
        assert all(f in method for f in FAMILIES)
        assert sum(y['method'] == 'loglinear' and x.is_alone(y) for y in cfgs) == 1
        assert sum(y['method'] == 'loglinear' for y in cfgs) == (1428 if a == 'T' else 2808)
    torch.manual_seed(0); N = 30
    nrm = lambda m: m / m.sum((-2, -1), keepdim=True)
    A = {k: nrm(torch.rand(N, 64, 64)) for k in ('T', 'Ttta')}
    M = {k: nrm(torch.rand(N, 64, 64)) for k in ('S', 'Stta', 'D')}; M['P'] = nrm(torch.rand(1, 64, 64))
    L = {k: c.log_ratio(v) for k, v in M.items()}
    R = {k: ranks(v) for k, v in M.items()}; R['a'] = ranks(A['T']); R['atta'] = ranks(A['Ttta'])
    Mc = (M['P'] > M['P'].median()).float()
    base = dict(anchor='T', anchor_tta=False, s_tta=False)
    r = ranks(torch.rand(3, 8, 8)).flatten(1)
    assert torch.allclose(r.sort(1).values, torch.linspace(0, 1, 64).expand(3, 64))
    lin0 = fuse(dict(base, method='linear', rho=1., w=dict(S=0., D=0., P=0.)), A, L, M, R, Mc)
    torch.testing.assert_close(lin0, A['T'])
    lin2 = fuse(dict(base, method='linear', rho=2., w=dict(S=0., D=0., P=0.)), A, L, M, R, Mc)
    torch.testing.assert_close(lin2, nrm(A['T'] ** 2))
    mix = fuse(dict(base, method='linear', rho=1., w=dict(S=.2, D=.1, P=.1)), A, L, M, R, Mc)
    torch.testing.assert_close(mix, .6 * A['T'] + .2 * M['S'] + .1 * M['D'] + .1 * M['P'])
    sp = fuse(dict(base, method='spatial', w=dict(S=(.3, .3), D=(.1, .1), P=(0., 0.))), A, L, M, R, Mc)
    ll = x.fused(dict(base, gamma=1., w=dict(S=.3, D=.1, P=0., E=0.)), A, L)
    torch.testing.assert_close(sp, ll, rtol=1e-4, atol=1e-9)
    rk = fuse(dict(base, method='rank', tau=64., w=dict(S=0., D=0., P=0.)), A, L, M, R, Mc)
    assert torch.equal(rk.flatten(1).argmax(1), A['T'].flatten(1).argmax(1))
    for y in (lin0, mix, sp, rk):
        torch.testing.assert_close(y.sum((-2, -1)), torch.ones(N))
    print('PASS: v1_extra2 grids, ranks, linear/rank/spatial fusion identities', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--self-test', action='store_true')
    a = p.parse_args(); torch.set_num_threads(4)
    self_test() if a.self_test else (self_test(), run())
