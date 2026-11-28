"""v1 fusion: fit every choice on slice B (both anchors, clean and augmented arms) -> lock.json,
then score the official test set once with the locked choices and the refit cue models.
Run from root:
  python -m experiments.v1_fusion self-test
  python -m experiments.v1_fusion fit          # B only; writes results/v1/lock.json
  python -m experiments.v1_fusion score-test   # requires lock + refit artefacts + test caches
"""
import argparse
import itertools
import time

import numpy as np
import torch

from experiments import v1_common as c

# Widened 2026-11-29 after the first B fit put every E weight on the old upper bounds (S .6, D .3, P .2);
# decided on B only, before any test scoring. The first lock is archived as results/v1/lock_grid1.json.
GRID_S = (0., .1, .2, .3, .45, .6, .8, 1., 1.3)
GRID_D = (0., .05, .1, .2, .3, .45, .6)
GRID_P = (0., .05, .1, .2, .3, .45)
N_GRID = 2 * (2 * len(GRID_S) - 1) * len(GRID_D) * len(GRID_P)
V0 = dict(type='loglinear', anchor_tta=False, s_tta=False, weights=dict(S=.3, D=.05, P=.05))
FOLDS = ((0, 1), (2, 3), (4, 5))
EPOCHS, BATCH, SEEDS = 10, 32, (42, 43, 44)
CUES = ('S', 'D', 'P')
PUBLISHED = [dict(method='GLC (Lai et al., BMVC 2022 / IJCV 2024)', f1=44.8, note='official split 1, as reported'),
             dict(method='ECOGaze (Li et al., CVPRW 2026)', f1=45.9, note='causal setting, as reported; not the same protocol')]


# ---------------------------------------------------------------- cached data
class SetData:
    """Fixation frames of one cached set (all 8 protocol frames per clip), all branches aligned."""
    def __init__(self, set_name, branches=('T', 'E', 'S', 'D')):
        from datasets.egtea_v1 import subject
        out = c.CACHE / set_name; self.name, self.info, labels, stream = set_name, {}, None, None
        for b in branches:
            done = out / f'{b}_complete.json'
            c.require(done.is_file(), f'Missing cache {set_name}/{b}; run experiments.v1_cache cache --branch {b} --set {set_name}')
            comp, cfg = c.read(done), c.read(out / f'{b}_config.json')
            c.require(cfg['set'] == set_name and cfg['branch'] == b, f'Cache config mismatch {set_name}/{b}')
            c.require(c.sha(out / f'{b}.npy') == comp['maps_sha256'], f'Cache maps changed {set_name}/{b}')
            if b != 'D':
                c.require(c.sha(out / f'{b}_flip.npy') == comp['flip_sha256'], f'Flip maps changed {set_name}/{b}')
            z = np.load(out / f'{b}_labels.npz', allow_pickle=False); lab = {k: z[k] for k in z.files}
            if labels is None:
                labels, stream = lab, comp['heatmap_stream_sha256']
            else:
                for k in labels:
                    same = np.array_equal(labels[k], lab[k], equal_nan=True) if k == 'gaze_xy' else np.array_equal(labels[k], lab[k])
                    c.require(same, f'Label mismatch {set_name}/{b}/{k}')
                c.require(stream == comp['heatmap_stream_sha256'], f'Heatmap mismatch {set_name}/{b}')
            self.info[b] = dict(config=cfg, complete=comp)
        c.require('T' in branches and c.sha(out / 'heatmaps.npy') == self.info['T']['complete']['heatmaps_sha256'], 'Heatmaps changed')
        valid, kind = labels['valid'], labels['gaze_type']; n = len(valid)
        self.mask = valid & (kind == 1); self.flat = np.flatnonzero(self.mask.reshape(-1)); self.n_clips = n
        self.labels = labels
        frame_subj = np.repeat(np.array([subject(r) for r in labels['clip_id']]), 8)[self.flat]
        self.subject_names = sorted(set(frame_subj.tolist()))
        self.subj = torch.tensor([self.subject_names.index(s) for s in frame_subj])
        self.counts = np.bincount(self.subj.numpy(), minlength=len(self.subject_names)).astype(np.float64)
        heat = np.load(out / 'heatmaps.npy', mmap_mode='r').reshape(n * 8, 64, 64)
        self.target = torch.from_numpy(np.ascontiguousarray(heat[self.flat])); self.gt = self.target > .001
        self.xy = torch.from_numpy(labels['gaze_xy'].reshape(-1, 2)[self.flat].copy())
        self.maps = {}
        for b in branches:
            for suffix in ([''] if b == 'D' else ['', '_flip']):
                arr = np.load(out / f'{b}{suffix}.npy', mmap_mode='r').reshape(n * 8, 64, 64)
                self.maps[b + ('f' if suffix else '')] = torch.from_numpy(np.ascontiguousarray(arr[self.flat]))
        print(f'{set_name}: {n} clips, {len(self.flat)} fixation frames, {len(self.subject_names)} subjects', flush=True)

    def components(self, anchor, P):
        return dict(A=self.maps[anchor], Af=self.maps[anchor + 'f'], S=self.maps['S'], Sf=self.maps['Sf'], D=self.maps['D'], P=P)


# ---------------------------------------------------------------- spec application
def _inputs(spec, comp):
    a = c.tta(comp['A'], comp['Af']) if spec.get('anchor_tta') else comp['A']
    s = comp.get('S')
    if s is not None and spec.get('s_tta'):
        s = c.tta(s, comp['Sf'])
    return a, s, comp.get('D'), comp.get('P')


def apply_spec(spec, comp, net=None):
    a, s, d, p = _inputs(spec, comp)
    if spec['type'] == 'loglinear':
        w = {k: v for k, v in spec['weights'].items() if v}
        terms = {k: c.log_ratio({'S': s, 'D': d, 'P': p}[k]) for k in w}
        return c.loglinear(a, terms, w)
    c.require(net is not None, 'Learned spec needs its network')
    with torch.no_grad():
        return net(c.stack_inputs(p, s, d, a))[:, 0]


def needed(spec):
    """Branch outputs a deployed spec actually needs (for cost)."""
    if spec['type'] != 'loglinear':
        return {'A', 'S', 'D', 'P'} | ({'Af'} if spec.get('anchor_tta') else set()) | ({'Sf'} if spec.get('s_tta') else set())
    w = spec['weights']; out = {'A'} | ({'Af'} if spec.get('anchor_tta') else set())
    if w.get('S'):
        out |= {'S'} | ({'Sf'} if spec.get('s_tta') else set())
    return out | ({'D'} if w.get('D') else set()) | ({'P'} if w.get('P') else set())


def load_net(spec):
    net = c.build_learned(spec['method']); net.load_state_dict(torch.load(spec['path'], map_location='cpu', weights_only=True), strict=True)
    c.require(c.sha(spec['path']) == spec['sha256'], 'Learned fusion weights changed')
    return net.eval()


def spec_maps(spec, comp, device, chunk=2048):
    net = load_net(spec).to(device) if spec['type'] == 'learned' else None
    M, out = len(comp['A']), []
    for i in range(0, M, chunk):
        part = {k: (v[i:i + chunk] if v.ndim == 3 else v).to(device) for k, v in comp.items()}
        out.append(apply_spec(spec, part, net).float().cpu())
    return torch.cat(out)


# ---------------------------------------------------------------- scoring helpers
def frame_pr(maps, data, device, idx=None, chunk=2048):
    idx = torch.arange(len(maps)) if idx is None else torch.as_tensor(idx)
    out = [c.pr_frames(maps[idx[i:i + chunk]].to(device), data.gt[idx[i:i + chunk]].to(device)).cpu() for i in range(0, len(idx), chunk)]
    return torch.cat(out), idx


def summarize(pr, data, idx, threshold=None):
    sums = c.subject_sums(pr, data.subj[idx], len(data.subject_names)).numpy()
    counts = np.bincount(data.subj[idx].numpy(), minlength=len(data.subject_names)).astype(np.float64)
    curve = curve_of(sums, counts); i = int(np.argmax(curve)); m = sums.sum(0) / counts.sum()
    out = dict(adaptive_f1=float(curve[i]), threshold=c.thresholds()[i], precision=float(m[i, 0]), recall=float(m[i, 1]),
               frames=int(counts.sum()), curve=curve.tolist())
    if threshold is not None:
        j = th_index(threshold); out.update(fixed_threshold=threshold, fixed_f1=float(curve[j]), fixed_precision=float(m[j, 0]), fixed_recall=float(m[j, 1]))
    return out, sums, counts


def th_index(t):
    ts = c.thresholds(); j = int(np.argmin([abs(x - t) for x in ts])); c.require(abs(ts[j] - t) < 1e-10, 'Threshold off grid'); return j


def curve_of(sums, counts, idx=None):
    s = sums if idx is None else sums[list(idx)]; n = counts.sum() if idx is None else counts[list(idx)].sum()
    m = s.sum(0) / n
    return 2 * m[:, 0] * m[:, 1] / (m[:, 0] + m[:, 1] + c.EPS)


def full_metrics(maps, data, threshold, chunk=512):
    from utils.metrics import GazeMetrics
    m = GazeMetrics(); n = len(maps)
    for i in range(0, n, chunk):
        k = min(chunk, n - i)
        m.update(maps[i:i + k][:, None], data.target[i:i + k][:, None], data.xy[i:i + k], [True] * k, [1] * k)
    r = m.compute(fixed_threshold=threshold)
    return {k: r[k] for k in ('adaptive_f1', 'precision', 'recall', 'threshold', 'fixed_f1', 'auc_j', 'nss', 'kl', 'glc_nominal_aae_deg', 'evaluated_frames')}


# ---------------------------------------------------------------- B-side fitting
def grid(comp, data, device):
    """All log-linear configurations: list of (spec, per-subject PR sums [S,11,2])."""
    A, Af = comp['A'].to(device), comp['Af'].to(device); gt, subj = data.gt.to(device), data.subj.to(device)
    LS = {False: c.log_ratio(comp['S'].to(device)), True: c.log_ratio(c.tta(comp['S'], comp['Sf']).to(device))}
    LD, LP = c.log_ratio(comp['D'].to(device)), c.log_ratio(comp['P'].to(device))
    results, t0 = [], time.time()
    for at in (False, True):
        a = c.tta(A, Af) if at else A
        for st in (False, True):
            for ws in GRID_S:
                if st and not ws:
                    continue
                for wd in GRID_D:
                    for wp in GRID_P:
                        w = dict(S=ws, D=wd, P=wp)
                        p = c.loglinear(a, {'S': LS[st], 'D': LD, 'P': LP}, w)
                        sums = c.subject_sums(c.pr_frames(p, gt), subj, len(data.subject_names)).cpu().numpy()
                        results.append((dict(type='loglinear', anchor_tta=at, s_tta=st, weights=w), sums))
    print(f'  grid: {len(results)} configurations in {time.time() - t0:.1f}s', flush=True)
    return results


def pick(results, counts, idx=None, allow=None):
    best = None
    for k, (spec, sums) in enumerate(results):
        if allow is not None and not allow(spec):
            continue
        f = curve_of(sums, counts, idx).max()
        if best is None or f > best[0] + 1e-12:
            best = (f, k)
    return best[1]


def with_threshold(spec, sums, counts, idx=None):
    curve = curve_of(sums, counts, idx); i = int(np.argmax(curve))
    return dict(spec, threshold=c.thresholds()[i], b_f1=float(curve[i]))


def find(results, spec):
    for s, sums in results:
        if all(s[k] == spec[k] for k in ('anchor_tta', 's_tta', 'weights')):
            return sums
    raise KeyError(spec)


def cv_loglinear(results, counts):
    pooled, n = np.zeros((11, 2)), 0.
    for fold in FOLDS:
        train = [i for i in range(len(counts)) if i not in fold]
        k = pick(results, counts, train); pooled += results[k][1][list(fold)].sum(0); n += counts[list(fold)].sum()
    m = pooled / n
    return float((2 * m[:, 0] * m[:, 1] / (m[:, 0] + m[:, 1] + c.EPS)).max())


def train_net(method, X, Y, idx, seed, device):
    from utils.experiment import training_kl
    torch.manual_seed(seed); net = c.build_learned(method).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=c.LEARNED_LR[method]); g = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        net.train()
        for b in idx[torch.randperm(len(idx), generator=g)].split(BATCH):
            x, y = X[b].to(device), Y[b].to(device); p = net(x); loss = training_kl(p, y)
            if method == 'anchored_klf1':
                loss = loss + 2 * c.soft_f1_loss(p, y)
            c.require(bool(torch.isfinite(loss)), f'Nonfinite loss {method}')
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return net.eval()


def net_pr(net, X, data, idx, device, chunk=1024):
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), chunk):
            b = idx[i:i + chunk]; out.append(c.pr_frames(net(X[b].to(device))[:, 0].float(), data.gt[b].to(device)).cpu())
    return torch.cat(out)


def learned_block(data, comp, tta_spec, device, anchor, arm, do_cv):
    a, s, d, p = _inputs(tta_spec, comp)
    X, Y = c.stack_inputs(p, s, d, a).float(), data.target[:, None].float()
    all_idx = torch.arange(len(X)); S = len(data.subject_names); res = {}
    for method in c.LEARNED:
        entry = dict(method=method, lr=c.LEARNED_LR[method], epochs=EPOCHS, finals=[])
        if do_cv:
            pooled = np.zeros((11, 2)); n = 0.
            for fold in FOLDS:
                held = torch.tensor([i for i in range(len(X)) if int(data.subj[i]) in fold])
                train = torch.tensor([i for i in range(len(X)) if int(data.subj[i]) not in fold])
                net = train_net(method, X, Y, train, 42, device)
                pooled += c.subject_sums(net_pr(net, X, data, held, device), data.subj[held], S).numpy().sum(0); n += len(held)
            m = pooled / n; entry['cv_f1'] = float((2 * m[:, 0] * m[:, 1] / (m[:, 0] + m[:, 1] + c.EPS)).max())
        for seed in SEEDS:
            net = train_net(method, X, Y, all_idx, seed, device)
            sums = c.subject_sums(net_pr(net, X, data, all_idx, device), data.subj, S).numpy()
            path = c.ROOT / 'fusion' / anchor / arm / f'{method}_s{seed}.pt'; path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, path)
            spec = with_threshold(dict(type='learned', method=method, seed=seed, path=str(path), sha256=c.sha(path),
                                       anchor_tta=tta_spec['anchor_tta'], s_tta=tta_spec['s_tta']), sums, data.counts)
            entry['finals'].append(spec)
        print(f'  {anchor}/{arm} {method}: ' + (f'CV F1 {100 * entry["cv_f1"]:.3f}% | ' if do_cv else '') +
              'B F1 ' + ', '.join(f'{100 * x["b_f1"]:.3f}' for x in entry['finals']), flush=True)
        res[method] = entry
    return res


def combos(n_subjects):
    out = {}
    for k in (1, 2, 4, 6):
        all_c = list(itertools.combinations(range(n_subjects), k))
        keep = sorted(set(np.linspace(0, len(all_c) - 1, min(6, len(all_c))).round().astype(int).tolist()))
        out[k] = [all_c[i] for i in keep]
    return out


def fit(widen=False):
    previous = None
    if widen:
        old = c.ROOT / 'lock_grid1.json'
        c.require(c.LOCK.exists() and not old.exists(), 'widen expects the first lock at lock.json and no lock_grid1.json yet')
        c.require(not (c.ROOT / 'summary.json').exists(), 'Test already scored; the grid cannot change now')
        c.LOCK.rename(old); previous = dict(path=str(old), sha256=c.sha(old), reason='first fit put all E cue weights on the grid upper bounds')
    c.require(not c.LOCK.exists(), 'lock.json exists; preserve it (fitting is done once)')
    hashes = c.check_partition(); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    choice = c.s_choice(); P, p_path = c.p_map_for('B')
    lock = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), script_sha256=c.sha(__file__), common_sha256=c.sha(c.__file__),
                partition=hashes, s_choice=choice, s_choice_sha256=c.sha(c.S_CHOICE), p_b_sha256=c.sha(p_path),
                refit_recipe=dict(S=(f'fine-tune letterbox decoder {choice["epochs"]} epochs on all 32' if choice['variant'] == 'finetuned' else 'frozen; no refit'),
                                  D='v0 SpatialHead recipe, 8 epochs, all 32', P='empirical prior, all 32'),
                b_caches={}, singles={}, final={}, aug_final={}, v0_recipe={}, anchor_alone={}, anchor_tta_alone={},
                subsets={}, data_efficiency={}, learned={}, loglinear_best={}, selection={}, memorization={},
                grid=dict(S=GRID_S, D=GRID_D, P=GRID_P, configurations_per_anchor_arm=N_GRID), previous_lock=previous)
    for arm in ('clean', 'aug'):
        data = SetData(f'B_{arm}'); c.require(len(data.subject_names) == 6, 'Expected 6 B subjects')
        lock['b_caches'][arm] = {b: v['complete'] for b, v in data.info.items()}
        if arm == 'clean':
            lock['b_subjects'] = data.subject_names
            for name, maps in (('S', data.maps['S']), ('S_tta', c.tta(data.maps['S'], data.maps['Sf'])), ('D', data.maps['D']), ('P', P.expand(len(data.flat), 64, 64))):
                pr, idx = frame_pr(maps, data, device); r, _, _ = summarize(pr, data, idx)
                lock['singles'][name] = dict(threshold=r['threshold'], b_f1=r['adaptive_f1'])
        for anchor in c.ANCHORS:
            print(f'== fit {anchor} on B_{arm}', flush=True)
            comp = data.components(anchor, P); results = grid(comp, data, device); cnt = data.counts
            best = with_threshold(results[pick(results, cnt)][0], results[pick(results, cnt)][1], cnt)
            lock['loglinear_best'].setdefault(anchor, {})[arm] = best
            alone = dict(type='loglinear', anchor_tta=False, s_tta=False, weights=dict(S=0., D=0., P=0.))
            lock['memorization'].setdefault(anchor, {})[f'B_{arm}'] = float(curve_of(find(results, alone), cnt).max())
            if arm == 'clean':
                lock['anchor_alone'][anchor] = with_threshold(alone, find(results, alone), cnt)
                tta_alone = dict(alone, anchor_tta=True)
                lock['anchor_tta_alone'][anchor] = with_threshold(tta_alone, find(results, tta_alone), cnt)
                lock['v0_recipe'][anchor] = with_threshold(V0, find(results, V0), cnt)
                subsets = {}
                for r in range(0, 4):
                    for keep in itertools.combinations(CUES, r):
                        allow = lambda s, keep=keep: all((s['weights'][k] > 0) == (k in keep) for k in CUES)
                        k = pick(results, cnt, allow=allow)
                        subsets['+'.join((anchor,) + keep)] = with_threshold(results[k][0], results[k][1], cnt)
                lock['subsets'][anchor] = subsets
                eff = []
                for k, cs in combos(6).items():
                    for comb in cs:
                        j = pick(results, cnt, comb)
                        eff.append(dict(k=k, subjects=[data.subject_names[i] for i in comb], **with_threshold(results[j][0], results[j][1], cnt, comb)))
                lock['data_efficiency'][anchor] = eff
                cv = dict(loglinear=cv_loglinear(results, cnt))
                learned = learned_block(data, comp, best, device, anchor, arm, do_cv=True)
                cv.update({m: e['cv_f1'] for m, e in learned.items()})
                choice_type = max(cv, key=lambda k: (cv[k], k == 'loglinear'))
                lock['selection'][anchor] = dict(cv_f1=cv, chosen=choice_type, rule='max pooled 3-fold subject CV F1 on B (folds of 2 subjects); ties -> loglinear')
                lock['final'][anchor] = best if choice_type == 'loglinear' else learned[choice_type]['finals'][0]
                print(f'  CV F1: ' + ', '.join(f'{k} {100 * v:.3f}' for k, v in cv.items()) + f' -> {choice_type}', flush=True)
            else:
                learned = learned_block(data, comp, best, device, anchor, arm, do_cv=False)
                chosen = lock['selection'][anchor]['chosen']
                lock['aug_final'][anchor] = best if chosen == 'loglinear' else learned[chosen]['finals'][0]
            lock['learned'].setdefault(anchor, {})[arm] = learned
        del data
    c.save(c.LOCK, lock)
    for a in c.ANCHORS:
        f = lock['final'][a]
        print(f'LOCK {a}: {f["type"]} ' + (str(f.get('weights')) if f['type'] == 'loglinear' else f['method']) +
              f' anchorTTA={f["anchor_tta"]} sTTA={f["s_tta"]} thr={f["threshold"]} B F1 {100 * f["b_f1"]:.3f}% '
              f'(anchor alone {100 * lock["anchor_alone"][a]["b_f1"]:.3f}%)', flush=True)
    print(f'PASS: fit on B; lock written to {c.LOCK}', flush=True)


# ---------------------------------------------------------------- test scoring
def verify_refit(test_info):
    ch = c.s_choice()
    s_model = test_info['S']['config']['model']
    if ch['variant'] == 'finetuned':
        c.require(c.S_REFIT.is_file() and s_model.get('state_sha256') == c.sha(c.S_REFIT), 'Test S cache was not made with the refit S')
    else:
        c.require(s_model['variant'] == ch['variant'], 'Test S cache variant differs from choice')
    c.require(c.D_REFIT.is_file() and test_info['D']['config']['model']['head_sha256'] == c.sha(c.D_REFIT), 'Test D cache was not made with the refit D head')
    c.require(c.P_REFIT.is_file(), 'Missing refit prior')


def score_test():
    lock = c.read(c.LOCK); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); c.check_partition()
    code_changed = lock['script_sha256'] != c.sha(__file__)
    data = SetData('test_clean'); verify_refit(data.info); P, p_path = c.p_map_for('test')
    rows, sums, main = {}, {}, {}

    def score(name, maps, threshold, full=False):
        pr, idx = frame_pr(maps, data, device); r, s, cnt = summarize(pr, data, idx, threshold)
        if full:
            r['full'] = full_metrics(maps, data, threshold)
            c.require(abs(r['full']['adaptive_f1'] - r['adaptive_f1']) < 1e-9, 'Metric parity failure')
        rows[name] = r; sums[name] = s
        return r

    for name, maps in (('S', data.maps['S']), ('S_tta', c.tta(data.maps['S'], data.maps['Sf'])), ('D', data.maps['D']), ('P', P.expand(len(data.flat), 64, 64))):
        score(name, maps, lock['singles'][name]['threshold'], full=True)
    oracle, robustness, comparisons = {}, {}, []
    for anchor in c.ANCHORS:
        comp = data.components(anchor, P)
        named = {f'{anchor}': lock['anchor_alone'][anchor], f'{anchor}_tta': lock['anchor_tta_alone'][anchor],
                 f'{anchor}+v0_recipe': lock['v0_recipe'][anchor], f'{anchor}_final': lock['final'][anchor],
                 f'{anchor}_final_aug_arm': lock['aug_final'][anchor]}
        main[anchor] = list(named)
        for name, spec in named.items():
            score(name, spec_maps(spec, comp, device), spec['threshold'], full=True)
        for name, spec in lock['subsets'][anchor].items():
            score(f'subset:{name}', spec_maps(spec, comp, device), spec['threshold'])
        for i, spec in enumerate(lock['data_efficiency'][anchor]):
            score(f'eff:{anchor}:k{spec["k"]}:{i}', spec_maps(spec, comp, device), spec['threshold'])
        for arm, methods in lock['learned'][anchor].items():
            for m, e in methods.items():
                for spec in e['finals']:
                    score(f'learned:{anchor}:{arm}:{m}:s{spec["seed"]}', spec_maps(spec, comp, device), spec['threshold'])
        a, fin = f'{anchor}', f'{anchor}_final'
        for x, y in ((fin, a), (fin, f'{a}_tta'), (f'{a}+v0_recipe', a), (f'{fin}_aug_arm', fin)):
            b = c.bootstrap(sums[x], sums[y], data.counts, th_index(rows[x]['fixed_threshold']), th_index(rows[y]['fixed_threshold']))
            comparisons.append(dict(candidate=x, comparator=y, **b))
        # per-frame best-candidate oracle (diagnostic only)
        cands = {k: v for k, v in (('anchor', comp['A']), ('S', comp['S']), ('D', comp['D']), ('final', spec_maps(lock['final'][anchor], comp, device)))}
        prs = torch.stack([frame_pr(v, data, device)[0] for v in cands.values()])            # [C,M,11,2]
        f = 2 * prs[..., 0] * prs[..., 1] / (prs[..., 0] + prs[..., 1] + c.EPS)            # [C,M,11]
        pick_c = f.argmax(0)                                                                  # [M,11]
        sel = torch.gather(prs, 0, pick_c[None, ..., None].expand(1, *pick_c.shape, 2))[0]   # [M,11,2]
        m = sel.mean(0); curve = 2 * m[:, 0] * m[:, 1] / (m[:, 0] + m[:, 1] + c.EPS); i = int(curve.argmax())
        oracle[anchor] = dict(f1=float(curve[i]), threshold=c.thresholds()[i], candidates=list(cands),
                              chosen_counts=torch.bincount(pick_c[:, i], minlength=len(cands)).tolist(),
                              note='per frame, the candidate with highest per-frame F1 at each threshold; diagnostic upper reference, not deployable')
    p_adj = c.holm([x['p_two_sided'] for x in comparisons])
    for x, p in zip(comparisons, p_adj):
        x['p_holm'] = p
    # robustness on degraded test video (frames that are fixations in both clean and augmented sets)
    if all((c.CACHE / 'test_aug' / f'{b}_complete.json').is_file() for b in ('T', 'E', 'S', 'D')):
        aug = SetData('test_aug'); verify_refit(aug.info)
        common = np.intersect1d(data.flat, aug.flat)
        ic, ia = np.searchsorted(data.flat, common), np.searchsorted(aug.flat, common)
        for anchor in c.ANCHORS:
            cc, ca = data.components(anchor, P), aug.components(anchor, P)
            for name in main[anchor]:
                spec = {f'{anchor}': lock['anchor_alone'][anchor], f'{anchor}_tta': lock['anchor_tta_alone'][anchor],
                        f'{anchor}+v0_recipe': lock['v0_recipe'][anchor], f'{anchor}_final': lock['final'][anchor],
                        f'{anchor}_final_aug_arm': lock['aug_final'][anchor]}[name]
                rc, _, _ = summarize(frame_pr(spec_maps(spec, cc, device), data, device, ic)[0], data, torch.as_tensor(ic), spec['threshold'])
                ra, _, _ = summarize(frame_pr(spec_maps(spec, ca, device), aug, device, ia)[0], aug, torch.as_tensor(ia), spec['threshold'])
                robustness[name] = dict(clean_f1=rc['adaptive_f1'], aug_f1=ra['adaptive_f1'], drop_pp=100 * (rc['adaptive_f1'] - ra['adaptive_f1']),
                                        clean_fixed_f1=rc['fixed_f1'], aug_fixed_f1=ra['fixed_f1'], frames=int(len(common)))
        del aug
    memorization = {a: dict(lock['memorization'][a], test_clean=rows[a]['adaptive_f1']) for a in c.ANCHORS}
    literature = PUBLISHED + [dict(method=f'ours: {n}', f1=100 * rows[n]['adaptive_f1'], precision=100 * rows[n]['precision'],
                                   recall=100 * rows[n]['recall'], note='official split 1, GLC upstream 8-frame protocol, adaptive threshold')
                              for n in ('T', 'T_tta', 'T_final', 'E', 'E_final')]
    summary = dict(split='official test (2021 clips x 8 protocol frames, fixation frames only)', lock_sha256=c.sha(c.LOCK),
                   scoring_script_changed_since_lock=code_changed, p_test_sha256=c.sha(p_path), test_subjects=data.subject_names,
                   test_fixation_frames=int(len(data.flat)), rows=rows, comparisons=comparisons, oracle=oracle, robustness=robustness,
                   memorization=memorization, literature=literature,
                   learned_summary={f'{a}:{arm}:{m}': dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)))
                                    for a in c.ANCHORS for arm in ('clean', 'aug') for m in c.LEARNED
                                    for v in [[rows[f'learned:{a}:{arm}:{m}:s{s}']['adaptive_f1'] for s in SEEDS]]})
    c.save(c.ROOT / 'summary.json', summary)
    print('\n=== v1 TEST RESULTS (adaptive F1 %, fixed-threshold F1 %) ===', flush=True)
    for n in ['S', 'S_tta', 'D', 'P'] + main['T'] + main['E']:
        r = rows[n]; print(f'{n:26s} {100 * r["adaptive_f1"]:7.3f} {100 * r["fixed_f1"]:7.3f}  P {100 * r["precision"]:.2f} R {100 * r["recall"]:.2f}', flush=True)
    for x in comparisons:
        print(f'{x["candidate"]} vs {x["comparator"]}: {x["delta_pp"]:+.3f} pp, 95% CI [{x["ci95_pp"][0]:+.3f}, {x["ci95_pp"][1]:+.3f}], Holm p {x["p_holm"]:.4f}', flush=True)
    print('Oracle:', {a: round(100 * v['f1'], 3) for a, v in oracle.items()}, '| Memorization:', memorization, flush=True)
    if code_changed:
        print('NOTE: v1_fusion.py changed after the lock was written; recorded in summary.json', flush=True)
    print(f'PASS: test scored once; summary at {c.ROOT / "summary.json"}', flush=True)


def self_test():
    c.self_test()
    torch.manual_seed(0)

    class Fake:
        pass
    d = Fake(); M = 60
    rnd = lambda: (lambda x: x / x.sum((-2, -1), keepdim=True))(torch.rand(M, 64, 64))
    d.maps = {k: rnd() for k in ('T', 'Tf', 'S', 'Sf', 'D')}
    d.target = torch.zeros(M, 64, 64); d.target[:, 30:33, 30:33] = 1 / 9; d.gt = d.target > .001
    d.subj = torch.arange(M) % 6; d.counts = np.full(6, 10.); d.subject_names = list('abcdef')
    comp = dict(A=d.maps['T'], Af=d.maps['Tf'], S=d.maps['S'], Sf=d.maps['Sf'], D=d.maps['D'], P=torch.full((64, 64), 1 / 4096))
    res = grid(comp, d, torch.device('cpu')); assert len(res) == N_GRID
    k = pick(res, d.counts); spec = with_threshold(res[k][0], res[k][1], d.counts)
    pr, idx = frame_pr(spec_maps(spec, comp, torch.device('cpu')), d, torch.device('cpu'))
    r, _, _ = summarize(pr, d, idx, spec['threshold']); assert abs(r['adaptive_f1'] - spec['b_f1']) < 1e-12
    zero = dict(type='loglinear', anchor_tta=False, s_tta=False, weights=dict(S=0., D=0., P=0.))
    assert torch.equal(spec_maps(zero, comp, torch.device('cpu')), comp['A'])
    assert 0 <= cv_loglinear(res, d.counts) <= 1 and sum(len(v) for v in combos(6).values()) == 19
    assert needed(V0) == {'A', 'S', 'D', 'P'} and needed(zero) == {'A'}
    print(f'PASS: v1_fusion grid ({N_GRID} configs), spec replay parity, zero-weight identity, CV and combos', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['self-test', 'fit', 'score-test'])
    p.add_argument('--widen', action='store_true', help='archive the first lock and refit on B with the widened grid (before test scoring only)')
    a = p.parse_args(); torch.set_num_threads(4)
    {'self-test': self_test, 'fit': lambda: fit(a.widen), 'score-test': score_test}[a.stage]()
