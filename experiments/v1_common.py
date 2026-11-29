"""Shared v1 definitions: data partition, branch builders, map extraction, fusion and metrics.

Partition (official EGTEA split 1 only):
  A  = data/egtea/splits/train.csv (26 subjects)  -> fine-tune S (D, P already fitted on A in v0)
  B  = data/egtea/splits/val.csv   (6 subjects)   -> all v1 choices and fusion fitting
  test = data/egtea/splits/test.csv (official test minus GLC's own OP03 exclusion)
A and B together are exactly the official training list. Test is never used for choices.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path('results/v1')
CACHE = ROOT / 'cache'
SPLITS = Path('data/egtea/splits')
AUG_SEED = 4242
SETS = {'B_clean': ('val', None, 1), 'B_aug': ('val', AUG_SEED, 1),
        'test_clean': ('test', None, 2), 'test_aug': ('test', AUG_SEED, 2)}
ANCHORS = ('T', 'E')
CKPT_E = Path('checkpoints/MViT_Ego4D_ckpt.pyth')
CFG_E = Path('external/GLC~/configs/Ego4d/MVIT_B_16x4_CONV.yaml')
D_HEAD_V0 = Path('results/dinov2_s/head_clean/best.pt')
D_HEAD_V0_SHA = '7265243fa790224f76b3372f8210c510fb4452f8b2c9e342539adfc916bc999f'
P_V0 = Path('results/spatial_prior_screen/P.npy')
P_V0_SHA = '8390b74780519d36089431f46a9875cc3ad8584622133dc609cbb39e62912309'
S_CHOICE = ROOT / 's_finetune' / 'choice.json'
S_REFIT = ROOT / 's_refit' / 'S.pt'
D_REFIT = ROOT / 'refit' / 'D_head.pt'
P_REFIT = ROOT / 'refit' / 'P.npy'
LOCK = ROOT / 'lock.json'
EPS = 1e-6
LOG_U = math.log(1 / 4096)


def sha(path):
    from utils.experiment import sha256
    return sha256(path)


def read(p):
    return json.loads(Path(p).read_text())


def save(p, obj):
    import os
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n'); os.replace(tmp, p)


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def split_rows(name):
    from datasets.egtea import read_split
    return read_split(SPLITS / f'{name}.csv')


def check_partition():
    """Clip/subject disjointness and coverage of the official split; returns manifest hashes."""
    from datasets.egtea import BAD_TEST
    from datasets.egtea_v1 import subject
    a, b, t = split_rows('train'), split_rows('val'), split_rows('test')
    off, offt = split_rows('train_gaze_official'), split_rows('test_gaze_official')
    require((len(a), len(b), len(t), len(off), len(offt)) == (6639, 1660, 2021, 8299, 2022), 'Split counts changed')
    require(not set(a) & set(b) and set(a) | set(b) == set(off), 'A/B must partition the official training list')
    require(not {subject(r) for r in a} & {subject(r) for r in b}, 'A/B subject overlap')
    require(not set(off) & set(offt) and set(t) <= set(offt) and [Path(r).name for r in set(offt) - set(t)] == [BAD_TEST],
            'Unexpected test list')
    return {k: sha(SPLITS / f'{k}.csv') for k in ('train', 'val', 'test', 'train_gaze_official', 'test_gaze_official')}


def subjects_of(rows):
    from datasets.egtea_v1 import subject
    return [subject(r) for r in rows]


# ---------------------------------------------------------------- branch builders
def build_anchor(name):
    from models.glc import GLC
    if name == 'T':
        from models.factory import build_model
        model, _ = build_model('glc')
    elif name == 'E':
        model = GLC('external/GLC~', CKPT_E, config_path=CFG_E)
    else:
        raise ValueError(name)
    return model.requires_grad_(False).eval()


def anchor_checkpoint(name):
    return Path('checkpoints/glc_egtea.pyth') if name == 'T' else CKPT_E


def build_s(variant, state_path=None):
    if variant == 'stretched':
        from models.vinet_s import ViNetS
        model = ViNetS('external/vinet_v2', 'checkpoints/vinet_s.pth')
    elif variant in ('letterbox', 'finetuned'):
        from models.vinet_s_letterbox import ViNetSLetterbox
        model = ViNetSLetterbox('external/vinet_v2', 'checkpoints/vinet_s.pth')
    else:
        raise ValueError(variant)
    if state_path is not None:
        state = torch.load(state_path, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model_state'], strict=True)
    return model.requires_grad_(False).eval()


def build_d(head_path):
    from experiments.screen_dinov2 import load_backbone, FrozenVisualGaze, SpatialHead
    backbone, info = load_backbone()
    head = SpatialHead(); state = torch.load(head_path, map_location='cpu', weights_only=True)
    head.load_state_dict(state['head_state'], strict=True)
    return FrozenVisualGaze(backbone, head).eval().requires_grad_(False), info


def cue_cfg(cues='clean'):
    """Cue-model sets: 'clean' (main results) and 'aug' (S and D trained with augmentation; augmentation study)."""
    if cues == 'clean':
        return dict(S='S', D='D', choice=S_CHOICE, s_refit=S_REFIT, d_b=D_HEAD_V0, d_test=D_REFIT, lock=LOCK,
                    fusion=ROOT / 'fusion', summary=ROOT / 'summary.json')
    if cues == 'aug':
        return dict(S='Sa', D='Da', choice=ROOT / 's_finetune_aug' / 'choice.json', s_refit=ROOT / 's_refit_aug' / 'S.pt',
                    d_b=ROOT / 'refit_aug' / 'D_head_A.pt', d_test=ROOT / 'refit_aug' / 'D_head_all32.pt',
                    lock=ROOT / 'lock_augcues.json', fusion=ROOT / 'fusion_augcues', summary=ROOT / 'summary_augcues.json')
    raise ValueError(cues)


def s_choice(cues='clean'):
    path = cue_cfg(cues)['choice']
    require(Path(path).is_file(), f'Missing {path}; run experiments.v1_train_s run' + (' --augment' if cues == 'aug' else '') + ' first')
    return read(path)


def s_model_for(stage, cues='clean'):
    """stage 'B': A-trained/frozen choice; stage 'test': refit (all 32) if fine-tuned."""
    c, cfg = s_choice(cues), cue_cfg(cues)
    if c['variant'] != 'finetuned':
        return c['variant'], None
    path = Path(c['state']) if stage == 'B' else Path(cfg['s_refit'])
    require(path.is_file(), f'Missing S state {path}' + ('' if stage == 'B' else '; run experiments.v1_train_s refit'))
    return 'finetuned', path


def d_head_for(stage, cues='clean'):
    cfg = cue_cfg(cues); path = Path(cfg['d_b'] if stage == 'B' else cfg['d_test'])
    require(path.is_file(), f'Missing D head {path}')
    if stage == 'B' and cues == 'clean':
        require(sha(path) == D_HEAD_V0_SHA, 'v0 D head changed')
    return path


def p_map_for(stage):
    path = P_V0 if stage == 'B' else P_REFIT
    require(path.is_file(), f'Missing prior {path}')
    if stage == 'B':
        require(sha(path) == P_V0_SHA, 'v0 prior changed')
    p = torch.from_numpy(np.load(path, allow_pickle=False)).float().reshape(64, 64)
    check_maps(p[None])
    return p, path


# ---------------------------------------------------------------- map extraction
def check_maps(p):
    require(p.ndim == 3 and p.shape[-2:] == (64, 64) and torch.isfinite(p).all() and (p >= 0).all(), 'Invalid maps')
    require(torch.allclose(p.sum((-2, -1)).double(), torch.ones(len(p), dtype=torch.float64), atol=1e-5, rtol=0), 'Map mass not one')


def _amp(fn, x):
    with torch.autocast('cuda', dtype=torch.float16, enabled=x.is_cuda):
        return fn(x).float()


def anchor_maps(model, sample, device):
    from datasets.egtea_v1 import glc_input
    x = glc_input(sample).to(device)
    plain = _amp(model.predict_clip, x)[0]
    flipped = _amp(model.predict_clip, x.flip(-1))[0].flip(-1)
    return plain.cpu(), flipped.cpu()


def s_maps(model, sample, device, flip=True, chunk=4):
    from datasets.egtea_v1 import s_inputs
    xs = s_inputs(sample); plain, flipped = [], []
    for c in range(0, len(xs), chunk):
        x = xs[c:c + chunk].to(device)
        plain.append(_amp(model, x)[:, 0].cpu())
        if flip:
            flipped.append(_amp(model, x.flip(-1))[:, 0].flip(-1).cpu())
    return torch.cat(plain), (torch.cat(flipped) if flip else None)


def d_maps(model, sample, device):
    from datasets.egtea_v1 import rgb_inputs
    return _amp(model, rgb_inputs(sample).to(device))[:, 0].cpu()


# ---------------------------------------------------------------- fusion
def log_ratio(m):
    """Clipped log evidence vs uniform, as in v0 finalize_validation.combine."""
    return (m.float().clamp_min(1e-8).log() - LOG_U).clamp(-4, 4)


def loglinear(anchor, terms, weights):
    """Normalise anchor * exp(sum_k w_k * log_ratio_k); anchor exponent fixed at 1."""
    z = None
    for k, w in weights.items():
        if w:
            z = w * terms[k] if z is None else z + w * terms[k]
    if z is None:
        return anchor
    p = anchor * z.exp()
    return p / p.sum((-2, -1), keepdim=True)


def tta(a, b):
    return .5 * (a + b)


class AnchoredCNN(nn.Module):
    """v0 anchored residual (experiments/train_anchored_fusion.py), channels [P,S,D,anchor]."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(4, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 1, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, maps):
        base = maps[:, 3:4]
        p = base * (2.0 * torch.tanh(self.net(torch.log1p(maps * 4096.0)))).exp()
        return p / p.sum((-2, -1), keepdim=True).clamp_min(1e-12)


def soft_f1_loss(pred, target):
    """v0 soft-F1 surrogate (train_anchored_fusion.soft_f1_loss)."""
    p = pred.float().flatten(1); q = target.float().flatten(1)
    lo = p.amin(1, keepdim=True); hi = p.amax(1, keepdim=True); scaled = (p - lo) / (hi - lo + 1e-6)
    thresholds = torch.arange(1, 11, device=p.device, dtype=p.dtype) * .002
    fg = torch.sigmoid((scaled[:, None, :] - thresholds[None, :, None]) / .002)
    gt = (q > .001).float()[:, None, :]; tp = (fg * gt).sum(-1)
    precision = (tp / (fg.sum(-1) + 1e-6)).mean(0); recall = (tp / (gt.sum(-1) + 1e-6)).mean(0)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    return 1.0 - .02 * (torch.logsumexp(f1 / .02, dim=0) - math.log(10))


LEARNED = ('static', 'logpool', 'cnn', 'multiscale', 'anchored_kl', 'anchored_klf1')
LEARNED_LR = {'static': .003, 'logpool': .003, 'cnn': .003, 'multiscale': .003, 'anchored_kl': .001, 'anchored_klf1': .003}


def build_learned(name):
    from fusion.strategies import build_fusion
    return AnchoredCNN() if name.startswith('anchored') else build_fusion(name)


def stack_inputs(p, s, d, a):
    """Channels [P,S,D,anchor] so fusion/strategies.py (anchor at index 3) runs unchanged."""
    return torch.stack([p.expand_as(a), s, d, a], 1)


# ---------------------------------------------------------------- metrics
def thresholds():
    from utils.metrics import THRESHOLDS
    return [float(t) for t in THRESHOLDS]


def pr_frames(p, gt):
    """Per-frame primary precision/recall [N,11,2] (float64), identical ops to utils.metrics.GazeMetrics."""
    lo = p.amin((-2, -1), keepdim=True); hi = p.amax((-2, -1), keepdim=True)
    s = (p - lo) / (hi - lo + EPS); n = gt.sum((-2, -1))
    out = torch.empty(len(p), 11, 2, dtype=torch.float64, device=p.device)
    for i, t in enumerate(thresholds()):
        fg = s > t; tp = (fg & gt).sum((-2, -1)).double()
        out[:, i, 0] = tp / (fg.sum((-2, -1)) + EPS); out[:, i, 1] = tp / (n + EPS)
    return out


def f1_curve(sum_pr, count):
    m = sum_pr / count; P, R = m[..., 0], m[..., 1]
    return 2 * P * R / (P + R + EPS)


def subject_sums(pr, subj, n_subjects):
    out = torch.zeros(n_subjects, *pr.shape[1:], dtype=torch.float64, device=pr.device)
    return out.index_add_(0, subj, pr)


def holm(pvalues):
    order = np.argsort(pvalues); m = len(pvalues); adj = np.empty(m); running = 0.
    for rank, i in enumerate(order):
        running = max(running, min(1., (m - rank) * pvalues[i])); adj[i] = running
    return adj.tolist()


def bootstrap(sums_a, sums_b, counts, j_a, j_b, seed=42, n=10000):
    """Paired subject-cluster bootstrap of fixed-threshold F1 difference (pp). sums_*: [S,11,2]."""
    rng = np.random.default_rng(seed); S = len(counts)
    w = rng.multinomial(S, np.full(S, 1 / S), size=n).astype(np.float64)
    c = np.asarray(counts, np.float64)
    def f(sums, j):
        m = (w @ sums[:, j, :]) / (w @ c)[:, None]
        return 100 * 2 * m[:, 0] * m[:, 1] / (m[:, 0] + m[:, 1] + EPS)
    point = lambda sums, j: 100 * float(f1_curve(torch.tensor(sums[:, j, :].sum(0)), c.sum()))
    d = f(sums_a, j_a) - f(sums_b, j_b)
    p = min(1., 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return dict(delta_pp=point(sums_a, j_a) - point(sums_b, j_b), ci95_pp=np.percentile(d, [2.5, 97.5]).tolist(), p_two_sided=float(p))


def self_test():
    torch.manual_seed(42)
    a = torch.rand(5, 64, 64); a /= a.sum((-2, -1), keepdim=True)
    s = torch.rand(5, 64, 64); s /= s.sum((-2, -1), keepdim=True)
    terms = {'S': log_ratio(s), 'P': log_ratio(torch.full((64, 64), 1 / 4096))}
    assert torch.equal(loglinear(a, terms, {'S': 0., 'P': 0.}), a)
    torch.testing.assert_close(loglinear(a, terms, {'P': .3}), a, rtol=1e-6, atol=1e-9)
    check_maps(loglinear(a, terms, {'S': .3}))
    x = torch.tensor([[1., 2., 3.]]); assert torch.equal(x.flip(-1).flip(-1), x)
    from utils.metrics import GazeMetrics
    q = torch.zeros(5, 64, 64); q[:, 20:24, 30:34] = 1 / 16
    m = GazeMetrics(); m.update(a[:, None], q[:, None], torch.full((5, 2), .5), [True] * 5, [1] * 5); ref = m.compute()
    pr = pr_frames(a, q > .001); curve = f1_curve(pr.sum(0), 5)
    np.testing.assert_allclose(curve.numpy(), [r['f1'] for r in ref['threshold_curve']], rtol=0, atol=1e-10)
    sums = subject_sums(pr, torch.tensor([0, 0, 1, 1, 1]), 2)
    torch.testing.assert_close(sums.sum(0), pr.sum(0))
    net = AnchoredCNN(); inp = stack_inputs(torch.full((64, 64), 1 / 4096), s, s, a)
    torch.testing.assert_close(net(inp)[:, 0], a, rtol=1e-6, atol=1e-9)
    b = bootstrap(sums.numpy(), sums.numpy(), [2, 3], 3, 3, n=200); assert b['delta_pp'] == 0 and b['ci95_pp'] == [0., 0.]
    assert np.allclose(holm([.01, .04, .03]), [.03, .06, .06])
    print('PASS: v1_common fusion identity, metric parity with GazeMetrics, subject sums, anchored identity, bootstrap, Holm', flush=True)


if __name__ == '__main__':
    self_test()
