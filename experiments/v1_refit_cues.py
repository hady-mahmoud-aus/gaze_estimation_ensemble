"""Refit D (DINOv2 head) and P (empirical prior) on all 32 official training subjects.
Locked recipes are the v0 ones:
  D = v0 SpatialHead, AdamW lr .001 wd .01, batch 32, KL, 8 epochs (v0 best epoch), on the v0 target frames;
  P = (sum of unit-mass fixation target heatmaps + one uniform pseudo-observation)/(N+1).
Training samples are the v0 selected-cache fixation targets: A = cache_selected/train_clean (3,202), B = cache_selected/val (675).
The v0 cached DINOv2 features were removed by the approved hygiene cleanup, so features are recomputed here
from the exact v0 target frames (same decode path: seek to the first history frame, read sequentially; same crop and
FrozenVisualGaze preprocessing). Check: the v0 head on the recomputed B features must reproduce the v0 D maps.
Run from root: python -m experiments.v1_refit_cues   (CUDA, about 10 min). No test reads.
"""
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from experiments import v1_common as c

D_EPOCHS = 8
V0_D_MAPS = Path('results/dinov2_s/head_clean/maps.npy')


def empirical(h):
    h = torch.as_tensor(np.asarray(h)); n = len(h)
    return ((h.double().sum(0, keepdim=True) + 1 / 4096) / (n + 1)).float()


def target_frame(clip, frame_id):
    """Decode the v0 target frame exactly as datasets.egtea.EGTEA did (seek to first history frame, read on)."""
    from datasets.egtea import frame_bounds, crop_geometry
    start, _ = frame_bounds(clip); target = int(frame_id) - start + 1
    first = max(0, target - 56)
    cap = cv2.VideoCapture(str(Path('data/egtea/cropped_clips') / clip))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first); bgr = None
        for _ in range(first, target + 1):
            ok, bgr = cap.read(); c.require(ok, f'Decode failed {clip}')
    finally:
        cap.release()
    h, w = bgr.shape[:2]; nw, nh, l, t = crop_geometry(w, h, 256)
    rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh)), cv2.COLOR_BGR2RGB)[t:t + 256, l:l + 256]
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255


def features(model, cache, ids, device, tag):
    with (cache.path / 'samples.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    out = torch.empty(len(ids), 384, 18, 18, dtype=torch.float16)
    with torch.inference_mode():
        for k, i in enumerate(ids):
            r = rows[int(i)]; c.require(int(r['row']) == int(i), 'Manifest order mismatch')
            x = target_frame(r['clip_id'], r['frame_id'])[None, None].to(device)
            out[k] = model.features(x)[0].half().cpu()
            if (k + 1) % 500 == 0 or k + 1 == len(ids):
                print(f'{tag} features {k + 1}/{len(ids)}', flush=True)
    return out


def main():
    from experiments.screen_dinov2 import reference
    from utils.experiment import seed_experiment, training_kl
    c.check_partition()
    out = c.D_REFIT.parent; out.mkdir(parents=True, exist_ok=True)
    c.require(not c.D_REFIT.exists(), 'D refit exists; preserve it')
    tr, va = reference('train'), reference('val')
    c.require(not tr.clips & va.clips, 'Train/val clip overlap')
    # ---- P: reproduce v0 exactly from A, then refit on A+B (re-verify if a previous attempt already wrote it)
    h_a, h_b = tr.heatmaps[tr.fixations], va.heatmaps[va.fixations]
    c.require(np.array_equal(empirical(h_a).numpy(), np.load(c.P_V0, allow_pickle=False)), 'Cannot reproduce v0 prior from A')
    p32 = empirical(np.concatenate([h_a, h_b])).numpy()
    if c.P_REFIT.exists():
        c.require(np.array_equal(np.load(c.P_REFIT, allow_pickle=False), p32), 'Existing P refit differs from recipe')
    else:
        np.save(c.P_REFIT, p32, allow_pickle=False)
    print(f'P refit on {len(h_a) + len(h_b)} fixation targets (v0 reproduced exactly)', flush=True)
    # ---- D features recomputed from the exact v0 target frames
    seed_experiment(42); device = torch.device('cuda')
    model, info = c.build_d(c.D_HEAD_V0); model = model.to(device)
    c.require(c.sha(c.D_HEAD_V0) == c.D_HEAD_V0_SHA, 'v0 D head changed')
    f_b = features(model, va, va.fixations, device, 'B')
    v0_maps = np.load(V0_D_MAPS, mmap_mode='r')[va.fixations]
    with torch.inference_mode():
        rep = torch.cat([model.head(f_b[i:i + 64].float().to(device)).cpu() for i in range(0, len(f_b), 64)]).numpy()
    l1 = np.abs(rep - v0_maps).sum((1, 2, 3))
    print(f'v0 D head on recomputed B features vs v0 maps: mean L1 {l1.mean():.5f}, max {l1.max():.5f}', flush=True)
    c.require(l1.max() < .05, 'Recomputed features do not reproduce v0 D maps; decode/preprocessing mismatch')
    f_a = features(model, tr, tr.fixations, device, 'A')
    X = torch.cat([f_a, f_b]); Y = torch.from_numpy(np.concatenate([h_a, h_b])).float()
    del model; torch.cuda.empty_cache()
    # ---- D head: v0 recipe, 8 epochs, A+B
    from experiments.screen_dinov2 import SpatialHead
    seed_experiment(42); head = SpatialHead().to(device); opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
    rng = torch.Generator().manual_seed(44); history = []
    for epoch in range(1, D_EPOCHS + 1):
        head.train(); total = 0.
        for batch in torch.randperm(len(X), generator=rng).split(32):
            opt.zero_grad(set_to_none=True); loss = training_kl(head(X[batch].float().to(device)), Y[batch].to(device))
            c.require(bool(torch.isfinite(loss)), 'Nonfinite loss'); loss.backward(); opt.step(); total += loss.item() * len(batch)
        history.append(dict(epoch=epoch, train_kl=total / len(X))); print(f'D refit epoch {epoch}/{D_EPOCHS} KL {total / len(X):.5f}', flush=True)
    torch.save(dict(head_state=head.state_dict(), epoch=D_EPOCHS, recipe='v0 SpatialHead, AdamW lr .001 wd .01, batch 32, KL, seed 42, 8 epochs'), c.D_REFIT)
    c.save(out / 'complete.json', dict(P_sha256=c.sha(c.P_REFIT), P_fixations=len(h_a) + len(h_b), D_head_sha256=c.sha(c.D_REFIT),
                                       D_epochs=D_EPOCHS, D_samples=len(X), D_history=history, v0_reproduction_l1_mean=float(l1.mean()),
                                       v0_reproduction_l1_max=float(l1.max()), features='recomputed from v0 target frames (fp16 storage)',
                                       dinov2=info, script_sha256=c.sha(__file__)))
    print('PASS: D and P refit on all 32 training subjects', flush=True)


K_AUG = 3   # augmented copies per training frame, plus the clean copy (training set x4)


def main_aug():
    """Augmentation-study arm for D: the same v0 head recipe trained on clean + K_AUG augmented copies of every
    v0 target frame (ClipAugment family, deterministic draws). Two heads: A only (used on slice B) and A+B (used on test)."""
    from datasets.egtea import gaze_map
    from datasets.egtea_v1 import augment_clip
    from experiments.screen_dinov2 import reference, SpatialHead
    from utils.experiment import seed_experiment, training_kl
    cfg = c.cue_cfg('aug'); out = Path(cfg['d_b']).parent; out.mkdir(parents=True, exist_ok=True)
    c.require(not Path(cfg['d_b']).exists() and not Path(cfg['d_test']).exists(), 'Augmented D heads exist; preserve them')
    c.check_partition(); tr, va = reference('train'), reference('val')
    seed_experiment(42); device = torch.device('cuda')
    model, info = c.build_d(c.D_HEAD_V0); model = model.to(device)
    n_total = (len(tr.fixations) + len(va.fixations)) * (K_AUG + 1)
    feats = np.lib.format.open_memmap(out / 'features.npy', mode='w+', dtype=np.float16, shape=(n_total, 384, 18, 18))
    heat = np.zeros((n_total, 1, 64, 64), np.float32); part = np.zeros(n_total, np.int8); ok = np.zeros(n_total, bool)
    k = 0
    with torch.inference_mode():
        for p_code, cache in ((0, tr), (1, va)):
            with (cache.path / 'samples.csv').open(newline='') as f:
                rows = list(csv.DictReader(f))
            for n, i in enumerate(cache.fixations):
                r = rows[int(i)]; c.require(int(r['row']) == int(i), 'Manifest order mismatch')
                frame = target_frame(r['clip_id'], r['frame_id'])
                xy = np.asarray(cache.gaze_xy[int(i)], np.float32)
                batch, targets = [frame], [torch.from_numpy(np.asarray(cache.heatmaps[int(i)]))]
                valid = [True]
                for copy in range(1, K_AUG + 1):
                    rng = np.random.default_rng(np.random.SeedSequence([c.AUG_SEED, 9, p_code, int(i), copy]))
                    f2, nxy, nv = augment_clip(frame[None].clone(), xy[None], np.array([True]), rng)
                    batch.append(f2[0]); valid.append(bool(nv[0]))
                    targets.append(gaze_map(nxy[0], True) if nv[0] else torch.zeros(1, 64, 64))
                x = torch.stack(batch)[:, None].to(device)              # [K+1,1,3,256,256]
                fe = model.features(x).half().cpu().numpy()
                for j in range(K_AUG + 1):
                    feats[k] = fe[j]; heat[k] = targets[j].numpy(); part[k] = p_code; ok[k] = valid[j]; k += 1
                if (n + 1) % 500 == 0 or n + 1 == len(cache.fixations):
                    print(f'{"AB"[p_code]} augmented features {n + 1}/{len(cache.fixations)}', flush=True)
    feats.flush(); c.require(k == n_total, 'Feature count mismatch'); del model; torch.cuda.empty_cache()
    X = np.load(out / 'features.npy', mmap_mode='r')

    def train(mask, path, tag):
        idx = torch.from_numpy(np.flatnonzero(mask)); seed_experiment(42)
        head = SpatialHead().to(device); opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
        rng = torch.Generator().manual_seed(44); history = []
        for epoch in range(1, D_EPOCHS + 1):
            head.train(); total = 0.
            for b in idx[torch.randperm(len(idx), generator=rng)].split(32):
                bi = np.sort(b.numpy())
                x = torch.from_numpy(np.asarray(X[bi], np.float32)).to(device); y = torch.from_numpy(heat[bi]).to(device)
                opt.zero_grad(set_to_none=True); loss = training_kl(head(x), y)
                c.require(bool(torch.isfinite(loss)), 'Nonfinite loss'); loss.backward(); opt.step(); total += loss.item() * len(bi)
            history.append(dict(epoch=epoch, train_kl=total / len(idx))); print(f'{tag} epoch {epoch}/{D_EPOCHS} KL {total / len(idx):.5f}', flush=True)
        torch.save(dict(head_state=head.state_dict(), epoch=D_EPOCHS, recipe=f'v0 SpatialHead recipe, 8 epochs, clean + {K_AUG} augmented copies'), path)
        return dict(samples=int(len(idx)), history=history, sha256=c.sha(path))
    res_a = train(ok & (part == 0), Path(cfg['d_b']), 'D-aug A only')
    res_all = train(ok, Path(cfg['d_test']), 'D-aug all 32')
    c.save(out / 'complete.json', dict(k_aug=K_AUG, total_rows=n_total, valid_rows=int(ok.sum()), head_A=res_a, head_all32=res_all,
                                       dinov2=info, script_sha256=c.sha(__file__)))
    print('PASS: augmented D heads (A only and all 32)', flush=True)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--augment', action='store_true')
    a = p.parse_args(); torch.set_num_threads(2)
    main_aug() if a.augment else main()
