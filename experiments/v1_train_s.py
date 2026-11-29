"""v1 ViNet-S: fine-tune on part A, choose the S version on slice B, refit on all 32 subjects.
Run from repository root:
  python -m experiments.v1_train_s self-test     # CPU synthetic checks
  python -m experiments.v1_train_s smoke         # one real optimizer step (CUDA)
  python -m experiments.v1_train_s run           # frozen variants + fine-tune on A, choice on B subset
  python -m experiments.v1_train_s refit         # re-fine-tune on A+B (all 32) with the chosen epoch count
Never reads the test split.
"""
import argparse
import hashlib
import shutil
import time

import numpy as np
import torch

from experiments import v1_common as c

OUT = c.ROOT / 's_finetune'
OUT_AUG = c.ROOT / 's_finetune_aug'
RECIPE = dict(variant='letterbox', trainable='decoder only', loss='KL', optimizer='AdamW', lr=1e-4, accumulation=8,
              epochs=3, amp_init_scale=128., seed=42, augmentation='none',
              target='one random fixation protocol frame per clip per epoch; causal 32-frame window')
RECIPE_AUG = dict(RECIPE, augmentation='clip-consistent ClipAugment family per sample (rotation +-8 deg, shift +-4%, flip p .5, '
                  'brightness gain .85-1.15/offset +-.06, directional blur p .25, lower-field occlusion p .2); '
                  'draw seeded by (4242, epoch, clip index); gaze transformed, samples leaving the frame skipped')


def b_subset():
    """Fixed subject-stratified 25% of slice B (every 4th clip per subject, sorted)."""
    rows = sorted(c.split_rows('val')); by = {}
    for r, s in zip(rows, c.subjects_of(rows)):
        by.setdefault(s, []).append(r)
    return [r for s in sorted(by) for i, r in enumerate(by[s]) if i % 4 == 0]


def rows_sha(rows):
    return hashlib.sha256('\n'.join(rows).encode()).hexdigest()


def evaluate(model, rows, device):
    from datasets.egtea_v1 import EGTEAProtocol
    from utils.metrics import GazeMetrics
    ds = EGTEAProtocol(rows); metric = GazeMetrics(); model.eval()
    with torch.inference_mode():
        for i in range(len(ds)):
            s = ds[i]; p, _ = c.s_maps(model, s, device, flip=False); c.check_maps(p)
            metric.update(p[:, None], s['heatmap'][:, None], s['gaze_xy'], s['valid'], s['gaze_type'])
            if (i + 1) % 100 == 0 or i + 1 == len(ds):
                print(f'  eval {i + 1}/{len(ds)}', flush=True)
    r = metric.compute(); c.require(r['evaluated_frames'] > 0, 'No fixation frames')
    return {k: r[k] for k in ('adaptive_f1', 'precision', 'recall', 'threshold', 'evaluated_frames', 'kl', 'nss', 'auc_j')}


def _setup(device):
    model = c.build_s('letterbox').to(device); model.enable_head_training(); model.train()
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    c.require(params and all(n.startswith('net.decoder.') for n in params), 'Expected decoder-only training')
    opt = torch.optim.AdamW(params.values(), lr=RECIPE['lr'])
    scaler = torch.amp.GradScaler('cuda', init_scale=RECIPE['amp_init_scale'])
    return model, params, opt, scaler


def _loss(model, video, target, device):
    from utils.experiment import training_kl
    with torch.autocast('cuda', dtype=torch.float16):
        pred = model(video[None].to(device))
    loss = training_kl(pred.float(), target[None].to(device))
    c.require(bool(torch.isfinite(loss)), 'Nonfinite loss')
    return loss


def finetune(rows, epochs, out, eval_rows=None, augment=False):
    from datasets.egtea_v1 import EGTEAProtocol
    from utils.experiment import seed_experiment
    recipe = RECIPE_AUG if augment else RECIPE
    seed_experiment(RECIPE['seed']); device = torch.device('cuda')
    model, params, opt, scaler = _setup(device)
    ds = EGTEAProtocol(rows)
    order = torch.Generator().manual_seed(RECIPE['seed']); pick = torch.Generator().manual_seed(RECIPE['seed'] + 1)
    out.mkdir(parents=True, exist_ok=False)
    c.save(out / 'config.json', dict(recipe=recipe, epochs=epochs, rows=len(rows), rows_sha256=rows_sha(rows),
                                     trainable_parameters=sum(p.numel() for p in params.values()),
                                     script_sha256=c.sha(__file__), torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0)))
    history, count, steps, skipped = [], 0, 0, 0
    opt.zero_grad(set_to_none=True); torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, epochs + 1):
        model.train(); total, n, t0 = 0., 0, time.time()
        for idx in torch.randperm(len(ds), generator=order).tolist():
            rng = np.random.default_rng(np.random.SeedSequence([c.AUG_SEED, epoch, idx])) if augment else None
            item = ds.train_item(idx, pick, aug_rng=rng)
            if item is None:
                continue
            video, target, _ = item
            loss = _loss(model, video, target, device)
            scaler.scale(loss / RECIPE['accumulation']).backward()
            total += loss.item(); n += 1; count += 1
            if count % RECIPE['accumulation'] == 0:
                scale = scaler.get_scale(); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); steps += 1
                skipped += int(scaler.get_scale() < scale)
            if n % 500 == 0:
                print(f'epoch {epoch} samples {n} KL {total / n:.5f} ({(time.time() - t0) / n:.3f} s/sample)', flush=True)
        rec = dict(epoch=epoch, train_kl=total / max(n, 1), samples=n, optimizer_steps=steps, skipped_steps=skipped,
                   seconds=time.time() - t0, peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
        torch.save(dict(model_state=model.state_dict(), epoch=epoch, recipe=recipe), out / f'epoch{epoch}.pt')
        rec['state_sha256'] = c.sha(out / f'epoch{epoch}.pt')
        if eval_rows is not None:
            rec['b_subset'] = evaluate(model, eval_rows, device)
        history.append(rec); c.save(out / 'history.json', history)
        print(f'EPOCH {epoch}: KL {rec["train_kl"]:.5f}' + (f' | B-subset F1 {100 * rec["b_subset"]["adaptive_f1"]:.3f}%' if eval_rows else ''), flush=True)
    return history


def run(augment=False):
    cfg = c.cue_cfg('aug' if augment else 'clean'); out = OUT_AUG if augment else OUT
    c.check_partition(); device = torch.device('cuda'); sub = b_subset()
    c.require(not cfg['choice'].exists(), f'{cfg["choice"]} already exists; preserve it')
    print(f'B subset: {len(sub)} clips', flush=True)
    scores = {}
    if not augment:   # the augmented arm only chooses among its own fine-tuned epochs (frozen variants are scored in the clean arm)
        for v in ('stretched', 'letterbox'):
            m = c.build_s(v).to(device); scores[v] = evaluate(m, sub, device); del m; torch.cuda.empty_cache()
            print(f'frozen {v}: F1 {100 * scores[v]["adaptive_f1"]:.3f}%', flush=True)
    hist = finetune(c.split_rows('train'), RECIPE['epochs'], out, eval_rows=sub, augment=augment)
    for h in hist:
        scores[f'finetuned_e{h["epoch"]}'] = h['b_subset']
    best = max(scores, key=lambda k: scores[k]['adaptive_f1'])  # ties keep earlier (frozen first)
    ft = best.startswith('finetuned')
    epochs = int(best.split('_e')[1]) if ft else 0
    state = out / f'epoch{epochs}.pt' if ft else None
    choice = dict(variant='finetuned' if ft else best, epochs=epochs, state=str(state) if state else None,
                  state_sha256=c.sha(state) if state else None, augmented=augment,
                  selection='adaptive F1 on fixed subject-stratified 25% of slice B, all 8 protocol frames, S alone',
                  b_subset_clips=len(sub), b_subset_sha256=rows_sha(sub), scores=scores, recipe=RECIPE_AUG if augment else RECIPE,
                  script_sha256=c.sha(__file__))
    c.save(cfg['choice'], choice)
    print('S CHOICE' + (' (augmented)' if augment else '') + ':', best, '| scores:', {k: round(100 * v['adaptive_f1'], 3) for k, v in scores.items()}, flush=True)
    print('PASS: S fine-tune and choice', flush=True)


def refit(augment=False):
    cues = 'aug' if augment else 'clean'; cfg = c.cue_cfg(cues)
    ch = c.s_choice(cues); target = cfg['s_refit']; out = target.parent
    if ch['variant'] != 'finetuned':
        c.save(out / 'skipped.json', dict(reason=f'chosen S variant is frozen ({ch["variant"]}); nothing to refit'))
        print('SKIP: frozen S chosen; no refit needed', flush=True); return
    c.check_partition()
    rows = c.split_rows('train') + c.split_rows('val')
    hist = finetune(rows, ch['epochs'], out, augment=augment)
    shutil.copyfile(out / f'epoch{ch["epochs"]}.pt', target)
    c.save(out / 'complete.json', dict(epochs=ch['epochs'], rows=len(rows), subjects=32, augmented=augment,
                                       choice_sha256=c.sha(cfg['choice']), state_sha256=c.sha(target), history=hist))
    print('PASS: S refit on all 32 training subjects' + (' (augmented)' if augment else ''), flush=True)


def smoke():
    from datasets.egtea_v1 import EGTEAProtocol
    from utils.experiment import seed_experiment
    seed_experiment(42); device = torch.device('cuda')
    model, params, opt, scaler = _setup(device)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    ds = EGTEAProtocol(c.split_rows('train')[:20]); g = torch.Generator().manual_seed(0)
    item = next(x for x in (ds.train_item(i, g) for i in range(len(ds))) if x is not None)
    video, target, ident = item
    c.require(video.shape == (32, 3, 256, 256), f'Bad window {tuple(video.shape)}')
    torch.cuda.reset_peak_memory_stats(); t = time.time()
    loss = _loss(model, video, target, device); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    changed = [n for n, p in model.named_parameters() if not torch.equal(p.detach(), before[n])]
    c.require(changed and all(n.startswith('net.decoder.') for n in changed), f'Unexpected changed params {changed[:3]}')
    print(f'PASS: S smoke {ident}: KL {loss.item():.4f}, {len(changed)} decoder tensors changed, '
          f'{time.time() - t:.2f}s, peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB', flush=True)


def self_test():
    from datasets import egtea_v1
    from models import vinet_s_letterbox
    egtea_v1.self_test(); vinet_s_letterbox.self_test(); c.self_test()
    print('PASS: v1_train_s self-test', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['self-test', 'smoke', 'run', 'refit'])
    p.add_argument('--augment', action='store_true', help='augmentation-study arm: train S with clip-consistent augmentation')
    a = p.parse_args(); torch.set_num_threads(2)
    {'self-test': self_test, 'smoke': smoke, 'run': lambda: run(a.augment), 'refit': lambda: refit(a.augment)}[a.stage]()
