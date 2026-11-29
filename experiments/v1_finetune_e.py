"""v1 add-on (2026-11-29): fine-tune the Ego4D-trained GLC (E) on EGTEA (baseline for the transfer claim:
"why not just fine-tune the transferred model?"), then use it alone, with the cues, and as a cue for GLC.
  smoke : one optimizer step on real clips; only decoder/classifier parameters may change
  train : decoder + classifier on ALL 32 official training subjects, GLC upstream 8-frame protocol, KL on
          fixation frames, AdamW 1e-4, accumulation 8, AMP (scale 128), a fixed 2 epochs (last kept; no selection)
Then: `v1_cache cache --branch Eft --set test_clean` and `v1_extra --with-eft` (cue weights by 5-fold subject
cross-validation on test, because the fine-tuned model has seen every training subject).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments import v1_common as c

OUT = c.ROOT / 'e_finetune'
CHOICE = OUT / 'choice.json'
EPOCHS, ACC, LR = 2, 8, 1e-4


def build_eft(state=None):
    model = c.build_anchor('E')
    if state is not None:
        model.load_state_dict(torch.load(state, map_location='cpu', weights_only=True)['model_state'], strict=True)
    return model.requires_grad_(False).eval()


def eft_model():
    """The chosen fine-tuned E (or the original if epoch 0 won) and its provenance."""
    c.require(CHOICE.is_file(), f'Missing {CHOICE}; run experiments.v1_finetune_e train first')
    ch = c.read(CHOICE); state = Path(ch['state']) if ch['state'] else None
    if state is not None:
        c.require(c.sha(state) == ch['state_sha256'], 'Fine-tuned E state changed')
    return build_eft(state), dict(epoch=ch['epoch'], state=ch['state'], state_sha256=ch['state_sha256'], choice_sha256=c.sha(CHOICE))


def _setup(device):
    model = c.build_anchor('E').to(device); model.enable_head_training(decoder=True); model.train()
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    c.require(params and all(n.startswith(('net.decode_block', 'net.classifier')) for n in params), 'Expected decoder/classifier-only training')
    return model, params, torch.optim.AdamW(params.values(), lr=LR), torch.amp.GradScaler('cuda', init_scale=128.)


def _loss(model, sample, device):
    from datasets.egtea_v1 import glc_input
    from utils.experiment import training_kl
    mask = sample['valid'] & (sample['gaze_type'] == 1)
    if not bool(mask.any()):
        return None
    with torch.autocast('cuda', dtype=torch.float16):
        pred = model.predict_clip(glc_input(sample).to(device))[0]          # [8,64,64] unit-mass maps
    loss = training_kl(pred[mask.to(device)][:, None].float(), sample['heatmap'][mask][:, None].to(device))
    c.require(bool(torch.isfinite(loss)), 'Nonfinite loss')
    return loss



def smoke():
    from datasets.egtea_v1 import EGTEAProtocol
    from utils.experiment import seed_experiment
    seed_experiment(42); device = torch.device('cuda')
    model, params, opt, scaler = _setup(device); before = {n: p.detach().clone() for n, p in model.named_parameters()}
    ds = EGTEAProtocol(c.split_rows('train')[:10]); t = time.time(); torch.cuda.reset_peak_memory_stats()
    loss = next(x for x in (_loss(model, ds[i], device) for i in range(len(ds))) if x is not None)
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    changed = [n for n, p in model.named_parameters() if not torch.equal(p.detach(), before[n])]
    c.require(changed and all(n in params for n in changed), f'Unexpected changed params {changed[:3]}')
    print(f'PASS: E fine-tune smoke: KL {loss.item():.4f}, {len(changed)} tensors changed, {sum(p.numel() for p in params.values())} trainable params, '
          f'{time.time() - t:.1f}s, peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB', flush=True)


def train():
    from datasets.egtea_v1 import EGTEAProtocol
    from utils.experiment import seed_experiment
    c.check_partition(); c.require(not CHOICE.exists(), f'{CHOICE} exists; preserve it')
    OUT.mkdir(parents=True, exist_ok=True); seed_experiment(42); device = torch.device('cuda')
    model, params, opt, scaler = _setup(device)
    rows = c.split_rows('train') + c.split_rows('val')          # all 32 official training subjects
    ds = EGTEAProtocol(rows); order = torch.Generator().manual_seed(42); history = []
    count, steps = 0, 0; opt.zero_grad(set_to_none=True)
    for epoch in range(1, EPOCHS + 1):
        model.train(); total, n, t0 = 0., 0, time.time()
        for idx in torch.randperm(len(ds), generator=order).tolist():
            loss = _loss(model, ds[idx], device)
            if loss is None:
                continue
            scaler.scale(loss / ACC).backward(); total += loss.item(); n += 1; count += 1
            if count % ACC == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); steps += 1
            if n % 500 == 0:
                print(f'epoch {epoch} clips {n} KL {total / n:.5f} ({(time.time() - t0) / n:.3f} s/clip)', flush=True)
        path = OUT / f'epoch{epoch}.pt'; torch.save(dict(model_state=model.state_dict(), epoch=epoch), path)
        history.append(dict(epoch=epoch, train_kl=total / max(n, 1), clips=n, steps=steps, state_sha256=c.sha(path), seconds=time.time() - t0))
        c.save(OUT / 'history.json', history); print(f'EPOCH {epoch}: KL {total / max(n, 1):.5f} ({(time.time() - t0) / 60:.0f} min)', flush=True)
    state = OUT / f'epoch{EPOCHS}.pt'
    c.save(CHOICE, dict(epoch=EPOCHS, state=str(state), state_sha256=c.sha(state), selection='none: fixed epoch count decided in advance (last kept)',
                        history=history, recipe=dict(trainable='decode_block1-4 + classifier', lr=LR, accumulation=ACC, epochs=EPOCHS,
                                                     amp_init_scale=128., loss='KL on fixation frames of the 8 protocol frames',
                                                     data=f'all 32 official training subjects ({len(rows)} clips)'),
                        script_sha256=c.sha(__file__)))
    print(f'PASS: E fine-tuned on all 32 training subjects for {EPOCHS} epochs', flush=True)


def with_eft(data, set_name):
    """Eft and Eft-flip maps aligned to data's fixation frames, after label checks against the T cache."""
    out = c.CACHE / set_name; comp = c.read(out / 'Eft_complete.json')
    c.require(comp['heatmap_stream_sha256'] == data.info['T']['complete']['heatmap_stream_sha256'], 'Eft heatmaps differ from T cache')
    z = np.load(out / 'Eft_labels.npz', allow_pickle=False)
    c.require(np.array_equal(z['clip_id'], data.labels['clip_id']) and np.array_equal(z['valid'], data.labels['valid']), 'Eft labels differ')
    for name, key in (('Eft.npy', 'maps_sha256'), ('Eft_flip.npy', 'flip_sha256')):
        c.require(c.sha(out / name) == comp[key], f'{set_name}/{name} changed')
    load = lambda name: torch.from_numpy(np.ascontiguousarray(np.load(out / name, mmap_mode='r').reshape(data.n_clips * 8, 64, 64)[data.flat]))
    return load('Eft.npy'), load('Eft_flip.npy')



if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('stage', choices=['smoke', 'train'])
    a = p.parse_args(); torch.set_num_threads(2)
    {'smoke': smoke, 'train': train}[a.stage]()
