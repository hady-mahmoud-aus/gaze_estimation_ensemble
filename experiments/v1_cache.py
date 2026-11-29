"""v1 branch caches on the GLC upstream protocol, smoke checks and FP16 deployment measurement.
Run from repository root (CUDA):
  python -m experiments.v1_cache self-test
  python -m experiments.v1_cache smoke
  python -m experiments.v1_cache cache --branch T --set B_clean      # branches T,E,S,D; sets B_clean,B_aug,test_clean,test_aug
  python -m experiments.v1_cache deploy                               # after v1_fusion fit (+ refits)
B sets use the part-A-trained cue models; test sets use the all-32 refit cue models.
Test caches store maps only; nothing is scored here for test sets.
"""
import argparse
import hashlib
import time

import numpy as np
import torch

from experiments import v1_common as c


def model_for(branch, stage, device):
    if branch == 'Eft':      # Ego4D GLC fine-tuned on part A (same model for B and test; no all-32 refit)
        from experiments.v1_finetune_e import eft_model
        model, info = eft_model()
        return model.to(device), info
    if branch in c.ANCHORS:
        ck = c.anchor_checkpoint(branch)
        return c.build_anchor(branch).to(device), dict(checkpoint=str(ck), checkpoint_sha256=c.sha(ck))
    cues = 'aug' if branch in ('Sa', 'Da') else 'clean'
    if branch in ('S', 'Sa'):
        variant, path = c.s_model_for(stage, cues)
        return c.build_s(variant, path).to(device), dict(variant=variant, cues=cues, state=str(path) if path else None,
                                                          state_sha256=c.sha(path) if path else None, choice_sha256=c.sha(c.cue_cfg(cues)['choice']))
    if branch in ('D', 'Da'):
        head = c.d_head_for(stage, cues); model, info = c.build_d(head)
        return model.to(device), dict(head=str(head), head_sha256=c.sha(head), cues=cues, **info)
    raise ValueError(branch)


def branch_maps(branch, model, sample, device):
    if branch in c.ANCHORS or branch == 'Eft':
        return c.anchor_maps(model, sample, device)
    if branch in ('S', 'Sa'):
        return c.s_maps(model, sample, device)
    return c.d_maps(model, sample, device), None


def cache(branch, set_name):
    from datasets.egtea_v1 import EGTEAProtocol
    from utils.experiment import seed_experiment
    from utils.metrics import GazeMetrics
    split, aug, code = c.SETS[set_name]; stage = 'test' if set_name.startswith('test') else 'B'
    hashes = c.check_partition(); rows = c.split_rows(split); n = len(rows)
    out = c.CACHE / set_name; out.mkdir(parents=True, exist_ok=True)
    c.require(not (out / f'{branch}_complete.json').exists(), f'{set_name}/{branch} already complete; preserve it')
    seed_experiment(42); device = torch.device('cuda')
    model, info = model_for(branch, stage, device)
    flip = branch not in ('D', 'Da')
    config = dict(branch=branch, set=set_name, stage=stage, split=split, rows=n, split_sha256=hashes[split], augment_seed=aug, set_code=code,
                  protocol='GLC upstream: first 64 frames, 8 at linspace(0,63,8).long(), all scored; S causal 32-frame windows',
                  flip_tta=flip, model=info, script_sha256=c.sha(__file__), dataset_sha256=c.sha('datasets/egtea_v1.py'),
                  common_sha256=c.sha(c.__file__), torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0))
    c.save(out / f'{branch}_config.json', config)
    mm = lambda name: np.lib.format.open_memmap(out / name, mode='w+', dtype=np.float32, shape=(n, 8, 64, 64))
    maps = mm(f'{branch}.npy'); fmaps = mm(f'{branch}_flip.npy') if flip else None
    heat = mm('heatmaps.npy') if branch == 'T' else None
    xy = np.zeros((n, 8, 2), np.float32); valid = np.zeros((n, 8), bool); kind = np.zeros((n, 8), np.int64); fid = np.zeros((n, 8), np.int64)
    stream = hashlib.sha256(); metric = GazeMetrics() if stage == 'B' else None
    ds = EGTEAProtocol(rows, augment_seed=aug, set_code=code); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for i in range(n):
            s = ds[i]; c.require(s['clip_id'] == rows[i], 'Row order mismatch')
            p, pf = branch_maps(branch, model, s, device); c.check_maps(p); maps[i] = p.numpy()
            if flip:
                c.check_maps(pf); fmaps[i] = pf.numpy()
            hm = s['heatmap'].numpy().astype(np.float32); stream.update(hm.tobytes())
            if heat is not None:
                heat[i] = hm
            xy[i], valid[i], kind[i], fid[i] = s['gaze_xy'].numpy(), s['valid'].numpy(), s['gaze_type'].numpy(), s['frame_ids'].numpy()
            if metric is not None:
                metric.update(p[:, None], s['heatmap'][:, None], s['gaze_xy'], s['valid'], s['gaze_type'])
            if (i + 1) % 50 == 0 or i + 1 == n:
                rate = (time.time() - t0) / (i + 1)
                print(f'{set_name}/{branch}: {i + 1}/{n}  {rate:.2f} s/clip  ETA {rate * (n - i - 1) / 60:.1f} min', flush=True)
    for a in (maps, fmaps, heat):
        if a is not None:
            a.flush()
    np.savez(out / f'{branch}_labels.npz', clip_id=np.array(rows), gaze_xy=xy, valid=valid, gaze_type=kind, frame_ids=fid)
    del maps, fmaps, heat
    complete = dict(rows=n, valid_frames=int(valid.sum()), fixation_frames=int((valid & (kind == 1)).sum()),
                    maps_sha256=c.sha(out / f'{branch}.npy'), flip_sha256=c.sha(out / f'{branch}_flip.npy') if flip else None,
                    labels_sha256=c.sha(out / f'{branch}_labels.npz'), heatmap_stream_sha256=stream.hexdigest(),
                    heatmaps_sha256=c.sha(out / 'heatmaps.npy') if branch == 'T' else None,
                    seconds_per_clip=(time.time() - t0) / n, peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
    if metric is not None:
        r = metric.compute(); complete['b_adaptive_f1_plain'] = r['adaptive_f1']
        print(f'{set_name}/{branch} plain-map adaptive F1 on B: {100 * r["adaptive_f1"]:.3f}%', flush=True)
    c.save(out / f'{branch}_complete.json', complete)
    print(f'PASS: cached {set_name}/{branch} ({complete["fixation_frames"]} fixation frames)', flush=True)


def smoke():
    from datasets.egtea_v1 import EGTEAProtocol, protocol_indices
    from experiments.v1_train_s import evaluate  # noqa: F401  (import check)
    c.check_partition(); device = torch.device('cuda'); rows = c.split_rows('val')[:3]
    ds, da = EGTEAProtocol(rows), EGTEAProtocol(rows, augment_seed=c.AUG_SEED, set_code=1)
    s = ds[0]; a1, a2 = da[0], da[0]
    c.require(torch.equal(a1['frames'], a2['frames']) and torch.equal(a1['valid'], a2['valid']), 'Augmentation not deterministic')
    c.require(s['heatmap'].shape == (8, 64, 64) and s['frames'].shape[1:] == (3, 256, 256), 'Bad sample shapes')
    print('sample:', s['clip_id'], 'scored', s['scored'].tolist(), 'valid', s['valid'].tolist(), 'types', s['gaze_type'].tolist(), flush=True)
    builders = [('T', lambda: c.build_anchor('T')), ('E', lambda: c.build_anchor('E')),
                ('S_stretched', lambda: c.build_s('stretched')), ('S_letterbox', lambda: c.build_s('letterbox')),
                ('D_v0', lambda: c.build_d(c.d_head_for('B'))[0])]
    est = {}
    for name, build in builders:
        m = build().to(device); torch.cuda.reset_peak_memory_stats(); times = []
        with torch.inference_mode():
            for i in range(len(ds)):
                x = ds[i]; t = time.time()
                p, pf = branch_maps(name[0], m, x, device); torch.cuda.synchronize(); times.append(time.time() - t)
                c.check_maps(p)
                if pf is not None:
                    c.check_maps(pf)
        l1 = float((p - pf).abs().sum((-2, -1)).mean()) if pf is not None else None
        est[name] = float(np.mean(times[1:]))
        print(f'{name:12s}: {est[name]:.3f} s/clip (GPU part), peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB'
              + (f', plain-vs-flip map L1 {l1:.3f}' if l1 is not None else ''), flush=True)
        del m; torch.cuda.empty_cache()
    t = time.time(); [ds[i] for i in range(len(ds))]; dec = (time.time() - t) / len(ds)
    print(f'decode+labels: {dec:.3f} s/clip', flush=True)
    per = lambda b: dec + est[b]
    total = (1660 * 2 + 2021 * 2) * (per('T') + per('E') + per('D_v0') + per('S_letterbox')) / 3600
    print(f'Rough total caching estimate (4 sets, T+E+D+S): {total:.1f} h (single job)', flush=True)
    c.require(protocol_indices(400).tolist() == [0, 9, 18, 27, 36, 45, 54, 63], 'Protocol index mismatch')
    print('PASS: v1 smoke (protocol sample, deterministic augmentation, all branches finite unit-mass maps)', flush=True)


# ---------------------------------------------------------------- deployment (FP16) measurement
def deploy(n_profile=24, warmup=4):
    from experiments import v1_fusion as fu
    from experiments import screen_compression as sc, complete_compression as cc
    from datasets.egtea_v1 import EGTEAProtocol
    from utils.experiment import seed_experiment
    lock = c.read(c.LOCK); seed_experiment(42); device = torch.device('cuda'); out = c.ROOT / 'deploy'
    (out / 'weights').mkdir(parents=True, exist_ok=False)
    test = fu.SetData('test_clean'); fu.verify_refit(test.info); P, _ = c.p_map_for('test')
    used = int(torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 2**20
    print(f'GPU memory in use before deploy (other processes included): {used:.0f} MiB; run deploy alone for clean device numbers', flush=True)
    specs = {'T': lock['anchor_alone']['T'], 'T_final': lock['final']['T'], 'E_final': lock['final']['E']}
    s_variant, s_path = c.s_model_for('test')

    def build(kind, fmt):
        if kind in c.ANCHORS:
            m = c.build_anchor(kind)
        elif kind == 'S':
            m = c.build_s(s_variant, s_path)
        else:
            m = c.build_d(c.d_head_for('test'))[0]
        path = out / 'weights' / f'{kind}_{fmt}.pt'
        if fmt == 'amp':        # FP32 weights, FP16 autocast (the cached/test configuration)
            torch.save(m.state_dict(), path); size = path.stat().st_size
        elif kind == 'S':
            payload, _ = cc.pack_s(m, 'fp16'); torch.save(payload, path); cc.restore(m, torch.load(path, map_location='cpu', weights_only=True), True); size = path.stat().st_size
        else:
            size = sc.serialize_reload(m, 'fp16', path)['file_bytes']
        return m.eval().requires_grad_(False), size

    def components(models, sample, need):
        from datasets.egtea_v1 import glc_input
        comp = {}
        if 'Af' in need:
            a, af = c.anchor_maps(models['A'], sample, device); comp['A'], comp['Af'] = a, af
        elif 'A' in need:   # no anchor flip pass when the spec does not use it (keeps timing honest)
            comp['A'] = c._amp(models['A'].predict_clip, glc_input(sample).to(device))[0].cpu(); comp['Af'] = comp['A']
        if need & {'S', 'Sf'}:
            s, sf = c.s_maps(models['S'], sample, device, flip='Sf' in need); comp['S'], comp['Sf'] = s, sf if sf is not None else s
        if 'D' in need:
            comp['D'] = c.d_maps(models['D'], sample, device)
        comp['P'] = P
        return comp

    report = dict(lock_sha256=c.sha(c.LOCK), profile_clips=n_profile, warmup=warmup, configs={})
    rows = c.split_rows('test'); prof_idx = np.linspace(0, len(rows) - 1, n_profile + warmup).round().astype(int)
    ds = EGTEAProtocol(rows)
    sub = sorted({i for i in range(len(rows)) if i % 4 == 0})                       # 25% test subset for the FP16 accuracy check
    for name, spec in specs.items():
        anchor = 'T' if name.startswith('T') else 'E'; need = fu.needed(spec)
        for fmt in ('amp', 'fp16'):
            models, sizes = {}, {}
            for k, kind in (('A', anchor), ('S', 'S'), ('D', 'D')):
                if (k == 'A') or (k == 'S' and need & {'S', 'Sf'}) or (k == 'D' and 'D' in need):
                    models[k], sizes[kind] = build(kind, fmt); models[k].to(device)
            net = fu.load_net(spec).to(device) if spec['type'] == 'learned' else None
            torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            model_ms, e2e_ms, device_peak = [], [], 0.
            with torch.inference_mode():
                for j, i in enumerate(prof_idx):
                    torch.cuda.synchronize(); t0 = time.perf_counter(); sample = ds[int(i)]; t1 = time.perf_counter()
                    comp = components(models, sample, need)
                    fused = fu.apply_spec(spec, {k: v.to(device) for k, v in comp.items()}, net); torch.cuda.synchronize(); t2 = time.perf_counter()
                    free, total = torch.cuda.mem_get_info(); device_peak = max(device_peak, (total - free) / 2**20)
                    if j >= warmup:
                        model_ms.append((t2 - t1) * 1e3); e2e_ms.append((t2 - t0) * 1e3)
            entry = dict(format=fmt, components=sorted(need), file_bytes=sizes, total_file_mib=sum(sizes.values()) / 2**20,
                         parameters=sum(sum(p.numel() for p in m.parameters()) for m in models.values()),
                         peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20, device_used_peak_mib=device_peak,
                         model_ms_mean=float(np.mean(model_ms)), e2e_ms_mean=float(np.mean(e2e_ms)), e2e_ms_p95=float(np.percentile(e2e_ms, 95)),
                         note='per clip = 8 scored frames incl. all needed passes and flips; model_ms includes CPU-side window assembly')
            if fmt == 'fp16':      # accuracy on a fixed 25% test subset, FP16 vs cached AMP maps of the same frames
                comp_all = test.components(anchor, P)
                keep = np.flatnonzero(np.isin(test.flat // 8, sub)); fused16 = []
                with torch.inference_mode():
                    for i in sub:
                        sample = ds[i]; m = test.mask[i]
                        if not m.any():
                            continue
                        comp = components(models, sample, need)
                        f = fu.apply_spec(spec, {k: v.to(device) for k, v in comp.items()}, net).float().cpu()
                        fused16.append(f[torch.as_tensor(m)])
                fused16 = torch.cat(fused16); amp = fu.spec_maps(spec, comp_all, device)[torch.as_tensor(keep)]
                c.require(len(fused16) == len(keep), 'FP16 subset frame count mismatch')
                gt = test.gt[torch.as_tensor(keep)].to(device)
                curve = lambda x: c.f1_curve(c.pr_frames(x.to(device), gt).sum(0), len(keep)).cpu().numpy()
                c16, c32 = curve(fused16), curve(amp); j = fu.th_index(spec['threshold'])
                entry.update(subset_frames=int(len(keep)), subset_adaptive_f1_fp16=float(c16.max()), subset_adaptive_f1_amp=float(c32.max()),
                             subset_fixed_f1_fp16=float(c16[j]), subset_fixed_f1_amp=float(c32[j]),
                             subset_delta_fixed_pp=float(100 * (c16[j] - c32[j])))
            report['configs'][f'{name}:{fmt}'] = entry
            print(f'{name}:{fmt} {entry["total_file_mib"]:.1f} MiB files, {entry["parameters"] / 1e6:.1f}M params, peak alloc {entry["peak_allocated_mib"]:.0f} MiB, '
                  f'device {entry["device_used_peak_mib"]:.0f} MiB, model {entry["model_ms_mean"]:.0f} ms, E2E {entry["e2e_ms_mean"]:.0f} ms/clip'
                  + (f', FP16-AMP fixed F1 {entry["subset_delta_fixed_pp"]:+.3f} pp' if fmt == 'fp16' else ''), flush=True)
            for m in models.values():
                m.cpu()
            del models; torch.cuda.empty_cache()
    c.save(out / 'deploy.json', report)
    print(f'PASS: deployment measurements at {out / "deploy.json"}', flush=True)


def self_test():
    from experiments import v1_fusion, v1_train_s
    v1_train_s.self_test(); v1_fusion.self_test()
    print('PASS: v1_cache self-test (all v1 synthetic checks)', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['self-test', 'smoke', 'cache', 'deploy'])
    p.add_argument('--branch', choices=['T', 'E', 'S', 'D', 'Sa', 'Da', 'Eft']); p.add_argument('--set', dest='set_name', choices=list(c.SETS))
    a = p.parse_args(); torch.set_num_threads(2)
    if a.stage == 'cache':
        c.require(a.branch and a.set_name, '--branch and --set are required for cache')
        cache(a.branch, a.set_name)
    else:
        {'self-test': self_test, 'smoke': smoke, 'deploy': deploy}[a.stage]()
