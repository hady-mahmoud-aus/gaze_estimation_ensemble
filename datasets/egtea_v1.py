"""EGTEA Gaze+ loader for the v1 protocol, matching GLC upstream test sampling.

GLC (BolinLai/GLC, egtea_gaze.py + decoder.py, EGTEA config): one view per clip,
window of 64 source frames from the clip start, 8 frames at linspace(0,63,8).long()
= [0,9,18,27,36,45,54,63] (clamped to the last frame for short clips), short side
256 + centre crop 256, labels at local index + clip_start - 1, all 8 frames scored.
Every branch is evaluated on exactly these 8 frames. ViNet-S receives a causal
32-frame window ending at each scored frame (earlier frames repeat frame 0).

Existing v0 modules are reused, not modified (v0 provenance gates hash them).
"""
from pathlib import Path

import cv2
import numpy as np
import torch

from datasets.egtea import (read_split, frame_bounds, crop_geometry, crop_gaze, gaze_map,
                            parse_gaze, annotation_path)
from datasets.augmentation import affine_clip, affine_gaze

ROOT = Path('data/egtea')
WINDOW, NUM, S_LEN, SIZE = 64, 8, 32, 256


def protocol_indices(n):
    """GLC upstream test frame indices within a clip of n decoded frames."""
    if n < 1:
        raise ValueError('Empty clip')
    return torch.linspace(0, WINDOW - 1, NUM).long().clamp(max=n - 1).numpy()


def s_window(k):
    """Causal 32-frame ViNet-S window ending at local frame k."""
    return np.maximum(0, int(k) - np.arange(S_LEN - 1, -1, -1))


def subject(row):
    return Path(row).parent.name.split('-')[0]


class _Labels:
    def __init__(self, root):
        self.root, self.cache = Path(root), {}

    def __call__(self, session):
        if session not in self.cache:
            p = self.root / 'parsed_gaze' / f'{session}.npy'
            self.cache[session] = (np.load(p, allow_pickle=False) if p.exists()
                                   else parse_gaze(annotation_path(self.root, session)))
            if len(self.cache) > 32:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[session]


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if n < 1 or abs(fps - 24) > .2 or min(w, h) < 1:
        cap.release()
        raise RuntimeError(f'Unexpected video metadata: {path}: {n} frames, {fps} fps, {w}x{h}')
    return cap, n, w, h


def read_frames(cap, first, last, keep, w, h):
    """Decode frames first..last sequentially (seek only if first > 0); return uint8 RGB crops."""
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    out = {}
    for idx in range(first, last + 1):
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f'Decode failed at frame {idx}')
        if bgr.shape[:2] != (h, w):
            raise RuntimeError('Decoded frame size differs from container metadata')
        if idx in keep:
            nw, nh, l, t = crop_geometry(w, h, SIZE)
            out[idx] = cv2.cvtColor(cv2.resize(bgr, (nw, nh)), cv2.COLOR_BGR2RGB)[t:t + SIZE, l:l + SIZE].copy()
    return out


def frame_labels(labels, start, local, w, h):
    """Per scored frame: crop-normalized xy, validity (tracked fixation/saccade inside crop), type, global id."""
    gi = np.asarray(local, dtype=np.int64) + start - 1
    xy = np.full((len(gi), 2), np.nan, np.float32)
    valid = np.zeros(len(gi), bool); kind = np.zeros(len(gi), np.int64)
    for j, g in enumerate(gi):
        lab = labels[g] if g < len(labels) else np.array([np.nan, np.nan, 0])
        p = crop_gaze(lab[:2], w, h).astype(np.float32)
        xy[j] = p; kind[j] = int(lab[2])
        valid[j] = bool(lab[2] in (1, 2) and np.isfinite(p).all() and ((p >= 0) & (p < 1)).all())
    return xy, valid, kind, gi


def augment_clip(frames, xy, valid, rng):
    """Same transform family and draw order as datasets.augmentation.ClipAugment,
    applied jointly to all frames and all 8 gaze points of a clip."""
    _, _, h, w = frames.shape
    matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), rng.uniform(-8, 8), 1.0)
    matrix[:, 2] += [rng.uniform(-.04, .04) * w, rng.uniform(-.04, .04) * h]
    if rng.random() < .5:
        flip = np.array([[-1., 0., w - 1], [0., 1., 0.], [0., 0., 1.]])
        matrix = (np.vstack([matrix, [0., 0., 1.]]) @ flip)[:2]
    frames, _, _ = affine_clip(frames, np.zeros(2, np.float32), False, matrix)
    xy, valid = xy.copy(), valid.copy()
    for j in range(len(xy)):
        xy[j], valid[j] = affine_gaze(xy[j], bool(valid[j]), matrix, h, w)
    frames = (frames * float(rng.uniform(.85, 1.15)) + float(rng.uniform(-.06, .06))).clamp(0, 1)
    if rng.random() < .25:
        k = int(rng.choice([3, 5, 7])); direction = int(rng.integers(4))
        kernel = np.zeros((k, k), np.float32)
        ends = [((0, k // 2), (k - 1, k // 2)), ((k // 2, 0), (k // 2, k - 1)), ((0, 0), (k - 1, k - 1)), ((0, k - 1), (k - 1, 0))]
        cv2.line(kernel, *ends[direction], 1.0, 1); kernel /= kernel.sum()
        rgb = frames.permute(0, 2, 3, 1).contiguous().numpy()
        frames = torch.from_numpy(np.stack([cv2.filter2D(f, -1, kernel, borderType=cv2.BORDER_REFLECT_101) for f in rgb])).permute(0, 3, 1, 2).contiguous()
    if rng.random() < .20:
        ow = max(1, int(w * rng.uniform(.10, .22))); oh = max(1, int(h * rng.uniform(.10, .25)))
        x = int(rng.integers(0, w - ow + 1)); y = int(rng.integers(max(0, h // 2 - oh), h - oh + 1))
        fill = rng.uniform(.05, .35, 3).astype(np.float32)
        frames[:, :, y:y + oh, x:x + ow] = torch.from_numpy(fill).view(1, 3, 1, 1)
    return frames.clamp(0, 1), xy, valid


class EGTEAProtocol:
    """rows: clip paths. augment_seed: None (clean) or int (deterministic per clip index).
    __getitem__ returns all 8 protocol frames; train_item returns one random fixation frame."""
    def __init__(self, rows, root=ROOT, augment_seed=None, set_code=0):
        self.rows, self.root = list(rows), Path(root)
        self.labels = _Labels(root); self.augment_seed, self.set_code = augment_seed, set_code

    def __len__(self):
        return len(self.rows)

    def rng(self, i):
        return np.random.default_rng(np.random.SeedSequence([int(self.augment_seed), int(self.set_code), int(i)]))

    def __getitem__(self, i):
        row = self.rows[i]; start, _ = frame_bounds(row)
        cap, n, w, h = open_video(self.root / 'cropped_clips' / row)
        try:
            scored = protocol_indices(n); last = int(scored.max())
            frames = read_frames(cap, 0, last, set(range(last + 1)), w, h)
        finally:
            cap.release()
        arr = torch.from_numpy(np.stack([frames[k] for k in range(last + 1)])).permute(0, 3, 1, 2).float() / 255
        xy, valid, kind, gi = frame_labels(self.labels(Path(row).parent.name), start, scored, w, h)
        if self.augment_seed is not None:
            arr, xy, valid = augment_clip(arr, xy, valid, self.rng(i))
        heat = torch.stack([gaze_map(xy[j], bool(valid[j]))[0] for j in range(NUM)])
        return dict(frames=arr, scored=torch.as_tensor(scored), gaze_xy=torch.as_tensor(xy), valid=torch.as_tensor(valid),
                    gaze_type=torch.as_tensor(kind), heatmap=heat, clip_id=row, frame_ids=torch.as_tensor(gi), subject=subject(row))

    def train_item(self, i, generator, aug_rng=None):
        """Training sample for ViNet-S: random fixation protocol position, causal window only.
        aug_rng (numpy Generator) applies one clip-consistent augmentation draw; samples whose
        transformed gaze leaves the frame are skipped (None)."""
        row = self.rows[i]; start, _ = frame_bounds(row)
        cap, n, w, h = open_video(self.root / 'cropped_clips' / row)
        try:
            scored = protocol_indices(n)
            xy, valid, kind, gi = frame_labels(self.labels(Path(row).parent.name), start, scored, w, h)
            ok = np.flatnonzero(valid & (kind == 1))
            if not len(ok):
                return None
            j = int(ok[int(torch.randint(len(ok), (1,), generator=generator).item())])
            win = s_window(scored[j])
            frames = read_frames(cap, int(win.min()), int(scored[j]), set(win.tolist()), w, h)
        finally:
            cap.release()
        video = torch.from_numpy(np.stack([frames[int(t)] for t in win])).permute(0, 3, 1, 2).float() / 255
        target = xy[j]
        if aug_rng is not None:
            video, nxy, nvalid = augment_clip(video, xy[j:j + 1], np.array([True]), aug_rng)
            if not nvalid[0]:
                return None
            target = nxy[0]
        return video, gaze_map(target, True), (row, int(gi[j]))


def glc_input(sample):
    return sample['frames'][sample['scored']].unsqueeze(0)          # [1,8,3,256,256]


def s_inputs(sample):
    return torch.stack([sample['frames'][torch.as_tensor(s_window(k))] for k in sample['scored'].tolist()])  # [8,32,3,256,256]


def rgb_inputs(sample):
    return sample['frames'][sample['scored']].unsqueeze(1)          # [8,1,3,256,256]


def self_test():
    assert protocol_indices(361).tolist() == [0, 9, 18, 27, 36, 45, 54, 63]
    assert protocol_indices(40).tolist() == [0, 9, 18, 27, 36, 39, 39, 39]
    assert s_window(5).tolist() == [0] * 26 + [0, 1, 2, 3, 4, 5] and s_window(63)[-1] == 63 and s_window(63)[0] == 32
    labels = np.zeros((200, 3), np.float32); labels[:, :2] = .5; labels[:, 2] = 1; labels[118, 2] = 2; labels[109, 2] = 0
    xy, valid, kind, gi = frame_labels(labels, 101, protocol_indices(361), 640, 480)
    assert gi.tolist() == [100, 109, 118, 127, 136, 145, 154, 163] and kind.tolist()[1] == 0 and not valid[1] and valid.sum() == 7
    np.testing.assert_allclose(xy[0], crop_gaze([.5, .5], 640, 480))
    rng = lambda: np.random.default_rng(np.random.SeedSequence([7, 1, 3]))
    f = torch.rand(4, 3, 64, 64); p = np.array([[.5, .5], [.2, .8]], np.float32); v = np.array([True, True])
    a, b = augment_clip(f.clone(), p, v, rng()), augment_clip(f.clone(), p, v, rng())
    assert torch.equal(a[0], b[0]) and np.array_equal(a[1], b[1], equal_nan=True) and np.array_equal(a[2], b[2])
    print('PASS: egtea_v1 protocol indices, causal windows, label mapping, deterministic augmentation', flush=True)


if __name__ == '__main__':
    self_test()
