"""ViNet-S with an undistorted (letterboxed) square input.

v0 stretched the 256x256 crop to ViNet-S's 224x384 input (1.71x horizontal distortion).
Here the crop is resized to 224x224, centred in a 224x384 canvas padded with the
ImageNet mean (zero after normalisation), and the output is cropped back to the
content columns before normalisation to a 64x64 probability map.
"""
import torch
from torch.nn import functional as F

from .base import check_video, resize_video, normalize_rgb, probability_map, IMAGENET_MEAN, IMAGENET_STD
from .vinet_s import ViNetS

IN_H, IN_W, CONTENT = 224, 384, 224
PAD = (IN_W - CONTENT) // 2


def letterbox_input(video):
    """[B,T,3,H,W] RGB in [0,1] -> normalised [B,T,3,224,384], content centred."""
    x = normalize_rgb(resize_video(video, (IN_H, CONTENT)), IMAGENET_MEAN, IMAGENET_STD)
    return F.pad(x, (PAD, PAD))


def crop_output(pred):
    """Crop [B,H,W] output to the columns covering the content region."""
    w = pred.shape[-1]
    lo, hi = round(w * PAD / IN_W), round(w * (PAD + CONTENT) / IN_W)
    return pred[..., lo:hi]


class ViNetSLetterbox(ViNetS):
    def forward(self, video):
        check_video(video, self.num_frames)
        pred = self.net(letterbox_input(video).permute(0, 2, 1, 3, 4).contiguous())
        if pred.ndim != 3 or pred.shape[0] != video.shape[0]:
            raise RuntimeError(f'Unexpected ViNet-S output: {tuple(pred.shape)}')
        return probability_map(crop_output(pred)[:, None], self.output_size)


def self_test():
    v = torch.rand(2, 32, 3, 256, 256)
    x = letterbox_input(v)
    assert x.shape == (2, 32, 3, 224, 384) and torch.all(x[..., :PAD] == 0) and torch.all(x[..., -PAD:] == 0)
    for w in (384, 192, 96, 48):
        out = crop_output(torch.ones(2, w * 224 // 384, w))
        assert abs(out.shape[-1] / w - CONTENT / IN_W) < 1 / w + 1e-9
    p = probability_map(crop_output(torch.ones(2, 224, 384))[:, None], (64, 64))
    torch.testing.assert_close(p, torch.full_like(p, 1 / 4096))
    print('PASS: letterbox padding, content crop and uniformity', flush=True)


if __name__ == '__main__':
    self_test()
