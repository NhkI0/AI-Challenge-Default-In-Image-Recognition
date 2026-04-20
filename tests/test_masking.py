import torch

from itermask2d.data.masking import RandomPatchMask, topk_patch_mask


def test_random_patch_mask_shape_and_ratio():
    m = RandomPatchMask(patch=16, ratio_range=(0.3, 0.3))
    mask = m(64, 64)
    assert mask.shape == (1, 64, 64)
    # ratio 0.3 over a 4x4 patch grid = 16 patches -> 4 masked patches
    # each 16x16 -> 1024 masked pixels out of 4096
    ones = mask.sum().item()
    assert 900 <= ones <= 1200


def test_topk_patch_mask_picks_high_scores():
    H = W = 32
    patch = 16  # 2x2 patch grid
    score = torch.zeros(1, 1, H, W)
    score[0, 0, :patch, :patch] = 1.0  # top-left patch high
    mask = topk_patch_mask(score, ratio=0.25, patch=patch)
    assert mask.shape == (1, 1, H, W)
    assert mask[0, 0, :patch, :patch].sum() == patch * patch
    assert mask[0, 0, patch:, patch:].sum() == 0
