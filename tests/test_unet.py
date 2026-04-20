import torch

from itermask2d.models.unet import UNet2D


def test_unet_forward_shape():
    net = UNet2D(in_ch=4, out_ch=3, base=8, depth=3)
    x = torch.randn(2, 4, 64, 64)
    y = net(x)
    assert y.shape == (2, 3, 64, 64)


def test_unet_with_hf_channels():
    net = UNet2D(in_ch=7, out_ch=3, base=8, depth=3)
    x = torch.randn(1, 7, 64, 64)
    y = net(x)
    assert y.shape == (1, 3, 64, 64)
