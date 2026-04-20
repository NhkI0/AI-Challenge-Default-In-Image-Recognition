from torch import nn


def _build_sequential(channels, transpose=False):
    layers = []
    layer_cls = nn.ConvTranspose2d if transpose else nn.Conv2d
    for i in range(len(channels) - 1):
        in_ch, out_ch = channels[i], channels[i + 1]
        is_final = transpose and (i == len(channels) - 2)
        layers.append(layer_cls(in_ch, out_ch, kernel_size=4, stride=2, padding=1))
        if not is_final:
            layers += [nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class Autoencoder(nn.Module):
    # Encoder: 256->128->64->32->16->8 (bottleneck 8x8)
    ENC_CHANNELS = [3, 32, 64, 128, 256, 256]
    DEC_CHANNELS = [256, 256, 128, 64, 32, 3]

    def __init__(self):
        super().__init__()
        self.encoder = _build_sequential(self.ENC_CHANNELS)
        self.decoder = _build_sequential(self.DEC_CHANNELS, transpose=True)

    def forward(self, x):
        return self.decoder(self.encoder(x))
