import torch
import torch.nn as nn

VECTORS = [(1, 2, 3), (9, 10, 11)]


def _block(i, o):
    return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.GroupNorm(4, o), nn.GELU(),
                         nn.Conv3d(o, o, 3, padding=1), nn.GroupNorm(4, o), nn.GELU())


class UNet3D(nn.Module):
    def __init__(self, cin=13, c=16):
        super().__init__()
        self.enc = nn.ModuleList([_block(cin, c), _block(c, 2 * c), _block(2 * c, 4 * c)])
        self.up = nn.ModuleList([nn.ConvTranspose3d(2 * c, c, 2, 2), nn.ConvTranspose3d(4 * c, 2 * c, 2, 2)])
        self.dec = nn.ModuleList([_block(2 * c, c), _block(4 * c, 2 * c)])
        self.pool = nn.MaxPool3d(2)
        self.out = nn.Conv3d(c, 1, 1)

    def forward(self, x):

        s0 = self.enc[0](x)
        s1 = self.enc[1](self.pool(s0))
        x = self.enc[2](self.pool(s1))
        x = self.dec[1](torch.cat([self.up[1](x), s1], 1))
        x = self.dec[0](torch.cat([self.up[0](x), s0], 1))
        return self.out(x)


def symmetry(x, y, k):

    x = x.clone()
    for bit, dim in enumerate((2, 3, 4)):
        if k >> bit & 1:
            x, y = x.flip(dim), y.flip(dim)
            for v in VECTORS:
                x[:, v[bit]] = -x[:, v[bit]]
    if k >> 3 & 1:
        x, y = x.transpose(3, 4), y.transpose(3, 4)
        for _, cy, cz in VECTORS:
            x[:, [cy, cz]] = x[:, [cz, cy]]
    return x, y


def undo(y, k):

    if k >> 3 & 1:
        y = y.transpose(3, 4)
    for bit, dim in enumerate((2, 3, 4)):
        if k >> bit & 1:
            y = y.flip(dim)
    return y


@torch.no_grad()
def predict_all(model, x):

    model.eval()
    return torch.stack([undo(torch.sigmoid(model(symmetry(x, x[:, :1], k)[0])), k)[:, 0] for k in range(16)])


def predict(model, x):

    return predict_all(model, x).mean(0)
