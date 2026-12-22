"""GPU side: unpack 1-bit masks, warp, refit to frame. Same path for doodles and lakes."""
import torch
import torch.nn.functional as F

N, OUT = 96, 64
_sh = torch.arange(7, -1, -1, device="cuda", dtype=torch.uint8)
_c = (torch.arange(N, device="cuda") + 0.5) * 2 / N - 1


def unpack(b):
    return ((b.cuda(non_blocking=True)[:, :, None] >> _sh) & 1).view(-1, N, N)


def mats(angle, sx=None, sy=None, flip=None):
    """Forward matrices: stretch/flip first, then rotate."""
    one = torch.ones_like(angle)
    sx, sy = one if sx is None else sx, one if sy is None else sy
    if flip is not None:
        sx = torch.where(flip, -sx, sx)
    c, s = angle.cos(), angle.sin()
    return torch.stack([torch.stack([c * sx, -s * sy], -1), torch.stack([s * sx, c * sy], -1)], -2)


def warp(mask, m, rough=0.0):
    """mask [B,N,N] in {0,1}, m [B,2,2] -> [B,1,OUT,OUT] in [-1,1], bbox fitted to frame."""
    B = len(mask)
    on = mask.bool()
    # extreme x per row is enough to get the bbox of any linear map
    col = on.any(2)
    xmin = torch.where(on, _c, 9.0).amin(2)
    xmax = torch.where(on, _c, -9.0).amax(2)
    X = torch.cat([xmin, xmax], 1)
    Y = _c.repeat(2).expand(B, -1)
    ok = col.repeat(1, 2)
    q = torch.einsum("bij,bjk->bik", m, torch.stack([X, Y], 1))
    lo = q.masked_fill(~ok[:, None], 9e3).amin(2)
    hi = q.masked_fill(~ok[:, None], -9e3).amax(2)
    half = ((hi - lo).amax(1) / 2).clamp_min(0.02) * 1.14
    ctr = (hi + lo) / 2
    g = (torch.arange(OUT * 2, device="cuda") + 0.5) / OUT - 1
    gy, gx = torch.meshgrid(g, g, indexing="ij")
    g = torch.stack([gx, gy], -1).expand(B, -1, -1, -1)
    if rough:  # wobbly shoreline: smooth random displacement at two scales
        amp = rough * torch.rand(B, 1, 1, 1, device="cuda")
        d = F.interpolate(torch.randn(B, 2, 6, 6, device="cuda"), size=OUT * 2, mode="bilinear") * amp \
            + F.interpolate(torch.randn(B, 2, 22, 22, device="cuda"), size=OUT * 2, mode="bilinear") * amp * 0.5
        g = g + d.permute(0, 2, 3, 1)
    g = g * half[:, None, None, None] + ctr[:, None, None]
    inv = torch.linalg.inv(m)
    g = torch.einsum("bij,bhwj->bhwi", inv, g)
    x = F.grid_sample(mask[:, None].float(), g, mode="bilinear", align_corners=False)
    return (F.avg_pool2d(x, 2) * 2 - 1).contiguous(memory_format=torch.channels_last)


def jitter(n, rot, stretch, flip):
    u = lambda a: (torch.rand(n, device="cuda") * 2 - 1) * a
    return mats(u(rot), u(stretch).exp(), u(stretch).exp(), torch.rand(n, device="cuda") < 0.5 if flip else None)
