"""Fine-tune a small ImageNet-pretrained ConvNeXt on doodle silhouettes (345 classes)."""
import math
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F

from gpu import jitter, mats, unpack, warp

DATA = Path(__file__).parent.parent / "data"
MODEL, BS, LR = "convnext_nano.in12k_ft_in1k", 1024, 2e-3
EPOCHS = float(sys.argv[1]) if len(sys.argv) > 1 else 4
torch.backends.cuda.matmul.allow_tf32 = True
cats = (DATA / "categories.txt").read_text().split("\n")
X = torch.from_numpy(np.load(DATA / "doodles.npy"))
Y = torch.from_numpy(np.load(DATA / "labels.npy")).long()
perm = torch.from_numpy(np.random.default_rng(0).permutation(len(Y)))
va, tr = perm[:35_000], perm[35_000:]
model = timm.create_model(MODEL, pretrained=True, num_classes=len(cats), in_chans=1, drop_path_rate=0.1)
model = model.cuda().to(memory_format=torch.channels_last)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05, fused=True)
per = len(tr) // BS
total = int(EPOCHS * per)
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(s / total, 1))))


@torch.no_grad()
def evaluate():
    model.eval()
    P = []
    for i in range(0, len(va), 2048):
        m = unpack(X[va[i:i + 2048]])
        with torch.autocast("cuda", torch.bfloat16):
            P.append(model(warp(m, mats(torch.zeros(len(m), device="cuda")))).float())
    P, y = torch.cat(P), Y[va].cuda()
    model.train()
    pr = P.argmax(1)
    r = lambda c: (pr[y == cats.index(c)] == cats.index(c)).float().mean().item()
    return f"top1 {(pr == y).float().mean():.3f} top5 {(P.topk(5).indices == y[:, None]).any(1).float().mean():.3f} recall duck {r('duck'):.2f} cat {r('cat'):.2f}"


t0, step = time.time(), 0
model.train()
while step < total:
    order = tr[torch.randperm(len(tr))]
    for i in range(per):
        j = order[i * BS:(i + 1) * BS]
        x = warp(unpack(X[j]), jitter(BS, 0.3, 0.15, True), rough=0.05)
        with torch.autocast("cuda", torch.bfloat16):
            loss = F.cross_entropy(model(x), Y[j].cuda(non_blocking=True), label_smoothing=0.05)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
        step += 1
        if step % 200 == 0:
            r = step * BS / (time.time() - t0)
            print(f"step {step}/{total} loss {loss.item():.3f} {r:,.0f} img/s eta {(total - step) * BS / r / 60:.1f} min", flush=True)
        if step % 3000 == 0 or step == total:
            print("  val", evaluate(), flush=True)
            torch.save({"model": MODEL, "state": model.state_dict(), "cats": cats}, DATA / "model.pt")
        if step >= total:
            break
print("saved", flush=True)
