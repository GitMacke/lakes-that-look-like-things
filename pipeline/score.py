"""Rank lakes for all classes at once.
1. every lake x 16 rotations (never mirrored) -> best CAND lakes per class
2. each candidate re-scored as the mean over JIT random distortions around its best angle
3. best SECOND per class get a zero-shot CLIP opinion on the silhouette
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F

from gpu import jitter, mats, unpack, warp

DATA = Path(__file__).parent.parent / "data"
ROT, CAND, JIT, SECOND = 16, 200, 24, 60
torch.manual_seed(0)
ck = torch.load(DATA / "model.pt", weights_only=False)
cats = ck["cats"]
C = len(cats)
model = timm.create_model(ck["model"], num_classes=C, in_chans=1)
model.load_state_dict(ck["state"])
model = model.cuda().eval().to(memory_format=torch.channels_last)
X = torch.from_numpy(np.load(DATA / "lakes.npy"))
ang = torch.arange(ROT, device="cuda") * 2 * math.pi / ROT


@torch.no_grad()
def logp(mask, m, rough=0.0):
    with torch.autocast("cuda", torch.bfloat16):
        z = model(warp(mask, m, rough))
    return z.float().log_softmax(-1)


tv = torch.full((CAND, C), -1e9, device="cuda")
ti = torch.zeros((CAND, C), dtype=torch.long, device="cuda")
ta = torch.zeros((CAND, C), dtype=torch.long, device="cuda")
B = 256
for i in range(0, len(X), B):
    m = unpack(X[i:i + B])
    b = len(m)
    lp = logp(m.repeat_interleave(ROT, 0), mats(ang.repeat(b))).view(b, ROT, C)
    v, a = lp.max(1)
    idx = torch.arange(i, i + b, device="cuda")[:, None].expand(-1, C)
    v, o = torch.cat([tv, v]).topk(CAND, 0)
    ti, ta, tv = torch.cat([ti, idx]).gather(0, o), torch.cat([ta, a]).gather(0, o), v
    if i // B % 400 == 0:
        print(f"{i:,}/{len(X):,}", flush=True)

ci = ti.T.flatten()
ca = ang[ta.T.flatten()]
cc = torch.arange(C, device="cuda").repeat_interleave(CAND)
# fine-tune the angle first, then stress it
fine = torch.linspace(-0.18, 0.18, 5, device="cuda")
A, S = [], []
for i in range(0, len(ci), 128):
    m, a, c = unpack(X[ci[i:i + 128].cpu()]), ca[i:i + 128], cc[i:i + 128]
    b = len(m)
    s = logp(m.repeat_interleave(5, 0), mats((a[:, None] + fine).flatten())).view(b, 5, C)
    s = s[torch.arange(b), :, c]
    a = a + fine[s.argmax(1)]
    j = jitter(b * JIT, 0.15, 0.1, False) @ mats(a.repeat_interleave(JIT))
    s = logp(m.repeat_interleave(JIT, 0), j, 0.03).view(b, JIT, C)[torch.arange(b), :, c]
    A.append(a), S.append(s.mean(1))
A, S = torch.cat(A), torch.cat(S)
df = pd.DataFrame({"cls": cc.cpu().numpy(), "lake": ci.cpu().numpy(), "angle": A.cpu().numpy(), "net": S.cpu().numpy()})
df = df.sort_values(["cls", "net"], ascending=[True, False]).groupby("cls").head(SECOND).reset_index(drop=True)
print("stage 2 done", flush=True)

import open_clip
clip, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="datacomp_xl_s13b_b90k")
tok = open_clip.get_tokenizer("ViT-B-16")
clip = clip.cuda().eval()
mean = torch.tensor([0.4815, 0.4578, 0.4082], device="cuda").view(3, 1, 1)
std = torch.tensor([0.2686, 0.2613, 0.2758], device="cuda").view(3, 1, 1)
art = lambda c: ("an " if c[0] in "aeiou" else "a ") + c


@torch.no_grad()
def clip_logp(x):
    x = F.interpolate((1 - x) / 2, size=224, mode="bicubic").clamp(0, 1).expand(-1, 3, -1, -1)
    with torch.autocast("cuda"):
        z = F.normalize(clip.encode_image((x - mean) / std).float(), dim=-1)
    return (100 * z @ T.T).log_softmax(-1)


with torch.no_grad():
    T = sum(F.normalize(clip.encode_text(tok([t.format(art(c)) for c in cats]).cuda()).float(), dim=-1)
            for t in ["a black silhouette of {}", "the shape of {}, solid black icon", "a simple shadow of {}"])
    T = F.normalize(T, dim=-1)
# how good is CLIP on silhouettes at all? test on held-out doodles
va = np.random.default_rng(0).permutation(3_450_000)[:4000]
D, yl = np.load(DATA / "doodles.npy", mmap_mode="r"), np.load(DATA / "labels.npy")
hit = np.concatenate([(clip_logp(warp(unpack(torch.from_numpy(D[k])), mats(torch.zeros(len(k), device="cuda")))).argmax(1).cpu().numpy() == yl[k])
                      for k in np.split(va, 20)])
print(f"CLIP zero-shot top1 on doodle silhouettes: {hit.mean():.3f}", flush=True)
out = []
for i in range(0, len(df), 256):
    d = df.iloc[i:i + 256]
    x = warp(unpack(X[torch.from_numpy(d.lake.values)]), mats(torch.tensor(d.angle.values, device="cuda").float()))
    out.append(clip_logp(x)[torch.arange(len(d)), torch.from_numpy(d.cls.values).cuda()].cpu().numpy())
df["clip"] = np.concatenate(out)
df["class"] = [cats[c] for c in df.cls]
df.to_parquet(DATA / "ranked.parquet")
print("saved", flush=True)
