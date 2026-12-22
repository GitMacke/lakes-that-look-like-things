"""Shared silhouette code. Doodles and lakes both become one solid white shape on
black, fitted to the frame, so the classifier only ever learns from what a lake
can actually have: an outer shape."""
import cv2
import numpy as np

cv2.setNumThreads(0)
SIZE = 96  # stored mask size
BIG = 128  # drawing size
PAD = 3


def fit(polys, m, big=BIG, pad=PAD):
    """Apply 2x2 matrix m, then centre and scale the joint bbox into the frame."""
    n = [len(p) for p in polys]
    q = np.concatenate(polys).astype(np.float64) @ m.T
    lo, hi = q.min(0), q.max(0)
    q = (q - (lo + hi) / 2) * ((big - 2 * pad) / max((hi - lo).max(), 1e-9)) + big / 2
    return np.split(q, np.cumsum(n)[:-1])


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def _ints(p):
    return np.round(p * 16).astype(np.int32)  # 4 fractional bits for cv2


def fill_outside(img):
    """Everything not reachable from the border is inside the shape."""
    h, w = img.shape
    pad = np.zeros((h + 2, w + 2), np.uint8)
    pad[1:-1, 1:-1] = img
    cv2.floodFill(pad, None, (0, 0), 128)
    return np.where(pad[1:-1, 1:-1] == 128, 0, 255).astype(np.uint8)


def refit(img):
    """Rescale a mask so its bbox fills the frame (after dropping loose parts)."""
    x, y, w, h = cv2.boundingRect(img)
    k = (BIG - 2 * PAD) / max(w, h, 1)
    M = np.array([[k, 0, BIG / 2 - k * (x + w / 2)], [0, k, BIG / 2 - k * (y + h / 2)]])
    return cv2.warpAffine(img, M, (BIG, BIG), flags=cv2.INTER_LINEAR)


def shrink(img):
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def doodle(strokes, m=np.eye(2), width=3, thin=0):
    """Doodle strokes -> solid silhouette. Gaps in the outline are bridged with
    growing morphological closing until the outline encloses something."""
    q = fit(strokes, m)
    line = np.zeros((BIG, BIG), np.uint8)
    cv2.polylines(line, [_ints(p) for p in q], False, 255, width, cv2.LINE_8, 4)
    ink = np.count_nonzero(line)
    hull = cv2.contourArea(cv2.convexHull(np.concatenate(q).astype(np.float32)))
    best = fill_outside(line)
    for k in (7, 13, 21):
        if np.count_nonzero(best) - ink > 0.3 * hull:
            break
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        p = cv2.copyMakeBorder(line, k, k, k, k, cv2.BORDER_CONSTANT, value=0)
        p = cv2.morphologyEx(p, cv2.MORPH_CLOSE, ker)
        c = cv2.bitwise_or(fill_outside(p)[k:-k, k:-k], line)
        if np.count_nonzero(c) > 1.25 * np.count_nonzero(best):
            best = c
    if thin:  # drop hair-thin strokes (whiskers, legs) around the body
        o = cv2.morphologyEx(best, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thin, thin)))
        if np.count_nonzero(o) > 0.6 * np.count_nonzero(best):
            best = o
    n, lab, st, _ = cv2.connectedComponentsWithStats(best)
    if n > 2:  # a lake is one connected piece
        best = np.where(lab == 1 + st[1:, cv2.CC_STAT_AREA].argmax(), 255, 0).astype(np.uint8)
    return shrink(refit(best))


def lake(outline, m=np.eye(2)):
    q = fit([outline], m)[0]
    img = np.zeros((BIG, BIG), np.uint8)
    cv2.fillPoly(img, [_ints(q)], 255, cv2.LINE_AA, 4)
    return shrink(img)
