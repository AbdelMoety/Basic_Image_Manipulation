"""
Unsupervised segmentation (Project 4b): K-means and Region Growing.

PART 1 -- the notebook code, copied UNCHANGED
    Every function in the "NOTEBOOK CODE" section below is copied character-for-character from
    ``kmeans_region_growing_segmentation.ipynb`` (same names, same bodies, same comments).  Do not edit
    it here: if the notebook changes, regenerate this section from the notebook instead.
    Only the notebook's data-loading cell (it reads ``images/`` from disk), the scikit-learn
    cross-check / silhouette cells and the plotting cells are left out, because they are experiments
    rather than part of the algorithms.

PART 2 -- web glue (``prepare_image`` and the ``run_*`` functions)
    Turns an uploaded image into the arrays the notebook functions expect, calls them, and lays the
    result out as one picture (the same panels as the notebook's figures).
"""
import time
from collections import deque
from types import SimpleNamespace

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage import color, filters, metrics, segmentation, transform, util

# =====================================================================================================
#                                     NOTEBOOK CODE (unchanged)
# =====================================================================================================
SEED        = 42           # reproducibility
MAX_SIDE    = 400          # larger images are down-scaled (keeps pure-Python region growing fast)


# ---- notebook cell 4: shared helpers ----
# ---------- small shared helpers ----------
def label_mean_image(img, labels):
    # Replace every pixel by the mean (original) colour/intensity of its segment -> piece-wise constant image.
    flat = labels.ravel(); n = flat.max() + 1
    counts = np.maximum(np.bincount(flat, minlength=n), 1)
    chans = [img] if img.ndim == 2 else [img[..., c] for c in range(img.shape[2])]
    out = np.stack([np.bincount(flat, c.ravel().astype(float), n) / counts for c in chans], -1)
    out = out[labels]
    return (out[..., 0] if img.ndim == 2 else out).round().astype(np.uint8)

def colorize(labels):
    # Colour a label map (fixed palette for few labels, random palette for many).
    n = labels.max() + 1
    pal = plt.cm.tab10(np.arange(10))[:, :3] if n <= 10 else np.random.default_rng(0).random((n, 3))
    return pal[labels % len(pal)]

def count_components(labels):
    # Number of 8-connected components summed over all labels (k-means ignores connectivity!).
    st = np.ones((3, 3))
    return int(sum(ndi.label(labels == l, structure=st)[1] for l in np.unique(labels)))

def psnr(img, labels):
    return metrics.peak_signal_noise_ratio(img, label_mean_image(img, labels), data_range=255)

def imshow(ax, im, title=""):
    ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0 if im.ndim == 2 else None, vmax=255 if im.ndim == 2 else None)
    ax.set_title(title); ax.axis("off")

# ---- notebook section 2.2: k-means from scratch ----
def kmeanspp_init(X, k, rng):
    # k-means++ seeding.
    centers = np.empty((k, X.shape[1]))
    centers[0] = X[rng.integers(len(X))]
    d2 = ((X - centers[0]) ** 2).sum(1)
    for i in range(1, k):
        s = d2.sum()
        idx = rng.choice(len(X), p=d2 / s) if s > 0 else rng.integers(len(X))
        centers[i] = X[idx]
        d2 = np.minimum(d2, ((X - centers[i]) ** 2).sum(1))
    return centers

def kmeans(X, k, n_init=5, max_iter=100, tol=1e-5, init="kmeans++", seed=0):
    # Lloyd's k-means. X: (N,d). Returns best run of n_init restarts.
    rng = np.random.default_rng(seed)
    x2 = (X ** 2).sum(1)[:, None]
    best = None
    for _ in range(n_init):
        C = kmeanspp_init(X, k, rng) if init == "kmeans++" else X[rng.choice(len(X), k, replace=False)].copy()
        for it in range(1, max_iter + 1):
            d = x2 - 2 * X @ C.T + (C ** 2).sum(1)[None]          # squared distances, (N,k)
            labels = d.argmin(1)
            newC = C.copy()
            for j in range(k):
                m = labels == j
                newC[j] = X[m].mean(0) if m.any() else X[d.min(1).argmax()]   # re-seed empty cluster at farthest point
            shift = np.sqrt(((newC - C) ** 2).sum(1)).max()
            C = newC
            if shift < tol: break
        d = x2 - 2 * X @ C.T + (C ** 2).sum(1)[None]
        labels = d.argmin(1)
        inertia = float(np.maximum(d[np.arange(len(X)), labels], 0).sum())
        if best is None or inertia < best.inertia:
            best = SimpleNamespace(labels=labels, centers=C, inertia=inertia, n_iter=it)
    return best

# ---- notebook section 2.x: features, ordering, segmentation wrapper ----
def make_features(img, space="rgb", spatial_weight=0.0):
    # Pixel -> feature vector. gray: intensity | colour: 'rgb' or 'lab' | optional (y,x) position * weight.
    if img.ndim == 2:   F = img[..., None].astype(float) / 255
    elif space == "rgb": F = img.astype(float) / 255
    elif space == "lab": F = color.rgb2lab(img) / 100          # L in [0,1], a/b roughly in [-1,1]
    else: raise ValueError(space)
    if spatial_weight > 0:
        H, W = img.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        F = np.concatenate([F, spatial_weight * np.stack([yy / (H - 1), xx / (W - 1)], -1)], -1)
    return F.reshape(-1, F.shape[-1])

def reorder_by_brightness(labels, img):
    # Relabel clusters 0..k-1 from darkest to brightest (stable, comparable colours across runs).
    lum = img if img.ndim == 2 else img @ np.array([0.299, 0.587, 0.114])
    n = labels.max() + 1
    cnt = np.bincount(labels.ravel(), minlength=n)
    mean = np.where(cnt > 0, np.bincount(labels.ravel(), lum.ravel(), n) / np.maximum(cnt, 1), np.inf)
    rank = np.empty(n, int); rank[np.argsort(mean)] = np.arange(n)
    out = rank[labels]
    return np.unique(out, return_inverse=True)[1].reshape(labels.shape)

def kmeans_segment(img, k, space="rgb", spatial_weight=0.0, **kw):
    t0 = time.perf_counter()
    res = kmeans(make_features(img, space, spatial_weight), k, seed=SEED, **kw)
    labels = reorder_by_brightness(res.labels.reshape(img.shape[:2]), img)
    return SimpleNamespace(labels=labels, mean_img=label_mean_image(img, labels), inertia=res.inertia,
                           n_iter=res.n_iter, time=time.perf_counter() - t0, k=k,
                           cc=count_components(labels), psnr=psnr(img, labels))

# ---- notebook section 3.2: region growing from scratch ----
# Implementation notes: the image is padded by a 1-pixel border marked -1 ("visited"), so neighbour access needs no bounds checks;
# a flat Python list is used inside the loop (much faster than per-pixel NumPy indexing).

def _prepare(feat):
    H, W, C = feat.shape; Wp = W + 2
    Fp = np.zeros((H + 2, Wp, C)); Fp[1:-1, 1:-1] = feat
    lab = np.zeros((H + 2, Wp), np.int64); lab[0] = lab[-1] = -1; lab[:, 0] = lab[:, -1] = -1
    return Fp.reshape(-1, C).tolist(), lab.ravel().tolist(), Wp

def _offsets(Wp, connectivity):
    o4 = [-Wp, -1, 1, Wp]
    return o4 if connectivity == 4 else o4 + [-Wp - 1, -Wp + 1, Wp - 1, Wp + 1]

def _grow(F, lab, start, label, thresh2, offs, criterion, C):
    # Grow ONE region from flat index `start`. Returns its size. Uses squared distances (no sqrt).
    ref = list(F[start]); total = list(ref); n = 1
    lab[start] = label
    queue = deque([start])
    while queue:
        p = queue.popleft()
        for o in offs:
            q = p + o
            if lab[q] == 0:
                f = F[q]; d2 = 0.0
                for ch in range(C):
                    d = f[ch] - ref[ch]; d2 += d * d
                if d2 <= thresh2:
                    lab[q] = label; n += 1
                    for ch in range(C): total[ch] += f[ch]
                    if criterion == "mean": ref = [t / n for t in total]
                    queue.append(q)
    return n

def _unpad(lab, H, W, Wp):
    return np.array(lab, np.int64).reshape(H + 2, Wp)[1:-1, 1:-1]

def region_grow(feat, seeds, thresh, connectivity=8, criterion="mean"):
    # Seeded region growing. feat (H,W,C) float; seeds [(row,col),...] processed in order.
    # Returns label map: 0 = not in any region, 1..n = region of seed i.
    H, W, C = feat.shape
    F, lab, Wp = _prepare(feat); offs = _offsets(Wp, connectivity)
    for i, (r, c) in enumerate(seeds, start=1):
        s = (r + 1) * Wp + c + 1
        if lab[s] == 0: _grow(F, lab, s, i, thresh ** 2, offs, criterion, C)
    return _unpad(lab, H, W, Wp)

def merge_small_regions(labels, feat, min_size):
    # Merge regions smaller than min_size into the adjacent region with the closest mean feature.
    labels = labels.copy(); C = feat.shape[-1]
    while True:
        n = labels.max() + 1
        cnt = np.bincount(labels.ravel(), minlength=n)
        small = [l for l in np.argsort(cnt) if 0 < cnt[l] < min_size]
        if not small: break
        means = np.stack([np.bincount(labels.ravel(), feat[..., c].ravel(), n) for c in range(C)], 1) / np.maximum(cnt, 1)[:, None]
        boxes = ndi.find_objects(labels); changed = False; dirty = set()   # dirty = regions that already absorbed one (stale bbox)
        for l in small:
            sl = boxes[l - 1]
            if sl is None or l in dirty: continue
            sl = (slice(max(sl[0].start - 1, 0), sl[0].stop + 1), slice(max(sl[1].start - 1, 0), sl[1].stop + 1))
            sub = labels[sl]; m = sub == l
            if not m.any(): continue
            nb = np.unique(sub[ndi.binary_dilation(m, structure=np.ones((3, 3))) & ~m])
            if len(nb) == 0: continue
            tgt = nb[np.argmin(((means[nb] - means[l]) ** 2).sum(1))]
            sub[m] = tgt; dirty.add(tgt); changed = True
        if not changed: break
    return np.unique(labels, return_inverse=True)[1].reshape(labels.shape) + 1

def region_grow_auto(feat, thresh, min_size=50, connectivity=8, criterion="mean"):
    # Seedless segmentation: seeds are visited from flattest to steepest gradient; small regions are merged afterwards.
    H, W, C = feat.shape
    grad = sum(ndi.gaussian_gradient_magnitude(feat[..., c], 1.0) for c in range(C))
    order = np.argsort(grad.ravel(), kind="stable")
    F, lab, Wp = _prepare(feat); offs = _offsets(Wp, connectivity)
    pad = ((order // W + 1) * Wp + order % W + 1).tolist()
    label = 0
    for p in pad:
        if lab[p] == 0:
            label += 1; _grow(F, lab, p, label, thresh ** 2, offs, criterion, C)
    labels = _unpad(lab, H, W, Wp)
    return merge_small_regions(labels, feat, min_size) if min_size > 1 else labels

def rg_features(img, sigma=1.0):
    # Smoothed feature image: intensity (gray, 0..255) or CIE-Lab (colour). Distances are therefore in grey levels / delta-E.
    if img.ndim == 2: return filters.gaussian(img.astype(float), sigma, preserve_range=True)[..., None]
    return filters.gaussian(color.rgb2lab(img), sigma, channel_axis=-1)

# ---- notebook section 3.3: seed helpers ----
def to_px(seeds, shape): return [(int(r * (shape[0] - 1)), int(c * (shape[1] - 1))) for r, c in seeds]

def overlay(img, mask, rgb=(1, 0, 0), alpha=0.55):
    base = np.stack([img] * 3, -1) / 255 if img.ndim == 2 else img / 255
    out = base.copy(); out[mask] = (1 - alpha) * base[mask] + alpha * np.array(rgb); return out


# =====================================================================================================
#                                          END OF NOTEBOOK CODE
# =====================================================================================================


# =====================================================================================================
#                                      WEB GLUE (not from the notebook)
# =====================================================================================================
KMEANS_SPACES = ("rgb", "lab")
CRITERIA = ("mean", "seed")
CONNECTIVITIES = (4, 8)
MIN_SIDE_PX = 32            # smaller images are rejected (nothing meaningful to segment)
MAX_SIDE_LIMIT = 800        # region growing is pure Python: cap the working size
GRAY_SPREAD_TOL = 2.0       # a 3-channel image whose channels differ by < 2 grey levels on average is gray


def prepare_image(src, max_side=MAX_SIDE):
    """Uploaded image -> what the notebook functions expect, exactly like the notebook's ``load_image``
    after the file has been read: uint8, ``(H, W)`` for gray or ``(H, W, 3)`` RGB for colour, scaled down
    so the longer side is at most ``max_side``.

    ``src`` is a gray ``(H, W)`` array or an OpenCV BGR(A) array.  A BGR image whose three channels are
    (almost) identical - a gray picture saved as RGB, like the supplied MRI / CT slides, possibly with a
    little JPEG chroma noise - is treated as gray.
    Returns ``(img, kind)`` with ``kind`` in ``("gray", "color")``.
    """
    img = np.asarray(src)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]                                        # drop alpha
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[..., 0]
    if img.ndim == 3 and GRAY_SPREAD_TOL > 0 and (img.max(2).astype(int) - img.min(2)).mean() < GRAY_SPREAD_TOL:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)               # gray stored as 3 channels (JPEG chroma noise allowed)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = util.img_as_ubyte(img)
    kind = "gray" if img.ndim == 2 else "color"
    if min(img.shape[:2]) < MIN_SIDE_PX:
        raise ValueError(f"Image is too small to segment: need at least {MIN_SIDE_PX}px on each side.")
    s = max_side / max(img.shape[:2])
    if s < 1:
        new = (round(img.shape[0] * s), round(img.shape[1] * s))
        img = transform.resize(img, new, anti_aliasing=True, preserve_range=True).round().astype(np.uint8)
    return img, kind


# ---------------------------------------------------------------- picture layout (OpenCV, thread-safe)
def _to_rgb_u8(im):
    im = np.asarray(im)
    if im.dtype != np.uint8:
        im = (np.clip(im, 0, 1) * 255).round().astype(np.uint8)   # float images are in [0, 1]
    if im.ndim == 2:
        im = np.stack([im] * 3, -1)
    return np.ascontiguousarray(im)


def _titled(im, title, bar_h=24):
    """Image with a white caption strip on top (caption font shrinks to fit narrow images)."""
    im = _to_rgb_u8(im)
    w = im.shape[1]
    bar = np.full((bar_h, w, 3), 255, np.uint8)
    scale = 0.45
    while scale > 0.25 and cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > w - 8:
        scale -= 0.05
    cv2.putText(bar, title, (4, bar_h - 8), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 1, cv2.LINE_AA)
    return np.vstack([bar, im])


def _montage(panels, gap=8):
    """Panels side by side on a white background. Returns a BGR image ready for ``cv2.imwrite``."""
    h = max(p.shape[0] for p in panels)
    parts = []
    for i, p in enumerate(panels):
        if i:
            parts.append(np.full((h, gap, 3), 255, np.uint8))
        parts.append(np.vstack([p, np.full((h - p.shape[0], p.shape[1], 3), 255, np.uint8)]))
    return cv2.cvtColor(np.hstack(parts), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- operations
def run_kmeans(src, k, space="lab", spatial_weight=0.0, max_side=MAX_SIDE):
    """K-means segmentation (notebook section 2). Gray images use the intensity as the only feature;
    colour images use ``space`` ('rgb' or 'lab'), optionally with the pixel position added."""
    img, kind = prepare_image(src, max_side)
    s = kmeans_segment(img, k, space=space, spatial_weight=spatial_weight)
    H, W = img.shape[:2]
    result = _montage([
        _titled(img, f"original {W}x{H}"),
        _titled(s.mean_img, f"k={k}   PSNR {s.psnr:.1f} dB"),
        _titled(colorize(s.labels), f"labels, {s.cc} connected comps"),
    ])
    feats = "intensity" if kind == "gray" else space.upper()
    if spatial_weight > 0:
        feats += f" + position (w = {spatial_weight:g})"
    info = (f"K-means (from scratch, k-means++ with 5 restarts) - {kind} image {W}x{H}px, features: {feats}, "
            f"k = {k} | inertia {s.inertia:.2f}, {s.n_iter} iterations, PSNR {s.psnr:.1f} dB, "
            f"{s.cc} connected components | {s.time:.2f}s")
    return result, info


def run_region_seeded(src, seeds, thresh, criterion="mean", connectivity=8, max_side=MAX_SIDE):
    """Seeded region growing (notebook section 3.3). ``seeds`` are (row_frac, col_frac) pairs in [0, 1]."""
    img, kind = prepare_image(src, max_side)
    feat = rg_features(img)
    sp = to_px(seeds, img.shape)
    t0 = time.perf_counter()
    lab = region_grow(feat, sp, thresh, connectivity=connectivity, criterion=criterion)
    dt = time.perf_counter() - t0

    H, W = img.shape[:2]
    marked = _to_rgb_u8(img if img.ndim == 3 else np.stack([img] * 3, -1)).copy()
    for r, c in sp:
        cv2.drawMarker(marked, (int(c), int(r)), (255, 0, 0), cv2.MARKER_CROSS, 18, 2)
    result = _montage([
        _titled(marked, f"original {W}x{H} + {len(sp)} seed(s)"),
        _titled(overlay(img, lab > 0), f"T={thresh:g}   area={100 * (lab > 0).mean():.1f}%   ({dt:.2f}s)"),
    ])
    areas = ", ".join(f"seed {i}: {100 * (lab == i).mean():.1f}%" for i in range(1, len(sp) + 1))
    info = (f"Seeded region growing - {kind} image {W}x{H}px, {'Lab' if kind == 'color' else 'intensity'} distance, "
            f"T = {thresh:g}, criterion = {criterion}, {connectivity}-connectivity | grown area "
            f"{100 * (lab > 0).mean():.1f}% of the image ({areas}) | {dt:.2f}s"
            + (" - a seed inside an earlier seed's region adds nothing" if any((lab == i).sum() == 0 for i in range(1, len(sp) + 1)) else ""))
    return result, info


def run_region_auto(src, thresh, min_pct=0.3, criterion="mean", connectivity=8, max_side=MAX_SIDE):
    """Automatic (seedless) region growing (notebook section 3.5). ``min_pct`` = smallest region, % of pixels."""
    img, kind = prepare_image(src, max_side)
    feat = rg_features(img)
    t0 = time.perf_counter()
    lab = region_grow_auto(feat, thresh, min_size=max(2, int(min_pct / 100 * img.shape[0] * img.shape[1])),
                           connectivity=connectivity, criterion=criterion)
    labels = lab - 1
    dt = time.perf_counter() - t0

    H, W = img.shape[:2]
    n = int(labels.max() + 1)
    p = psnr(img, labels)
    result = _montage([
        _titled(img, f"original {W}x{H}"),
        _titled(segmentation.mark_boundaries(img if img.ndim == 3 else np.stack([img] * 3, -1), labels, color=(1, 1, 0)),
                f"boundaries ({n} regions)"),
        _titled(label_mean_image(img, labels), f"region means   PSNR {p:.1f} dB"),
        _titled(colorize(labels), f"label map   T={thresh:g}, {dt:.1f}s"),
    ])
    info = (f"Automatic region growing - {kind} image {W}x{H}px, {'Lab' if kind == 'color' else 'intensity'} distance, "
            f"T = {thresh:g}, min region {min_pct:g}% of the image, criterion = {criterion}, "
            f"{connectivity}-connectivity | {n} regions, PSNR {p:.1f} dB | {dt:.2f}s")
    return result, info
