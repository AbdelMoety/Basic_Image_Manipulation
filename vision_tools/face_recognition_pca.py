"""
Face recognition with PCA / Eigenfaces, ported from ``CV_FP.ipynb``.

PART 1 -- the notebook code
    ``preprocess``, ``project`` and the nearest-neighbour search in ``recognize`` follow the notebook
    (grayscale -> resize to IMG_SIZE -> flatten / 255 -> project on the eigenfaces -> closest training
    face in "face space" by Euclidean distance -> "No match" if the distance is larger than THRESHOLD).
    The PCA itself (covariance trick, 95 % variance) was trained in the notebook; here we only LOAD the
    saved model, so nothing is trained inside a web request.

PART 2 -- web glue
    * The model is read once from ``vision_tools/face_model/`` and cached. Two layouts are accepted:
        - ``eigenfaces_model.npz``  (exactly what the notebook's ``np.savez`` writes), or
        - one ``.npy`` file per array (``mean_face.npy``, ``eigenfaces.npy``, ``train_weights.npy``,
          ``train_labels.npy``, ``person_names.npy``, ``img_size.npy``).
    * ``vision_tools/face_model/selected/`` holds the notebook's ``Selected_Images`` (one photo per person,
      named after the person, e.g. ``s12.jpg``). It is shown next to the new image when a match is found.
    * ``run_face_recognize`` / ``run_eigenfaces_view`` take the decoded upload and return
      ``(picture, info text)`` like every other ``run_*`` function in this package.
"""
import os
import threading
import time
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from .unsupervised_seg import _montage, _titled

# =====================================================================================================
#                                          NOTEBOOK CODE
# =====================================================================================================
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.pgm', '.bmp')
DEFAULT_THRESHOLD = 10.0        # notebook: THRESHOLD = 10.0 (distance to the closest known face)

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_model")
SELECTED_DIR = os.path.join(MODEL_DIR, "selected")
_ARRAYS = ("mean_face", "eigenfaces", "train_weights", "train_labels", "person_names", "img_size")


def preprocess(img, img_size):
    """Notebook ``preprocess``: PIL image -> grayscale -> resize -> flat float vector in [0, 1]."""
    img = img.convert('L').resize(img_size)
    return np.asarray(img, dtype=np.float64).flatten() / 255.0


def project(x, mean_face, eigenfaces):
    """Notebook ``project``: weights of a flat face vector on the eigenfaces."""
    return (x - mean_face) @ eigenfaces


# =====================================================================================================
#                                          WEB GLUE
# =====================================================================================================
MIN_SIDE_PX = 24
MAX_SIDE_PX = 4000
MAX_THRESHOLD = 1000.0
N_EIGENFACES_SHOWN = 5          # notebook section 5 shows the mean face and the first 5 eigenfaces
PANEL_H = 240                   # height every picture panel is scaled to
VIEW_PANEL_H = 170              # smaller panels for the eigenfaces overview (6 pictures in a row)
_LOCK = threading.Lock()


class FaceModelMissing(RuntimeError):
    pass


@lru_cache(maxsize=1)
def load_model():
    """Load the saved eigenfaces model once. Raises FaceModelMissing with a clear message if absent."""
    npz = os.path.join(MODEL_DIR, "eigenfaces_model.npz")
    if os.path.exists(npz):
        with np.load(npz, allow_pickle=False) as data:
            arrays = {k: data[k] for k in _ARRAYS}
    else:
        missing = [k for k in _ARRAYS if not os.path.exists(os.path.join(MODEL_DIR, k + ".npy"))]
        if missing:
            raise FaceModelMissing(
                "Eigenfaces model not found. Put eigenfaces_model.npz (or the .npy files: "
                + ", ".join(k + ".npy" for k in _ARRAYS) + f") into {MODEL_DIR}."
            )
        arrays = {k: np.load(os.path.join(MODEL_DIR, k + ".npy"), allow_pickle=False) for k in _ARRAYS}

    w, h = (int(v) for v in arrays["img_size"])             # notebook: IMG_SIZE = (width, height)
    arrays["img_size"] = (w, h)
    arrays["person_names"] = [str(n) for n in arrays["person_names"]]
    if arrays["eigenfaces"].shape[0] != w * h:
        raise FaceModelMissing("The eigenfaces model does not match its image size.")
    return arrays


def find_selected_image(name):
    """Notebook ``find_selected_image``: <name>.<any extension> inside the selected-images folder."""
    if not os.path.isdir(SELECTED_DIR):
        return None
    for fname in os.listdir(SELECTED_DIR):
        stem, ext = os.path.splitext(fname)
        if stem == name and ext.lower() in IMG_EXTS:
            return os.path.join(SELECTED_DIR, fname)
    return None


def _check(img, threshold=None):
    if img is None or img.ndim not in (2, 3):
        raise ValueError("Could not read the image.")
    if min(img.shape[:2]) < MIN_SIDE_PX:
        raise ValueError(f"Image is too small: need at least {MIN_SIDE_PX}px on each side.")
    if max(img.shape[:2]) > MAX_SIDE_PX:
        raise ValueError(f"Image is too large: at most {MAX_SIDE_PX}px on the longer side.")
    if threshold is not None and not 0 < threshold <= MAX_THRESHOLD:
        raise ValueError(f"Distance threshold: need a value above 0 and at most {MAX_THRESHOLD:g}.")


def _to_pil(img):
    """OpenCV gray / BGR(A) array -> PIL image (what the notebook gets from ``Image.open``)."""
    if img.ndim == 2:
        return Image.fromarray(np.ascontiguousarray(img))
    return Image.fromarray(cv2.cvtColor(np.ascontiguousarray(img[..., :3]), cv2.COLOR_BGR2RGB))


def _to_bgr(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(img[..., :3])


def _panel(img_bgr, title, height=PANEL_H):
    """Scale a BGR picture to ``height`` pixels high and put a caption on top. Returns an RGB panel for ``_montage``."""
    h, w = img_bgr.shape[:2]
    scale = height / h
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    small = cv2.resize(img_bgr, (max(1, int(round(w * scale))), height), interpolation=interp)
    return _titled(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), title)


def _gray_panel(vec, size, title, stretch=False, height=PANEL_H):
    """A flat [0, 1] vector as a gray picture panel. ``stretch`` min-max scales it (needed for eigenfaces)."""
    w, h = size
    im = vec.reshape(h, w)
    if stretch:
        lo, hi = float(im.min()), float(im.max())
        im = (im - lo) / (hi - lo) if hi > lo else np.zeros_like(im)
    g = np.clip(np.rint(im * 255), 0, 255).astype(np.uint8)
    return _panel(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), title, height)


def _nearest(model, wvec):
    """Notebook ``recognize``: distances from the new face to every training face in face space."""
    d = np.linalg.norm(model["train_weights"] - wvec, axis=1)
    i = int(np.argmin(d))
    return d, i


def _ranking(model, d, top=3):
    """Best distance per person, closest first: [(name, distance), ...]."""
    best = {}
    for dist, label in zip(d, model["train_labels"]):
        label = int(label)
        if label not in best or dist < best[label]:
            best[label] = float(dist)
    ranked = sorted(best.items(), key=lambda kv: kv[1])[:top]
    return [(model["person_names"][label], dist) for label, dist in ranked]


def run_face_recognize(img, threshold=DEFAULT_THRESHOLD):
    """Notebook section 7: who is this? Returns (picture: new image | matched photo | reconstruction, info)."""
    _check(img, threshold)
    model = load_model()
    t0 = time.perf_counter()
    with _LOCK:
        x = preprocess(_to_pil(img), model["img_size"])
        wvec = project(x, model["mean_face"], model["eigenfaces"])
        d, i = _nearest(model, wvec)
    elapsed = time.perf_counter() - t0
    dist = float(d[i])
    k = model["eigenfaces"].shape[1]
    ranking = ", ".join(f"{n} ({v:.2f})" for n, v in _ranking(model, d))

    recon = model["mean_face"] + wvec @ model["eigenfaces"].T
    panels = [_panel(_to_bgr(img), "New image")]

    if dist > threshold:
        panels.append(_gray_panel(recon, model["img_size"], f"Reconstruction ({k} eigenfaces)"))
        info = (f"Eigenfaces — NO MATCH: closest distance {dist:.2f} > threshold {threshold:g} "
                f"(closest people: {ranking}) | {k} eigenfaces, {len(model['train_labels'])} known faces, "
                f"{len(model['person_names'])} people | {elapsed * 1000:.0f} ms"
                " — raise the threshold if this person should be known")
        return _montage(panels), info

    name = model["person_names"][int(model["train_labels"][i])]
    selected = find_selected_image(name)
    if selected is not None:
        photo = cv2.imread(selected)
        panels.append(_panel(photo, f"Match: {name} (distance {dist:.2f})"))
    panels.append(_gray_panel(recon, model["img_size"], f"Reconstruction ({k} eigenfaces)"))
    info = (f"Eigenfaces — MATCH: {name}, distance {dist:.2f} <= threshold {threshold:g} "
            f"(closest people: {ranking}) | {k} eigenfaces, {len(model['train_labels'])} known faces, "
            f"{len(model['person_names'])} people | {elapsed * 1000:.0f} ms"
            + ("" if selected else f" — no photo named '{name}' in the selected-images folder"))
    return _montage(panels), info


def run_eigenfaces_view(img):
    """Notebook section 5: mean face, first eigenfaces, and the new image next to its reconstruction."""
    _check(img)
    model = load_model()
    size = model["img_size"]
    t0 = time.perf_counter()
    with _LOCK:
        x = preprocess(_to_pil(img), size)
        wvec = project(x, model["mean_face"], model["eigenfaces"])
        recon = model["mean_face"] + wvec @ model["eigenfaces"].T
    elapsed = time.perf_counter() - t0
    k = model["eigenfaces"].shape[1]
    err = float(np.sqrt(np.mean((x - recon) ** 2)))

    hh = VIEW_PANEL_H
    panels = [_gray_panel(model["mean_face"], size, "Mean face", height=hh)]
    for j in range(min(N_EIGENFACES_SHOWN, k)):
        panels.append(_gray_panel(model["eigenfaces"][:, j], size, f"Eigenface {j + 1}", stretch=True, height=hh))
    top = _montage(panels)
    bottom = _montage([
        _gray_panel(x, size, f"Input ({size[0]}x{size[1]} gray)", height=hh),
        _gray_panel(recon, size, f"Reconstructed ({k} eigenfaces)", height=hh),
    ])
    width = max(top.shape[1], bottom.shape[1])

    def pad(im):
        return np.pad(im, ((0, 8), (0, width - im.shape[1]), (0, 0)), constant_values=255)

    picture = np.vstack([pad(top), pad(bottom)])
    info = (f"Eigenfaces — mean face and the first {min(N_EIGENFACES_SHOWN, k)} of {k} eigenfaces; the new image "
            f"is projected on all {k} and rebuilt from them (RMS error {err:.4f} on a 0-1 scale) | "
            f"{elapsed * 1000:.0f} ms")
    return picture, info