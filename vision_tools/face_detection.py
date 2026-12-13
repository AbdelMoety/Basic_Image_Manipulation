"""
Face detection with Viola-Jones (OpenCV Haar cascades), ported from ``face_detection_viola_jones.ipynb``.

PART 1 -- the notebook code
    ``load_cascade``, ``detect_faces`` and ``draw_faces`` follow the notebook line by line (same names,
    same algorithm: histogram equalisation -> frontal cascade -> profile cascade + mirrored profile
    cascade -> ``groupRectangles`` merge).  Only two things differ, both forced by running inside a web
    server instead of a notebook:
      * the notebook reads SCALE_FACTOR / MIN_NEIGHBORS / ... from global variables; here they are
        function arguments (the web form supplies them), and the two cascades are passed in;
      * a missing cascade file is downloaded into ``vision_tools/cascades/`` instead of the current
        working directory (newer OpenCV wheels do not bundle the XML files).
    The notebook's defaults are kept in the ``DEFAULT_*`` constants below.

PART 2 -- web glue
    ``run_face_detect`` (notebook sections 3-4: boxes drawn on the image) and ``run_face_crops``
    (notebook section 5: the 100x100 grey crops, e.g. as input for PCA / eigenfaces) take the decoded
    upload and return ``(picture, info text)`` like every other ``run_*`` function in this package.
"""
import os
import threading
import time
import urllib.request
from functools import lru_cache

import cv2
import numpy as np

from .unsupervised_seg import _montage, _titled

# =====================================================================================================
#                                          NOTEBOOK CODE
# =====================================================================================================

# ---- notebook cell 2: configuration (the notebook's values are the defaults of the web form) ----
DEFAULT_SCALE_FACTOR = 1.1      # smaller (e.g. 1.05) = more thorough but slower
DEFAULT_MIN_NEIGHBORS = 15      # higher = fewer false positives, lower = fewer misses
DEFAULT_MIN_SIZE = 30           # smallest face to look for, in px (the notebook uses (30, 30))
DEFAULT_EQUALIZE_HIST = True    # helps with varied illumination
DEFAULT_USE_PROFILE = True      # also search for side-view faces

# ---- notebook cell 4: cascade loading ----
BASE_URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/"
CASCADE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cascades")


def load_cascade(filename):
    """Load a Haar cascade from OpenCV's data folder; download it if it's missing."""
    path = os.path.join(getattr(cv2.data, "haarcascades", ""), filename)
    if not os.path.exists(path):
        os.makedirs(CASCADE_DIR, exist_ok=True)
        path = os.path.join(CASCADE_DIR, filename)          # local copy (was: next to the notebook)
        if not os.path.exists(path):
            print("Downloading", filename)
            tmp = path + ".part"
            urllib.request.urlretrieve(BASE_URL + filename, tmp)
            os.replace(tmp, path)
    cascade = cv2.CascadeClassifier(path)
    assert not cascade.empty(), f"Failed to load {filename}"
    return cascade


def detect_faces(image_bgr, frontal_cascade, profile_cascade,
                 scale_factor=DEFAULT_SCALE_FACTOR, min_neighbors=DEFAULT_MIN_NEIGHBORS,
                 min_size=DEFAULT_MIN_SIZE, equalize_hist=DEFAULT_EQUALIZE_HIST,
                 use_profile=DEFAULT_USE_PROFILE):
    """Return an (N, 4) array of face boxes as (x, y, w, h)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    if equalize_hist:
        gray = cv2.equalizeHist(gray)

    kwargs = dict(scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=(min_size, min_size))
    boxes = list(frontal_cascade.detectMultiScale(gray, **kwargs))

    if use_profile:
        boxes += list(profile_cascade.detectMultiScale(gray, **kwargs))
        # also try mirrored image to catch faces looking the other way
        flipped = cv2.flip(gray, 1)
        W = gray.shape[1]
        for (x, y, w, h) in profile_cascade.detectMultiScale(flipped, **kwargs):
            boxes.append((W - x - w, y, w, h))
        # merge overlapping boxes from the different detectors
        if boxes:
            rects = [list(map(int, b)) for b in boxes]
            rects, _ = cv2.groupRectangles(rects * 2, groupThreshold=1, eps=0.3)
            boxes = list(rects)

    return np.array(boxes, dtype=int).reshape(-1, 4)


def draw_faces(image_bgr, boxes, color=(0, 255, 0), thickness=2):
    out = image_bgr.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
    return out


# =====================================================================================================
#                                          WEB GLUE
# =====================================================================================================
MIN_SIDE_PX = 24
MAX_SIDE_PX = 4000
CROP_SIZE = 100             # notebook section 5: fixed size, ready for PCA
MAX_CROPS = 10              # crops shown in one picture
_LOCK = threading.Lock()    # a CascadeClassifier is not safe to share between threads


@lru_cache(maxsize=1)
def get_cascades():
    """(frontal, profile) cascades, loaded once on first use (so importing this module never needs the network)."""
    return (load_cascade("haarcascade_frontalface_default.xml"),
            load_cascade("haarcascade_profileface.xml"))


def _check(img, scale_factor, min_neighbors, min_size):
    if img is None or img.ndim not in (2, 3):
        raise ValueError("Could not read the image.")
    if min(img.shape[:2]) < MIN_SIDE_PX:
        raise ValueError(f"Image is too small: need at least {MIN_SIDE_PX}px on each side.")
    if max(img.shape[:2]) > MAX_SIDE_PX:
        raise ValueError(f"Image is too large: at most {MAX_SIDE_PX}px on the longer side.")
    if not 1.01 <= scale_factor <= 2:
        raise ValueError("Scale factor: need a value between 1.01 and 2.")
    if not 1 <= min_neighbors <= 100:
        raise ValueError("Min neighbours: need 1-100.")
    if not 10 <= min_size <= 500:
        raise ValueError("Min face size: need 10-500px.")


def _to_bgr(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(img[..., :3])


def find_faces(img, scale_factor=DEFAULT_SCALE_FACTOR, min_neighbors=DEFAULT_MIN_NEIGHBORS,
               min_size=DEFAULT_MIN_SIZE, equalize_hist=DEFAULT_EQUALIZE_HIST, use_profile=DEFAULT_USE_PROFILE):
    """Validated detection on a gray or BGR array. Returns (BGR image, boxes sorted left to right, seconds)."""
    _check(img, scale_factor, min_neighbors, min_size)
    bgr = _to_bgr(img)
    frontal, profile = get_cascades()
    t0 = time.perf_counter()
    with _LOCK:
        boxes = detect_faces(bgr, frontal, profile, scale_factor, min_neighbors, min_size,
                             equalize_hist, use_profile)
    elapsed = time.perf_counter() - t0
    order = np.lexsort((boxes[:, 1], boxes[:, 0])) if len(boxes) else []    # by x, then y: stable numbering
    return bgr, boxes[order], elapsed


def _settings(scale_factor, min_neighbors, min_size, equalize_hist, use_profile):
    return (f"scale {scale_factor:g}, min neighbours {min_neighbors}, min size {min_size}px, "
            f"equalisation {'on' if equalize_hist else 'off'}, "
            f"{'frontal + profile (+ mirrored)' if use_profile else 'frontal only'}")


def run_face_detect(img, scale_factor=DEFAULT_SCALE_FACTOR, min_neighbors=DEFAULT_MIN_NEIGHBORS,
                    min_size=DEFAULT_MIN_SIZE, equalize_hist=DEFAULT_EQUALIZE_HIST,
                    use_profile=DEFAULT_USE_PROFILE):
    """Notebook sections 3-4: boxes drawn on the image. Returns (BGR picture, info text)."""
    bgr, boxes, elapsed = find_faces(img, scale_factor, min_neighbors, min_size, equalize_hist, use_profile)
    h, w = bgr.shape[:2]
    thickness = max(2, int(round(max(h, w) / 400)))
    result = draw_faces(bgr, boxes, thickness=thickness)
    for i, (x, y, bw, bh) in enumerate(boxes, 1):                   # number the boxes like the info list
        cv2.putText(result, str(i), (int(x) + 3, int(y) + max(14, thickness * 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.5, thickness * 0.25), (0, 255, 0), max(1, thickness - 1), cv2.LINE_AA)

    settings = _settings(scale_factor, min_neighbors, min_size, equalize_hist, use_profile)
    if len(boxes) == 0:
        info = (f"Viola-Jones — no faces detected in the {w}×{h}px image ({settings}) | {elapsed * 1000:.0f} ms"
                " — try a lower min-neighbours value or scale factor")
    else:
        listing = "; ".join(f"Face {i}: x={x}, y={y}, w={bw}, h={bh}" for i, (x, y, bw, bh) in enumerate(boxes, 1))
        info = (f"Viola-Jones — {len(boxes)} face(s) detected in the {w}×{h}px image ({settings}) | "
                f"{elapsed * 1000:.0f} ms | {listing}")
    return result, info


def crop_faces(bgr, boxes, size=CROP_SIZE):
    """Notebook section 5: fixed-size grey crops of the detected faces."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return [cv2.resize(gray[y:y + h, x:x + w], (size, size)) for (x, y, w, h) in boxes]


def run_face_crops(img, scale_factor=DEFAULT_SCALE_FACTOR, min_neighbors=DEFAULT_MIN_NEIGHBORS,
                   min_size=DEFAULT_MIN_SIZE, equalize_hist=DEFAULT_EQUALIZE_HIST,
                   use_profile=DEFAULT_USE_PROFILE):
    """Notebook section 5: the detected faces cut out as 100x100 grey images. Returns (BGR picture, info text)."""
    bgr, boxes, elapsed = find_faces(img, scale_factor, min_neighbors, min_size, equalize_hist, use_profile)
    if len(boxes) == 0:
        raise ValueError("No faces detected, so there is nothing to crop. "
                         "Try a lower min-neighbours value or scale factor.")
    shown = boxes[:MAX_CROPS]
    crops = crop_faces(bgr, shown)
    panels = [_titled(c, f"Face {i} ({bw}×{bh})") for i, (c, (_, _, bw, bh)) in enumerate(zip(crops, shown), 1)]
    picture = _montage(panels)
    extra = f" — showing the first {MAX_CROPS}" if len(boxes) > MAX_CROPS else ""
    info = (f"Face crops — {len(boxes)} face(s) cut out as {CROP_SIZE}×{CROP_SIZE}px grey images{extra} "
            f"({_settings(scale_factor, min_neighbors, min_size, equalize_hist, use_profile)}) | "
            f"{elapsed * 1000:.0f} ms")
    return picture, info