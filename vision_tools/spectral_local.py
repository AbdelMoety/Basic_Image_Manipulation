"""
Project 4(a): Spectral (multi-level Otsu) thresholding and Local (mean) adaptive thresholding.

PART 1 -- the notebook code, copied UNCHANGED
    Every function in the "NOTEBOOK CODE" section below is copied character-for-character from
    ``CV_A4.ipynb`` (same names, same bodies, same comments).  Do not edit it here: if the notebook
    changes, regenerate this section from the notebook instead.  Only the notebook's image-loading and
    plotting cells are left out.  ``multi_otsu_threshold(image, 2)`` is the classic Otsu threshold,
    ``num_classes >= 3`` is spectral thresholding (several modes of the histogram).

PART 2 -- web glue
    * ``fast_*`` functions give the SAME results as the notebook functions but use NumPy instead of
      Python loops (the notebook visits every pixel / every threshold combination in Python, which is
      fine in Colab but too slow for a web request: 4 classes is ~2.7 million combinations).
      ``tests.py`` checks each ``fast_*`` function against the notebook function.
    * ``run_spectral`` / ``run_local_mean`` turn an uploaded image into the arrays the functions expect
      and lay the result out as a picture (the same panels as the notebook's figures).
"""
import time

import cv2
import numpy as np

from .unsupervised_seg import _montage, _titled

# =====================================================================================================
#                                     NOTEBOOK CODE (unchanged)
# =====================================================================================================


# ---- notebook cell 2: histogram ----
def calculate_histogram(image):
    histogram = np.zeros(256, dtype=int)

    height, width = image.shape

    for i in range(height):
        for j in range(width):
            intensity = image[i, j]
            histogram[intensity] += 1

    return histogram


# ---- notebook cell 4: multi-level Otsu (spectral) thresholds ----
def multi_otsu_threshold(image, num_classes=3):

    histogram = calculate_histogram(image)

    total_pixels = image.size

    # Normalize histogram into probabilities
    probabilities = histogram / total_pixels

    # Calculate cumulative probability and cumulative mean
    cumulative_prob = np.zeros(256)
    cumulative_mean = np.zeros(256)

    for i in range(256):
        if i == 0:
            cumulative_prob[i] = probabilities[i]
            cumulative_mean[i] = i * probabilities[i]
        else:
            cumulative_prob[i] = cumulative_prob[i - 1] + probabilities[i]
            cumulative_mean[i] = cumulative_mean[i - 1] + i * probabilities[i]

    total_mean = cumulative_mean[255]

    best_variance = -1
    best_thresholds = None

    # Search for the best combination of thresholds
    def search_thresholds(start, thresholds):

        nonlocal best_variance, best_thresholds

        if len(thresholds) == num_classes - 1:

            # Add the final intensity value
            all_thresholds = thresholds + [255]

            boundaries = [-1] + all_thresholds

            between_variance = 0

            for k in range(num_classes):

                lower = boundaries[k] + 1
                upper = boundaries[k + 1]

                if lower > upper:
                    return

                if lower == 0:
                    class_prob = cumulative_prob[upper]
                    class_mean = cumulative_mean[upper]
                else:
                    class_prob = (
                        cumulative_prob[upper] -
                        cumulative_prob[lower - 1]
                    )

                    class_mean = (
                        cumulative_mean[upper] -
                        cumulative_mean[lower - 1]
                    )

                # Avoid empty classes
                if class_prob == 0:
                    return

                class_mean = class_mean / class_prob

                between_variance += (
                    class_prob * (class_mean - total_mean) ** 2
                )

            if between_variance > best_variance:
                best_variance = between_variance
                best_thresholds = thresholds.copy()

            return

        # Try all possible threshold values
        for t in range(start, 256):

            search_thresholds(t + 1, thresholds + [t])

    search_thresholds(0, [])

    return best_thresholds


# ---- notebook cell 5: label every pixel with its class ----
def apply_multi_threshold(image, thresholds):

    result = np.zeros(image.shape, dtype=np.uint8)

    num_classes = len(thresholds) + 1

    for i in range(image.shape[0]):
        for j in range(image.shape[1]):

            intensity = image[i, j]

            class_index = 0

            for threshold in thresholds:
                if intensity > threshold:
                    class_index += 1
                else:
                    break

            # Assign an intensity to each class
            result[i, j] = int(
                class_index * 255 / (num_classes - 1)
            )

    return result


# ---- notebook cell 8: integral image ----
def calculate_integral_image(image):

    height, width = image.shape

    integral = np.zeros((height + 1, width + 1), dtype=np.float64)

    for i in range(1, height + 1):

        row_sum = 0

        for j in range(1, width + 1):

            row_sum += image[i - 1, j - 1]

            integral[i, j] = integral[i - 1, j] + row_sum

    return integral


# ---- notebook cell 9: local adaptive (mean) thresholding ----
def local_thresholding(image, window_size=31, C=5):

    height, width = image.shape
    image = image.astype(np.float64)

    # Padding size
    pad = window_size // 2

    # Pad the original image using reflection
    padded = np.pad(
        image,
        ((pad, pad), (pad, pad)),
        mode='reflect'
    )

    # Calculate integral image for padded image
    integral = calculate_integral_image(padded)

    result = np.zeros((height, width), dtype=np.uint8)

    for i in range(height):
        for j in range(width):

            # Coordinates of the local window
            y1 = i
            x1 = j

            y2 = i + window_size
            x2 = j + window_size

            # Calculate local sum using integral image
            local_sum = (
                integral[y2, x2]
                - integral[y1, x2]
                - integral[y2, x1]
                + integral[y1, x1]
            )

            # Calculate local mean
            local_mean = local_sum / (window_size * window_size)

            # Calculate local threshold
            threshold = local_mean - C

            # Apply threshold
            if image[i, j] > threshold:
                result[i, j] = 255
            else:
                result[i, j] = 0

    return result


# =====================================================================================================
#                                     WEB GLUE (fast equivalents + pictures)
# =====================================================================================================
MIN_SIDE_PX = 16
MAX_SIDE_PX = 4000          # the fast versions are vectorised, so this is only a sanity limit
CLASSES_RANGE = (2, 6)      # 2 = Otsu, 3+ = spectral (multi-level) thresholding
MAX_WINDOW = 151
GRAY, BLACK = (255, 255, 255), (20, 20, 20)


def fast_histogram(image):
    """Same 256-bin count as ``calculate_histogram``."""
    return np.bincount(np.asarray(image, dtype=np.uint8).ravel(), minlength=256).astype(int)


def fast_multi_otsu(image, num_classes=3):
    """Same thresholds as ``multi_otsu_threshold`` (maximum between-class variance, no empty class),
    found by dynamic programming over the histogram instead of testing every combination.

    Between-class variance = sum_k w_k * (mu_k - mu_T)^2 = sum_k S_k^2 / w_k - mu_T^2, where w_k / S_k
    are the probability / intensity-weighted probability of class k.  mu_T is constant, so maximising
    sum_k S_k^2 / w_k is enough, and it splits into independent per-class terms -> DP over thresholds."""
    p = fast_histogram(image) / image.size
    cp = np.concatenate([[0.0], np.cumsum(p)])                       # cp[i] = P(intensity < i)
    cm = np.concatenate([[0.0], np.cumsum(np.arange(256) * p)])
    # cost[lo, hi] = S^2 / w for the class made of intensities lo..hi (-inf when empty / invalid)
    w = cp[None, 1:] - cp[:-1, None]
    s = cm[None, 1:] - cm[:-1, None]
    lo_i, hi_i = np.indices((256, 256))
    with np.errstate(divide="ignore", invalid="ignore"):
        cost = np.where((hi_i >= lo_i) & (w > 0), s ** 2 / w, -np.inf)

    best = np.full((num_classes + 1, 257), -np.inf)               # best[k, n]: k classes cover 0..n-1
    arg = np.zeros((num_classes + 1, 257), dtype=int)
    best[0, 0] = 0.0
    for k in range(1, num_classes + 1):
        for hi in range(256):                                      # class k ends at intensity hi
            cand = best[k - 1, :hi + 1] + cost[:hi + 1, hi]        # class k starts at lo = 0..hi
            lo = int(np.argmax(cand))
            best[k, hi + 1], arg[k, hi + 1] = cand[lo], lo
    if not np.isfinite(best[num_classes, 256]):
        return None                                                # fewer grey levels than classes

    thresholds, n = [], 256
    for k in range(num_classes, 1, -1):
        n = arg[k, n]                                              # class k starts at n -> threshold n - 1
        thresholds.append(int(n) - 1)
    return sorted(thresholds)


def fast_apply_multi_threshold(image, thresholds):
    """Same result as ``apply_multi_threshold`` (class index = number of thresholds the pixel exceeds)."""
    classes = np.searchsorted(np.asarray(thresholds), image, side="left")
    return (classes * 255 // len(thresholds)).astype(np.uint8)


def fast_local_thresholding(image, window_size=31, C=5):
    """Same result as ``local_thresholding``: box mean from an integral image (cumulative sums)."""
    image = image.astype(np.float64)
    h, w = image.shape
    pad = window_size // 2
    padded = np.pad(image, ((pad, pad), (pad, pad)), mode="reflect")
    integral = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1))
    integral[1:, 1:] = padded.cumsum(0).cumsum(1)
    n = window_size
    local_sum = integral[n:n + h, n:n + w] - integral[:h, n:n + w] - integral[n:n + h, :w] + integral[:h, :w]
    return np.where(image > local_sum / (n * n) - C, 255, 0).astype(np.uint8)


# ---------------------------------------------------------------- picture layout
def _check(gray):
    if gray.ndim != 2:
        raise ValueError("These thresholding operations need a grayscale image.")
    if min(gray.shape) < MIN_SIDE_PX:
        raise ValueError(f"Image is too small: need at least {MIN_SIDE_PX}px on each side.")
    if max(gray.shape) > MAX_SIDE_PX:
        raise ValueError(f"Image is too large: at most {MAX_SIDE_PX}px on the longer side.")


def _histogram_panel(hist, thresholds, height, width=300):
    """Histogram of the image with a red line (and its value) at every threshold."""
    margin = 24
    panel = np.full((height, width, 3), 255, np.uint8)
    plot_h, plot_w = height - 2 * margin, width - 2 * margin
    x_of = lambda v: margin + int(round(v / 255 * (plot_w - 1)))
    top = max(hist.max(), 1)
    for v in range(256):
        bar = int(round(hist[v] / top * plot_h))
        if bar:
            cv2.line(panel, (x_of(v), height - margin), (x_of(v), height - margin - bar), (120, 120, 120), 1)
    cv2.line(panel, (margin, height - margin), (width - margin, height - margin), BLACK, 1)
    for i, t in enumerate(thresholds):
        x = x_of(t)
        cv2.line(panel, (x, margin // 2), (x, height - margin), (230, 0, 0), 2)   # panels are RGB (see _montage)
        cv2.putText(panel, f"T{i + 1}={t}", (min(x + 3, width - 62), margin + 12 + 14 * (i % 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 0, 0), 1, cv2.LINE_AA)
    for v in (0, 128, 255):
        cv2.putText(panel, str(v), (x_of(v) - 8, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, BLACK, 1, cv2.LINE_AA)
    return panel


def _rgb(gray):
    return np.stack([gray] * 3, -1)


# ---------------------------------------------------------------- operations
def run_spectral(gray, num_classes):
    """Spectral thresholding: ``num_classes`` grey-level classes. 2 classes = Otsu's method.
    Returns (BGR picture: original | histogram + thresholds | result, info text)."""
    _check(gray)
    lo, hi = CLASSES_RANGE
    if not lo <= num_classes <= hi:
        raise ValueError(f"Number of classes: need {lo}-{hi} (2 = Otsu).")
    t0 = time.perf_counter()
    thresholds = fast_multi_otsu(gray, num_classes)
    if thresholds is None:
        raise ValueError(f"The image has fewer than {num_classes} different grey levels.")
    result = fast_apply_multi_threshold(gray, thresholds)
    elapsed = time.perf_counter() - t0

    name = "Otsu (2 classes)" if num_classes == 2 else f"Spectral thresholding ({num_classes} classes)"
    hist = fast_histogram(gray)
    h = gray.shape[0] + 24
    panels = [
        _titled(_rgb(gray), "Original"),
        _titled(_histogram_panel(hist, thresholds, h - 24), "Histogram & thresholds"),
        _titled(_rgb(result), name),
    ]
    levels = ", ".join(str(int(round(c * 255 / (num_classes - 1)))) for c in range(num_classes))
    info = (
        f"{name} — thresholds {thresholds}, output grey levels {levels}, "
        f"image {gray.shape[1]}×{gray.shape[0]}px | {elapsed * 1000:.0f} ms"
    )
    return _montage(panels), info


def run_local_mean(gray, window_size, C):
    """Local adaptive thresholding: pixel > (mean of its window) - C. Returns (binary image, info)."""
    _check(gray)
    if window_size < 3 or window_size % 2 == 0 or window_size > MAX_WINDOW:
        raise ValueError(f"Window size: need an odd number from 3 to {MAX_WINDOW}.")
    t0 = time.perf_counter()
    result = fast_local_thresholding(gray, window_size, C)
    elapsed = time.perf_counter() - t0
    info = (
        f"Local adaptive mean thresholding via integral image (window {window_size}×{window_size}, "
        f"C = {C:g}: pixel is white when above local mean − C) | {elapsed * 1000:.0f} ms"
    )
    return result, info
