import os
import json
import time
import uuid
import cv2
from django.core.files.storage import FileSystemStorage
import numpy as np
from . import utils
from . import image_store
from . import sift
from . import unsupervised_seg
from . import spectral_local
from . import face_detection
from . import face_recognition_pca

VALID_DETECTIONS = ("lines", "circles", "ellipses")
CORNER_OPS = ("harris", "lambda_minus")
FACE_OPS = ("face_detect", "face_crops")                         # face_detection_viola_jones.ipynb (code in face_detection.py)
FACE_REC_OPS = ("face_recognize", "eigenfaces_view")             # CV_FP.ipynb (code in face_recognition_pca.py)
FACE_EVAL_OPS = ("face_roc",)                                    # performance report + ROC curve (no input image needed)
SIFT_OPS = ("sift_scale_space", "sift_keypoints", "sift_match_ssd", "sift_match_ncc")
SEG_OPS = ("kmeans_seg", "region_grow_seeded", "region_grow_auto")
CLUSTER_SEG_OPS = ("agglo_seg", "meanshift_seg")                     # Agglomerative_MeanShift_segmentation.ipynb (code in utils.py)
THRESH_NB_OPS = ("spectral_threshold", "local_threshold_mean")   # CV_A4.ipynb


def _get_shifted_fft(fs: FileSystemStorage, content_hash: str, image: np.ndarray):
    """Return (fft_shifted, cache_hit). Key = source file hash + final array shape + gray/color."""
    h, w = image.shape[:2]
    tag = "gray" if image.ndim == 2 else "color"
    cache_dir = fs.path("fft_cache")
    os.makedirs(cache_dir, exist_ok=True)
    base = f"{content_hash}_{h}x{w}_{tag}"
    cache_path = os.path.join(cache_dir, f"{base}.npy")

    if os.path.exists(cache_path):
        try:
            return np.load(cache_path), True
        except (OSError, ValueError):
            pass

    fft_shifted = utils.shifted_fft(image).astype(np.complex64)
    tmp_path = os.path.join(cache_dir, f"{base}.{uuid.uuid4().hex[:6]}.tmp.npy")
    np.save(tmp_path, fft_shifted)
    os.replace(tmp_path, cache_path)
    return fft_shifted, False


def otsu_threshold(gray: np.ndarray):
    """Otsu's method (notebook version): returns (best threshold, its between-class variance)."""
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    p = hist / hist.sum()
    intensity = np.arange(256)
    thresholds, variances = [], []
    for candidate in range(256):
        c_0_p, c_1_p = p[:candidate + 1], p[candidate + 1:]
        c_0_i, c_1_i = intensity[:candidate + 1], intensity[candidate + 1:]
        w_0, w_1 = c_0_p.sum(), c_1_p.sum()
        if w_0 > 0 and w_1 > 0:
            m_0 = (c_0_p * c_0_i).sum() / w_0
            m_1 = (c_1_p * c_1_i).sum() / w_1
            thresholds.append(candidate)
            variances.append(w_0 * w_1 * (m_0 - m_1) ** 2)
    best = int(np.argmax(variances))
    return thresholds[best], variances[best]


def _fmt_stages(tm: dict) -> str:
    """'pyramid 0.03s, keypoints 0.05s, descriptors 0.10s' from sift.sift()'s stage timings."""
    return (
        f"pyramid {tm['pyramid']:.2f}s, keypoints {tm['detect']:.2f}s, "
        f"descriptors {tm['descriptors']:.2f}s"
    )


def _color_canvas_like(img_bgr: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """BGR copy of the original image, resized to the same size as `gray`
    (so keypoints/corners found on the gray image line up with the colour pixels)."""
    h, w = gray.shape[:2]
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    img_bgr = img_bgr[..., :3]
    if img_bgr.shape[:2] != (h, w):
        img_bgr = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img_bgr, dtype=np.uint8).copy()


def process_image_upload(request_files, request_post):
    """
    Run the selected CV operation on uploaded image(s).
    request_files / request_post behave like Django request.FILES / request.POST.
    Returns a dict with optional keys: error, info, uploaded_image, processed_image, uploaded_image_2.
    """
    context = {}

    fs = FileSystemStorage()
    operation = request_post.get("filter_type", "sobel")
    apply_gray = request_post.get("convert_gray") in ("on", "true", "1", True)

    # Model evaluation (ROC curve): works on the saved eigenfaces model, so NO input image is needed.
    # It must run before the "primary image is required" check below.
    if operation in FACE_EVAL_OPS:
        try:
            thr = float(request_post.get("face_rec_threshold") or face_recognition_pca.DEFAULT_THRESHOLD)
            result_img, context["info"] = face_recognition_pca.run_face_roc(thr)
            out_filename = f"processed_{operation}_{uuid.uuid4().hex[:8]}.png"
            cv2.imwrite(fs.path(out_filename), result_img)
            context["processed_image"] = fs.url(out_filename)
        except Exception as e:
            context["error"] = f"Error processing image: {str(e)}"
        return context

    # Re-use an already-uploaded image (image_id) or save a new upload once (de-duplicated by content).
    src = image_store.resolve(fs, request_files, request_post, "image", "image_id")
    if src is None:
        context["error"] = "Primary image is required (or its earlier upload expired - select it again)."
        return context
    img1_id, img1_path, img1_url = src

    img1 = image_store.load_bgr(img1_id, img1_path)     # decoded once, then served from memory
    if img1 is None:
        context["error"] = "Could not decode the uploaded image."
        return context

    if apply_gray or operation == "rgb2gray":
        img1_work = image_store.load_gray(img1_id, img1)  # grayscale computed once per image
    else:
        img1_work = img1

    kernel_size = int(request_post.get("kernel_size") or 3)
    sigma = float(request_post.get("sigma") or 1.0)
    noise_mean = float(request_post.get("noise_mean") or 0.0)
    noise_sigma = float(request_post.get("noise_sigma") or 25.0)
    cutoff_low = float(request_post.get("cutoff_low") or 25.0)
    cutoff_high = float(request_post.get("cutoff_high") or 25.0)
    alpha = float(request_post.get("alpha") or 0.5)
    beta = float(request_post.get("beta") or 0.5)
    sp_amount = float(request_post.get("sp_amount") or 0.05)
    sp_salt_ratio = float(request_post.get("sp_salt_ratio") or 0.5)
    uniform_low = float(request_post.get("uniform_low") or -25.0)
    uniform_high = float(request_post.get("uniform_high") or 25.0)
    thresh_val = float(request_post.get("thresh_val") or 128.0)
    iter_diff = float(request_post.get("iter_diff") or 0.001)
    local_win = int(request_post.get("local_win") or 15)
    local_c = float(request_post.get("local_c") or 5.0)
    canny_low = float(request_post.get("canny_low") or 50)
    canny_high = float(request_post.get("canny_high") or 150)
    hough_thresh = int(float(request_post.get("hough_thresh") or 100))
    draw_on_image = request_post.get("draw_on_image") in ("on", "true", "1", True)
    circle_r_min = int(float(request_post.get("circle_r_min") or 20))
    circle_r_max = int(float(request_post.get("circle_r_max") or 100))
    circle_ratio = float(request_post.get("circle_ratio") or 0.4)
    circle_min_dist = float(request_post.get("circle_min_dist") or 15)
    circle_max = int(float(request_post.get("circle_max") or 20))
    ellipse_a_min = float(request_post.get("ellipse_a_min") or 15)
    ellipse_a_max = float(request_post.get("ellipse_a_max") or 100)
    ellipse_b_min = float(request_post.get("ellipse_b_min") or 8)
    ellipse_votes = float(request_post.get("ellipse_votes") or 15)
    ellipse_support = float(request_post.get("ellipse_support") or 0.75)
    ellipse_max = int(float(request_post.get("ellipse_max") or 10))
    snake_points = int(float(request_post.get("snake_points") or 60))
    snake_alpha = float(request_post.get("snake_alpha") or 1.0)
    snake_beta = float(request_post.get("snake_beta") or 1.0)
    snake_gamma = float(request_post.get("snake_gamma") or 1.2)
    snake_iters = int(float(request_post.get("snake_iters") or 300))
    snake_radius = int(float(request_post.get("snake_radius") or 1))
    snake_sync = request_post.get("snake_sync") in ("on", "true", "1", True)
    sift_ratio = float(request_post.get("sift_ratio") or 0.8)
    sift_contrast = float(request_post.get("sift_contrast") or 0.01)
    sift_edge_ratio = float(request_post.get("sift_edge_ratio") or 10)
    sift_max_size = int(float(request_post.get("sift_max_size") or 400))
    sift_draw = int(float(request_post.get("sift_draw") or 60))
    harris_k = float(request_post.get("harris_k") or 0.04)
    harris_thresh = float(request_post.get("harris_thresh") or 0.01)
    lm_thresh = float(request_post.get("lm_thresh") or 0.10)
    corner_sigma = float(request_post.get("corner_sigma") or 1.5)
    corner_radius = int(float(request_post.get("corner_radius") or 5))
    corner_max_size = int(float(request_post.get("corner_max_size") or 400))
    seg_k = int(float(request_post.get("seg_k") or 4))
    seg_space = request_post.get("seg_space") or "lab"
    seg_spatial = float(request_post.get("seg_spatial") or 0.0)
    seg_max_size = int(float(request_post.get("seg_max_size") or unsupervised_seg.MAX_SIDE))
    rg_thresh = float(request_post.get("rg_thresh") or 12.0)
    rg_criterion = request_post.get("rg_criterion") or "mean"
    rg_connectivity = int(float(request_post.get("rg_connectivity") or 8))
    rg_min_pct = float(request_post.get("rg_min_pct") or 0.3)
    spec_classes = int(float(request_post.get("spec_classes") or 3))
    cl_k = int(float(request_post.get("cl_k") or 5))
    cl_linkage = request_post.get("cl_linkage") or "ward"
    cl_quantile = float(request_post.get("cl_quantile") or 0.1)
    cl_width = int(float(request_post.get("cl_width") or utils.CLUSTER_DEFAULT_WIDTH))
    face_scale = float(request_post.get("face_scale") or face_detection.DEFAULT_SCALE_FACTOR)
    face_neighbors = int(float(request_post.get("face_neighbors") or face_detection.DEFAULT_MIN_NEIGHBORS))
    face_min_size = int(float(request_post.get("face_min_size") or face_detection.DEFAULT_MIN_SIZE))
    face_equalize = request_post.get("face_equalize") in ("on", "true", "1", True)
    face_profile = request_post.get("face_profile") in ("on", "true", "1", True)
    face_rec_threshold = float(request_post.get("face_rec_threshold") or face_recognition_pca.DEFAULT_THRESHOLD)

    if kernel_size < 3:
        kernel_size = 3
    elif kernel_size % 2 == 0:
        kernel_size += 1

    if local_win < 3:
        local_win = 3
    elif local_win % 2 == 0:
        local_win += 1

    try:
        result_img = None

        if operation == "rgb2gray":
            result_img = img1_work

        elif operation == "awgn":
            result_img = utils.add_awgn(img1_work, mean=noise_mean, sigma=noise_sigma)

        elif operation == "salt_pepper":
            result_img = utils.add_salt_and_pepper_noise(
                img1_work, amount=sp_amount, salt_ratio=sp_salt_ratio
            )
            context["info"] = (
                f"Salt & Pepper Noise — Amount: {sp_amount * 100:.1f}% of pixels, "
                f"Salt ratio: {sp_salt_ratio * 100:.0f}%"
            )

        elif operation == "uniform_noise":
            result_img = utils.add_uniform_noise(img1_work, low=uniform_low, high=uniform_high)
            context["info"] = f"Uniform Noise U({uniform_low:g}, {uniform_high:g})"

        elif operation == "mean":
            result_img = utils.mean_filter(img1_work, kernel_size=kernel_size)

        elif operation == "gaussian":
            result_img = utils.gaussian_filter(img1_work, kernel_size=kernel_size, sigma=sigma)

        elif operation == "median":
            result_img = utils.median_filter(img1_work, kernel_size=kernel_size)

        elif operation == "sobel":
            result_img , _ , _ , _ = utils.sobel_edge_detection(img1_work)

        elif operation == "prewitt":
            result_img , _ , _ , _ = utils.prewitt_edge_detection(img1_work)

        elif operation == "roberts":
            result_img , _ , _ , _ = utils.roberts_edge_detection(img1_work)

        elif operation == "auto_canny":
            result_img, (low, high) = utils.auto_canny(
                img1_work,
                low_threshold=canny_low,
                high_threshold=canny_high,
                blur_ksize=kernel_size,
            )
            context["info"] = (
                f"Canny Thresholds — Low: {low}, High: {high} "
                f"(Blur Kernel: {kernel_size}×{kernel_size})"
            )

        elif operation == "manual_canny":
            # Canny runs ONCE; every selected detector reuses the same edge map.
            raw_det = request_post.get("detections") or ""
            detections = [d for d in (s.strip() for s in raw_det.split(",")) if d]
            unknown = [d for d in detections if d not in VALID_DETECTIONS]
            if unknown:
                raise ValueError(f"Unknown detection type(s): {', '.join(unknown)}")

            edges = image_store.get_edges(
                img1_id, img1_work, canny_low, canny_high, sigma, kernel_size
            )
            theta = None
            if "circles" in detections or "ellipses" in detections:
                theta = image_store.get_theta(img1_id, img1_work, sigma, kernel_size)
            info_parts = [
                f"Manual Canny — Low: {canny_low:g}, High: {canny_high:g} "
                f"(Gaussian: {kernel_size}×{kernel_size}, σ = {sigma:g}), "
                f"{int((edges > 0).sum())} edge pixels"
            ]

            # Draw on the original (colour) upload, or on the edge map when unchecked
            canvas = img1 if (detections and draw_on_image) else edges
            result_img = canvas

            if "lines" in detections:
                rhos, thetas, votes = utils.hough_transform(edges, threshold=hough_thresh)
                result_img = utils.draw_hough_lines(result_img, rhos, thetas)
                info_parts.append(f"{len(rhos)} line(s) (vote threshold {hough_thresh})")

            if "circles" in detections:
                if circle_r_min < 1 or circle_r_max <= circle_r_min:
                    raise ValueError("Circle radii: need 1 <= min radius < max radius.")
                h_img, w_img = img1_work.shape[:2]
                r_step = utils.circle_radius_step(h_img, w_img, circle_r_min, circle_r_max)
                circles, _ = utils.hough_circles(
                    img1_work,
                    r_min=circle_r_min,
                    r_max=circle_r_max,
                    low_threshold=canny_low,
                    high_threshold=canny_high,
                    sigma=sigma,
                    gaussian_kernel_size=kernel_size,
                    r_step=r_step,
                    threshold_ratio=circle_ratio,
                    min_dist=circle_min_dist,
                    max_circles=circle_max,
                    edges=edges,
                    theta=theta,
                )
                result_img = utils.draw_circles(result_img, circles)
                info_parts.append(
                    f"{len(circles)} circle(s) (radius {circle_r_min}–{circle_r_max}px, step {r_step}, "
                    f"min support {circle_ratio * 100:.0f}%)"
                    + (" — radius step raised automatically to fit memory" if r_step > 1 else "")
                )

            if "ellipses" in detections:
                if ellipse_b_min < 1 or ellipse_a_min < ellipse_b_min or ellipse_a_max <= ellipse_a_min:
                    raise ValueError(
                        "Ellipse axes: need 1 <= min minor axis <= min major axis < max major axis."
                    )
                ellipses, _ = utils.hough_ellipses(
                    img1_work,
                    a_min=ellipse_a_min,
                    a_max=ellipse_a_max,
                    b_min=ellipse_b_min,
                    low_threshold=canny_low,
                    high_threshold=canny_high,
                    sigma=sigma,
                    gaussian_kernel_size=kernel_size,
                    min_votes=ellipse_votes,
                    min_support=ellipse_support,
                    max_ellipses=ellipse_max,
                    edges=edges,
                    theta=theta,
                )
                result_img = utils.draw_ellipses(result_img, ellipses)
                info_parts.append(
                    f"{len(ellipses)} ellipse(s) (semi-major {ellipse_a_min:g}–{ellipse_a_max:g}px, "
                    f"min semi-minor {ellipse_b_min:g}px, min outline support {ellipse_support * 100:.0f}%)"
                )

            if detections:
                info_parts.append(
                    f"drawn on {'the original image' if draw_on_image else 'the edge map'}"
                )
            context["info"] = " | ".join(info_parts)

        elif operation == "snake":
            raw = request_post.get("snake_contour")
            if not raw:
                raise ValueError("Draw the initial contour first (Draw contour button).")
            try:
                drawn = json.loads(raw)
            except json.JSONDecodeError:
                raise ValueError("Initial contour is not valid JSON.")

            res = utils.snake_segmentation(
                img1, drawn, n_points=snake_points,
                alpha=snake_alpha, beta=snake_beta, gamma=snake_gamma,
                max_iterations=snake_iters, search_radius=max(1, snake_radius),
                sigma=sigma, synchronous=snake_sync,
            )
            canvas = img1 if draw_on_image else res["smoothed"]
            result_img = utils.draw_contour(canvas, res["initial"], color=(255, 128, 0), thickness=1, show_points=False)
            result_img = utils.draw_contour(result_img, res["final"], color=(0, 255, 255), thickness=2)

            context["chain_code"] = "".join(map(str, res["chain"]))
            context["stats"] = {
                "perimeter": round(float(res["perimeter"]), 2),
                "area": round(float(res["area"]), 2),
                "iterations": int(res["iterations"]),
                "points": int(len(res["final"])),
            }
            context["info"] = (
                f"Snake — {len(res['final'])} points, {res['iterations']} iterations, "
                f"start pixel (row, col) = {res['start']}, chain length {len(res['chain'])}, "
                f"perimeter = {res['perimeter']:.2f}px, area = {res['area']:.2f}px² "
                f"(orange = initial, yellow = final)"
            )

        elif operation == "contour_measure":
            raw = request_post.get("snake_contour")
            if not raw:
                raise ValueError("Draw the contour first (Draw contour button).")
            try:
                pts = np.asarray(json.loads(raw), dtype=float)
            except json.JSONDecodeError:
                raise ValueError("Contour is not valid JSON.")
            if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
                raise ValueError("Draw at least 3 points for the contour.")

            h_img, w_img = img1.shape[:2]
            contour = np.rint(pts[:, ::-1]).astype(np.int64)          # (x, y) -> (row, col)
            contour[:, 0] = np.clip(contour[:, 0], 0, h_img - 1)
            contour[:, 1] = np.clip(contour[:, 1], 0, w_img - 1)

            start, chain, _ = utils.generate_chain_code(contour)
            perimeter = utils.calculate_perimeter(chain)
            area = utils.calculate_area(contour)

            canvas = img1 if draw_on_image else img1_work
            result_img = utils.draw_contour(canvas, contour, color=(0, 255, 255), thickness=2)

            context["chain_code"] = "".join(map(str, chain))
            context["stats"] = {
                "perimeter": round(float(perimeter), 2),
                "area": round(float(area), 2),
                "points": int(len(contour)),
            }
            context["info"] = (
                f"Contour measurements — {len(contour)} points, start pixel (row, col) = {start}, "
                f"chain length {len(chain)}, perimeter = {perimeter:.2f}px, area = {area:.2f}px²"
            )

        elif operation in ("lowpass", "highpass"):
            cutoff = cutoff_low if operation == "lowpass" else cutoff_high
            content_hash = img1_id
            fft_shifted, cache_hit = _get_shifted_fft(fs, content_hash, img1_work)
            result_img = utils.frequency_filter_pipeline(
                img1_work, cutoff=cutoff, filter_type=operation, fft_shifted=fft_shifted
            )
            context["info"] = (
                f"{'Low' if operation == 'lowpass' else 'High'}-pass, cutoff = {cutoff} "
                f"(FFT {'loaded from cache' if cache_hit else 'computed and cached'})"
            )

        elif operation == "hybrid":
            src2 = image_store.resolve(fs, request_files, request_post, "image_2", "image_2_id")
            if src2 is None:
                context["error"] = "Please upload a second image to generate a Hybrid Image."
                return context
            img2_id, img2_path, img2_url = src2
            img2 = image_store.load_bgr(img2_id, img2_path)
            if img2 is None:
                context["error"] = "Could not decode the second uploaded image."
                return context

            img2_work = image_store.load_gray(img2_id, img2) if apply_gray else img2

            hashes = {1: img1_id, 2: img2_id}
            hits = {}

            def fft_getter(img, idx):
                fft, hit = _get_shifted_fft(fs, hashes[idx], img)
                hits[idx] = hit
                return fft

            result_img = utils.create_hybrid_image(
                img1_work,
                img2_work,
                cutoff_low=cutoff_low,
                cutoff_high=cutoff_high,
                alpha=alpha,
                beta=beta,
                fft_getter=fft_getter,
            )
            context["uploaded_image_2"] = img2_url
            context["info"] = (
                "Hybrid image — FFT cache: "
                f"image 1 {'hit' if hits.get(1) else 'miss'}, "
                f"image 2 {'hit' if hits.get(2) else 'miss'}"
            )

        
        elif operation in SIFT_OPS:
            if not 0 < sift_ratio <= 1:
                raise ValueError("Ratio test: need 0 < ratio <= 1.")
            if sift_contrast <= 0:
                raise ValueError("Contrast threshold must be greater than 0.")
            if sift_edge_ratio <= 1:
                raise ValueError("Edge ratio must be greater than 1.")
            if not 2 * sift.MIN_SIDE <= sift_max_size <= sift.MAX_SIZE_LIMIT:
                raise ValueError(
                    f"Max image size: need {2 * sift.MIN_SIDE}-{sift.MAX_SIZE_LIMIT}px "
                    "(SIFT here is CPU-only, so large images are capped)."
                )
            if sift_draw < 1:
                raise ValueError("Matches to draw: need at least 1.")

            cfg = sift.SiftConfig(contrast_thresh=sift_contrast, edge_ratio=sift_edge_ratio)
            # SIFT works on grayscale; shrink big images so the keypoint/matching stages stay fast.
            gray1 = sift.shrink(image_store.load_gray(img1_id, img1), sift_max_size)
            size_note = f"{gray1.shape[1]}×{gray1.shape[0]}px"
            settings = f"contrast ≥ {sift_contrast:g}, edge ratio {sift_edge_ratio:g}"

            if operation == "sift_scale_space":
                sift.check_size(gray1)
                n_oct = sift.num_octaves_for(gray1)
                gauss = sift.build_gaussian_pyramid(gray1.astype(np.float32) / 255.0, 1, cfg)
                dog = sift.build_dog_pyramid(gauss)
                result_img = sift.scale_space_montage(gauss[0], dog[0], cfg)
                context["info"] = (
                    f"Gaussian scale space & Difference of Gaussians — first octave "
                    f"({cfg.S + 3} Gaussian + {cfg.S + 2} DoG images, S = {cfg.S}, σ0 = {cfg.sigma0:g}); "
                    f"the full pyramid has {n_oct} octaves for this {size_note} image"
                )

            elif operation == "sift_keypoints":
                kps, desc, _, _, tm = sift.sift(gray1, cfg)
                # Detected on gray, drawn on the original colour image (same size as gray1).
                color1 = _color_canvas_like(img1, gray1)
                result_img = sift.draw_keypoints(
                    color1, kps, f"{len(kps)} keypoints (circle = scale, line = orientation)"
                )
                context["info"] = (
                    f"SIFT — {len(kps)} keypoints, {desc.shape[1]}-D descriptors, image {size_note}, "
                    f"{settings} | {sum(tm.values()):.2f}s"
                    + ("" if len(kps) else " — none found: try a lower contrast threshold")
                )

            else:  # sift_match_ssd / sift_match_ncc
                method = "ssd" if operation == "sift_match_ssd" else "ncc"
                src2 = image_store.resolve(fs, request_files, request_post, "image_2", "image_2_id")
                if src2 is None:
                    context["error"] = "Please upload a second image to match against."
                    return context
                img2_id, img2_path, img2_url = src2
                img2 = image_store.load_bgr(img2_id, img2_path)
                if img2 is None:
                    context["error"] = "Could not decode the second uploaded image."
                    return context
                gray2 = sift.shrink(image_store.load_gray(img2_id, img2), sift_max_size)

                # Colour versions (same size as the gray ones) used only for drawing the result.
                color1 = _color_canvas_like(img1, gray1)
                color2 = _color_canvas_like(img2, gray2)

                kps1, desc1, _, _, tm1 = sift.sift(gray1, cfg)
                kps2, desc2, _, _, tm2 = sift.sift(gray2, cfg)

                t0 = time.perf_counter()
                matches = sift.match(desc1, desc2, method, ratio=sift_ratio)
                match_time = time.perf_counter() - t0

                result_img, inliers = sift.draw_matches(
                    color1, kps1, color2, kps2, matches, method.upper(), max_draw=sift_draw
                )
                context["uploaded_image_2"] = img2_url
                parts = [
                    f"{method.upper()} matching — {len(matches)} matches "
                    f"(ratio test < {sift_ratio:g}) from {len(kps1)} / {len(kps2)} keypoints"
                ]
                if inliers is not None:
                    parts.append(f"RANSAC inliers {inliers}/{len(matches)}")
                total_time = sum(tm1.values()) + sum(tm2.values()) + match_time
                parts.append(
                    f"Time — image 1: {_fmt_stages(tm1)} | image 2: {_fmt_stages(tm2)} | "
                    f"{method.upper()} matching {match_time:.3f}s | "
                    f"total {total_time:.2f}s (excl. upload and drawing)"
                )
                parts.append(f"images resized to ≤ {sift_max_size}px, {settings}")
                if not len(kps1) or not len(kps2):
                    parts.append("an image has no keypoints: try a lower contrast threshold")
                context["info"] = " | ".join(parts)

        elif operation in SEG_OPS:
            # Project 4(b): the notebook's own k-means / region-growing code (unsupervised_seg.py).
            # Gray / colour is decided from the image itself (or forced gray by the grayscale toggle).
            if not 2 * unsupervised_seg.MIN_SIDE_PX <= seg_max_size <= unsupervised_seg.MAX_SIDE_LIMIT:
                raise ValueError(
                    f"Max image size: need {2 * unsupervised_seg.MIN_SIDE_PX}-{unsupervised_seg.MAX_SIDE_LIMIT}px "
                    "(region growing is pure Python, so large images are capped)."
                )

            if operation == "kmeans_seg":
                if not 2 <= seg_k <= 12:
                    raise ValueError("Number of clusters k: need 2-12.")
                if seg_space not in unsupervised_seg.KMEANS_SPACES:
                    raise ValueError("Colour space must be 'rgb' or 'lab'.")
                if not 0 <= seg_spatial <= 2:
                    raise ValueError("Position weight: need 0-2 (0 = colour only).")
                result_img, context["info"] = unsupervised_seg.run_kmeans(
                    img1_work, seg_k, space=seg_space, spatial_weight=seg_spatial, max_side=seg_max_size
                )
            else:
                if not 0 < rg_thresh <= 255:
                    raise ValueError("Threshold T must be greater than 0 and at most 255.")
                if rg_criterion not in unsupervised_seg.CRITERIA:
                    raise ValueError("Criterion must be 'mean' or 'seed'.")
                if rg_connectivity not in unsupervised_seg.CONNECTIVITIES:
                    raise ValueError("Connectivity must be 4 or 8.")

                if operation == "region_grow_seeded":
                    raw = request_post.get("rg_seeds")
                    if not raw:
                        raise ValueError("Place at least one seed first (Place seeds button).")
                    try:
                        seeds = [(float(r), float(c)) for r, c in json.loads(raw)]
                    except (ValueError, TypeError):
                        raise ValueError("Seeds are not valid: expected a list of [row, col] fractions.")
                    if not 1 <= len(seeds) <= 20:
                        raise ValueError("Use between 1 and 20 seeds.")
                    if any(not (0 <= r <= 1 and 0 <= c <= 1) for r, c in seeds):
                        raise ValueError("Seeds must lie inside the image.")
                    result_img, context["info"] = unsupervised_seg.run_region_seeded(
                        img1_work, seeds, rg_thresh, criterion=rg_criterion,
                        connectivity=rg_connectivity, max_side=seg_max_size,
                    )
                else:
                    if not 0 < rg_min_pct <= 50:
                        raise ValueError("Smallest region: need more than 0 and at most 50 % of the image.")
                    result_img, context["info"] = unsupervised_seg.run_region_auto(
                        img1_work, rg_thresh, min_pct=rg_min_pct, criterion=rg_criterion,
                        connectivity=rg_connectivity, max_side=seg_max_size,
                    )

        elif operation in CLUSTER_SEG_OPS:
            # Agglomerative / Mean Shift notebook (utils.py). Gray vs colour is decided from the
            # image itself (or forced gray by the grayscale toggle), like K-means above.
            if not utils.CLUSTER_MIN_WIDTH <= cl_width <= utils.CLUSTER_MAX_WIDTH:
                raise ValueError(
                    f"Working width: need {utils.CLUSTER_MIN_WIDTH}-{utils.CLUSTER_MAX_WIDTH}px "
                    "(these methods cluster every pixel, so the image is shrunk first)."
                )
            if operation == "agglo_seg":
                if not 2 <= cl_k <= 20:
                    raise ValueError("Number of clusters: need 2-20.")
                if cl_linkage not in utils.CLUSTER_LINKAGES:
                    raise ValueError("Linkage must be 'ward', 'average', 'complete' or 'single'.")
                result_img, context["info"] = utils.run_agglomerative(
                    img1_work, cl_k, linkage=cl_linkage, width=cl_width
                )
            else:
                if not 0.01 <= cl_quantile <= 0.5:
                    raise ValueError("Bandwidth quantile: need 0.01-0.5.")
                result_img, context["info"] = utils.run_meanshift(
                    img1_work, quantile=cl_quantile, width=cl_width
                )

        elif operation in FACE_OPS:
            # Viola-Jones face detection (notebook code in face_detection.py). The cascades work on gray,
            # which is converted inside; the colour upload is what the boxes are drawn on.
            run_face = face_detection.run_face_detect if operation == "face_detect" else face_detection.run_face_crops
            result_img, context["info"] = run_face(
                img1, face_scale, face_neighbors, face_min_size, face_equalize, face_profile
            )

        elif operation in FACE_REC_OPS:
            # Eigenfaces / PCA face recognition (CV_FP.ipynb, code in face_recognition_pca.py).
            # The saved model is loaded once; the notebook converts to gray itself, so the colour upload is used.
            if operation == "face_recognize":
                result_img, context["info"] = face_recognition_pca.run_face_recognize(
                    img1, threshold=face_rec_threshold
                )
            else:
                result_img, context["info"] = face_recognition_pca.run_eigenfaces_view(img1)

        elif operation in CORNER_OPS:
            if corner_sigma <= 0:
                raise ValueError("Window sigma must be greater than 0.")
            if corner_radius < 1:
                raise ValueError("Non-max suppression radius must be at least 1.")
            if corner_max_size < 64:
                raise ValueError("Max image size: need at least 64px.")
            thresh = harris_thresh if operation == "harris" else lm_thresh
            if not 0 < thresh <= 1:
                raise ValueError("Threshold must be in (0, 1].")

            # Exactly the notebook's preprocess(): gray -> shrink only -> Gaussian blur -> float64
            gray = utils.corner_preprocess(img1, corner_max_size, 1.0)

            # Computation time = response map + threshold + non-max suppression
            # (excludes upload, grayscale/resize/blur preprocessing and drawing).
            if operation == "harris":
                color, name = (255, 0, 0), "Harris"          # RGB
                extra = f"k = {harris_k:g}, "
                t0 = time.perf_counter()
                response = utils.harris_response(gray, k=harris_k, window_sigma=corner_sigma)
                t_resp = time.perf_counter() - t0
            else:
                color, name = (0, 255, 0), "λ₋"              # RGB
                extra = ""
                t0 = time.perf_counter()
                response = utils.lambda_minus_response(gray, window_sigma=corner_sigma)
                t_resp = time.perf_counter() - t0
            t1 = time.perf_counter()
            rows, cols = utils.find_corners(response, threshold=thresh, radius=corner_radius)
            t_nms = time.perf_counter() - t1
            t_total = t_resp + t_nms
            context["time_ms"] = round(t_total * 1000, 2)

            # Draw the corners on the ORIGINAL COLOUR image (resized like the gray one).
            result_img = _color_canvas_like(img1, gray)
            color_bgr = (int(color[2]), int(color[1]), int(color[0]))
            for r, c in zip(rows, cols):
                cv2.circle(result_img, (int(c), int(r)), 4, color_bgr, 2)

            context["info"] = (
                f"{name} corners — {len(rows)} found in {t_total * 1000:.1f} ms "
                f"(response {t_resp * 1000:.1f} ms + NMS {t_nms * 1000:.1f} ms) ({extra}window σ = {corner_sigma:g}, "
                f"threshold {thresh * 100:g}% of max, NMS radius {corner_radius}px, "
                f"image {gray.shape[1]}×{gray.shape[0]}px)"
                + ("" if len(rows) else " — none found: try a lower threshold")
            )

        elif operation == "threshold":
            result_img = utils.threshold_img(img1_work, threshold=thresh_val)
            context["info"] = f"Applied Manual Global Threshold T = {thresh_val}"

        elif operation == "iter_threshold":
            opt_t = utils.iter_threshold(img1_work, diff=iter_diff)
            result_img = utils.threshold_img(img1_work, threshold=opt_t)
            context["info"] = f"Converged Iterative Threshold T = {opt_t:.2f}"

        elif operation == "local_threshold":
            result_img = utils.local_thresholding(img1_work, window_size=local_win, C=local_c)
            context["info"] = (
                f"Local Gaussian Thresholding (Window: {local_win}×{local_win}, C: {local_c})"
            )

        elif operation == "otsu_threshold":
            # Notebook Otsu: grey-scale the scan, find T, then reuse the shared binary threshold.
            gray = image_store.load_gray(img1_id, img1)
            otsu_t, otsu_var = otsu_threshold(gray)
            result_img = utils.threshold_img(gray, threshold=otsu_t)
            context["info"] = f"Otsu Threshold T = {otsu_t} (between-class variance {otsu_var:.4f})"

        elif operation in THRESH_NB_OPS:
            # Project 4(a): the notebook's spectral (multi-Otsu) and local-mean thresholding (spectral_local.py).
            # They work on one grey channel, so a colour upload is converted first (same as the toggle).
            gray = image_store.load_gray(img1_id, img1)
            if operation == "local_threshold_mean":
                result_img, context["info"] = spectral_local.run_local_mean(gray, local_win, local_c)
            else:
                result_img, context["info"] = spectral_local.run_spectral(gray, spec_classes)

        elif operation == "equalize":
            result_img, _, _ = utils.manual_equalize(img1_work)
            context["info"] = "Applied Manual Histogram Equalization (Grayscale)"

        elif operation == "normalize":
            _, result_img, mn, mx = utils.manual_normalize(img1_work)
            context["info"] = (
                f"Manual Min-Max Normalization (Original Min: {mn}, Original Max: {mx} → [0, 255])"
            )

        elif operation == "plot_histograms":
            plot_filename = f"hist_{uuid.uuid4().hex[:8]}.png"
            plot_path = fs.path(plot_filename)
            utils.plot_histograms(img1_work, plot_path)
            context["uploaded_image"] = img1_url
            context["processed_image"] = fs.url(plot_filename)
            context["info"] = "Computed Manual Histogram & CDF per Channel"
            return context

        else:
            context["error"] = f"Unknown operation: {operation}"
            return context

        out_filename = f"processed_{operation}_{uuid.uuid4().hex[:8]}.png"
        out_path = fs.path(out_filename)
        cv2.imwrite(out_path, result_img)

        context["uploaded_image"] = img1_url
        context["processed_image"] = fs.url(out_filename)

    except Exception as e:
        context["error"] = f"Error processing image: {str(e)}"

    return context