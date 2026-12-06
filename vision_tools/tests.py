import shutil
import tempfile

import cv2
import numpy as np
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings

import json

from . import sift
from . import unsupervised_seg

SIFT_IDS = ["sift_scale_space", "sift_keypoints", "sift_match_ssd", "sift_match_ncc"]


def textured_image(size=256, seed=3):
    """Deterministic blobby texture: SIFT finds plenty of stable keypoints in it."""
    rng = np.random.default_rng(seed)
    noise = rng.random((size, size)).astype(np.float32)
    img = cv2.GaussianBlur(noise, (0, 0), 3) + 0.5 * cv2.GaussianBlur(noise, (0, 0), 8)
    img = (img - img.min()) / (img.max() - img.min())
    return (img * 255).astype(np.uint8)


def rotated_scaled(img, angle=25, scale=0.8):
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    return cv2.warpAffine(img, M, (w, h))


def png_upload(img, name="img.png"):
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return SimpleUploadedFile(name, buf.tobytes(), content_type="image/png")


class SiftAlgorithmTests(TestCase):
    def test_pipeline_shapes(self):
        kps, desc, gauss, dog, timings = sift.sift(textured_image())
        self.assertGreater(len(kps), 20)
        self.assertEqual(desc.shape, (len(kps), 128))
        self.assertTrue(np.allclose(np.linalg.norm(desc, axis=1), 1.0, atol=1e-4))
        cfg = sift.SiftConfig()
        self.assertEqual(len(gauss[0]), cfg.S + 3)
        self.assertEqual(len(dog[0]), cfg.S + 2)

    def test_rotated_scaled_copy_matches_geometrically(self):
        img = textured_image()
        _, d1, *_ = sift.sift(img)
        _, d2, *_ = sift.sift(rotated_scaled(img))
        for method in ("ssd", "ncc"):
            matches = sift.match(d1, d2, method, ratio=0.8)
            self.assertGreater(len(matches), 15, method)

    def test_match_edge_cases(self):
        empty = np.zeros((0, 128), np.float32)
        one = np.ones((1, 128), np.float32)
        self.assertEqual(sift.match(empty, one), [])
        self.assertEqual(sift.match(one, one), [])      # needs >= 2 candidates for the ratio test

    def test_too_small_image(self):
        with self.assertRaises(ValueError):
            sift.sift(np.zeros((16, 16), np.uint8))

    def test_featureless_image_has_no_keypoints(self):
        kps, desc, *_ = sift.sift(np.full((64, 64), 120, np.uint8))
        self.assertEqual(len(kps), 0)
        self.assertEqual(desc.shape, (0, 128))


class SiftApiTests(TestCase):
    def setUp(self):
        self.media = tempfile.mkdtemp()
        self.override = override_settings(MEDIA_ROOT=self.media)
        self.override.enable()
        self.img = textured_image()
        self.addCleanup(shutil.rmtree, self.media, ignore_errors=True)
        self.addCleanup(self.override.disable)

    def post(self, op, second=None, **extra):
        data = {"filter_type": op, "image": png_upload(self.img), **extra}
        if second is not None:
            data["image_2"] = png_upload(second, "second.png")
        return self.client.post("/api/process/", data)

    def test_sift_section_is_in_the_operations_list(self):
        ops = self.client.get("/api/operations/").json()["operations"]
        sift_ops = [o for o in ops if o["group"] == "Feature Matching (SIFT)"]
        self.assertEqual([o["id"] for o in sift_ops], SIFT_IDS)
        # nothing else was disturbed
        self.assertEqual(len({o["id"] for o in ops}), len(ops))

    def test_single_image_operations(self):
        for op in ("sift_scale_space", "sift_keypoints"):
            res = self.post(op)
            self.assertEqual(res.status_code, 200, res.content)
            body = res.json()
            self.assertIn("processed_image", body, op)
            self.assertTrue(body["info"])

    def test_matching_with_second_image(self):
        for op in ("sift_match_ssd", "sift_match_ncc"):
            res = self.post(op, second=rotated_scaled(self.img))
            self.assertEqual(res.status_code, 200, res.content)
            body = res.json()
            self.assertIn("processed_image", body)
            self.assertIn("uploaded_image_2", body)
            self.assertIn("RANSAC inliers", body["info"])
            for piece in ("image 1: pyramid", "image 2: pyramid", "keypoints", "descriptors",
                          f"{op[-3:].upper()} matching", "total"):
                self.assertIn(piece, body["info"], (op, piece))

    def test_matching_needs_second_image(self):
        res = self.post("sift_match_ssd")
        self.assertEqual(res.status_code, 400)
        self.assertIn("second image", res.json()["error"])

    def test_matching_can_reuse_uploaded_ids(self):
        up1 = self.client.post("/api/upload/", {"image": png_upload(self.img)}).json()["image_id"]
        up2 = self.client.post(
            "/api/upload/", {"image": png_upload(rotated_scaled(self.img), "b.png")}
        ).json()["image_id"]
        res = self.client.post(
            "/api/process/", {"filter_type": "sift_match_ncc", "image_id": up1, "image_2_id": up2}
        )
        self.assertEqual(res.status_code, 200, res.content)

    def test_parameter_validation(self):
        for extra in ({"sift_ratio": "1.5"}, {"sift_contrast": "-1"}, {"sift_edge_ratio": "0.5"},
                      {"sift_max_size": "5000"}, {"sift_max_size": "10"}):
            res = self.post("sift_keypoints", **extra)
            self.assertEqual(res.status_code, 400, extra)

    def test_tiny_image_gives_clean_error(self):
        res = self.client.post(
            "/api/process/",
            {"filter_type": "sift_keypoints", "image": png_upload(np.zeros((20, 20), np.uint8))},
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("too small", res.json()["error"])

    def test_existing_operations_still_work(self):
        res = self.post("sobel")
        self.assertEqual(res.status_code, 200, res.content)
        self.assertIn("processed_image", res.json())


SEG_IDS = ["kmeans_seg", "region_grow_seeded", "region_grow_auto"]
SEG_GROUP = "Unsupervised Segmentation (K-means & Region Growing)"


def blocks_image(color=False, size=(160, 200), seed=1):
    """Three flat, slightly noisy regions: easy for both k-means and region growing."""
    rng = np.random.default_rng(seed)
    h, w = size
    if color:
        img = np.zeros((h, w, 3), np.uint8)
        img[:] = (200, 120, 40)
        img[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = (30, 40, 200)
        img[2 * h // 5: 3 * h // 5, 2 * w // 5: 3 * w // 5] = (40, 200, 220)
    else:
        img = np.zeros((h, w), np.uint8)
        img[:, w // 3: 2 * w // 3] = 110
        img[h // 3: 2 * h // 3, 2 * w // 5: 3 * w // 5] = 220
    return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)


class SegmentationAlgorithmTests(TestCase):
    def test_gray_picture_stored_as_rgb_is_detected_as_gray(self):
        g = blocks_image()
        img, kind = unsupervised_seg.prepare_image(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
        self.assertEqual(kind, "gray")
        self.assertEqual(img.shape, g.shape)
        self.assertEqual(unsupervised_seg.prepare_image(blocks_image(color=True))[1], "color")

    def test_gray_with_jpeg_style_chroma_noise_is_still_gray(self):
        rng = np.random.default_rng(5)
        bgr = cv2.cvtColor(blocks_image(), cv2.COLOR_GRAY2BGR).astype(int)
        bgr[..., 0] += rng.integers(0, 3, bgr.shape[:2])                 # tiny per-channel differences ...
        bgr[10:14, 10:14] = (250, 20, 20)                                # ... and a few coloured pixels (a stamp)
        img, kind = unsupervised_seg.prepare_image(np.clip(bgr, 0, 255).astype(np.uint8))
        self.assertEqual((kind, img.ndim), ("gray", 2))

    def test_big_images_are_scaled_to_max_side(self):
        img, _ = unsupervised_seg.prepare_image(np.zeros((600, 1000), np.uint8), max_side=400)
        self.assertEqual(max(img.shape), 400)

    def test_kmeans_recovers_three_gray_levels(self):
        img, _ = unsupervised_seg.prepare_image(blocks_image())
        s = unsupervised_seg.kmeans_segment(img, 3)
        self.assertEqual(len(np.unique(s.labels)), 3)
        self.assertGreater(s.psnr, 30)

    def test_seeded_growing_fills_the_seeded_block(self):
        img, _ = unsupervised_seg.prepare_image(blocks_image())
        lab = unsupervised_seg.region_grow(unsupervised_seg.rg_features(img),
                                           unsupervised_seg.to_px([(0.5, 0.5)], img.shape), 15)
        self.assertGreater((lab > 0).mean(), 0.02)          # the bright block ...
        self.assertLess((lab > 0).mean(), 0.5)              # ... and not the whole image

    def test_auto_growing_finds_the_real_regions_without_noise_speckle(self):
        # blocks_image has 4 true regions (left / middle / right stripe + the bright block); a few
        # tiny noise regions may survive the merge step, but never the hundreds a raw pass leaves.
        img, _ = unsupervised_seg.prepare_image(blocks_image())
        lab = unsupervised_seg.region_grow_auto(unsupervised_seg.rg_features(img), 12, min_size=50)
        self.assertGreaterEqual(lab.max(), 4)
        self.assertLessEqual(lab.max(), 15)


class SegmentationApiTests(TestCase):
    def setUp(self):
        self.media = tempfile.mkdtemp()
        self.override = override_settings(MEDIA_ROOT=self.media)
        self.override.enable()
        self.addCleanup(shutil.rmtree, self.media, ignore_errors=True)
        self.addCleanup(self.override.disable)

    def post(self, op, color=False, **extra):
        return self.client.post("/api/process/", {"filter_type": op, "image": png_upload(blocks_image(color)), **extra})

    def test_section_is_in_the_operations_list_and_nothing_else_moved(self):
        ops = self.client.get("/api/operations/").json()["operations"]
        self.assertEqual([o["id"] for o in ops if o["group"] == SEG_GROUP], SEG_IDS)
        self.assertEqual(len({o["id"] for o in ops}), len(ops))
        self.assertEqual([o["id"] for o in ops if o["group"] == "Feature Matching (SIFT)"], SIFT_IDS)

    def test_every_operation_runs_on_gray_and_colour(self):
        extra = {"region_grow_seeded": {"rg_seeds": json.dumps([[0.5, 0.5]])}}
        for color in (False, True):
            for op in SEG_IDS:
                res = self.post(op, color, **extra.get(op, {}))
                self.assertEqual(res.status_code, 200, (op, color, res.content))
                body = res.json()
                self.assertIn("processed_image", body, op)
                self.assertTrue(body["info"], op)

    def test_kmeans_options(self):
        res = self.post("kmeans_seg", True, seg_k="5", seg_space="rgb", seg_spatial="0.4")
        self.assertEqual(res.status_code, 200, res.content)
        self.assertIn("RGB + position", res.json()["info"])

    def test_gray_toggle_forces_gray_on_a_colour_image(self):
        res = self.post("kmeans_seg", True, convert_gray="on")
        self.assertIn("gray image", res.json()["info"])

    def test_seeded_needs_seeds(self):
        res = self.post("region_grow_seeded")
        self.assertEqual(res.status_code, 400)
        self.assertIn("seed", res.json()["error"])

    def test_parameter_validation(self):
        seeds = {"rg_seeds": json.dumps([[0.5, 0.5]])}
        bad = [
            ("kmeans_seg", {"seg_k": "1"}), ("kmeans_seg", {"seg_k": "50"}),
            ("kmeans_seg", {"seg_space": "hsv"}), ("kmeans_seg", {"seg_spatial": "5"}),
            ("kmeans_seg", {"seg_max_size": "10"}), ("kmeans_seg", {"seg_max_size": "5000"}),
            ("region_grow_seeded", {**seeds, "rg_thresh": "-3"}),
            ("region_grow_seeded", {**seeds, "rg_criterion": "x"}),
            ("region_grow_seeded", {**seeds, "rg_connectivity": "6"}),
            ("region_grow_seeded", {"rg_seeds": json.dumps([[1.5, 0.5]])}),
            ("region_grow_seeded", {"rg_seeds": "not json"}),
            ("region_grow_auto", {"rg_min_pct": "80"}),
        ]
        for op, extra in bad:
            self.assertEqual(self.post(op, **extra).status_code, 400, (op, extra))

    def test_tiny_image_gives_clean_error(self):
        res = self.client.post("/api/process/", {"filter_type": "kmeans_seg", "image": png_upload(np.zeros((20, 20), np.uint8))})
        self.assertEqual(res.status_code, 400)
        self.assertIn("too small", res.json()["error"])

# ------------------------------------------------------------------ Project 4(a): spectral + local mean thresholding
from . import spectral_local

THRESH_NB_IDS = ["otsu_threshold", "spectral_threshold", "local_threshold_mean"]


def three_mode_image(size=60, seed=11):
    """Three well separated grey populations (dark / mid / bright), shuffled."""
    rng = np.random.default_rng(seed)
    px = np.concatenate([rng.normal(40, 12, size * size // 3), rng.normal(120, 15, size * size // 3),
                         rng.normal(210, 10, size * size - 2 * (size * size // 3))])
    rng.shuffle(px)
    return np.clip(px, 0, 255).astype(np.uint8).reshape(size, size)


class SpectralLocalPortTests(TestCase):
    """The fast NumPy versions must give exactly what the notebook's loop code gives."""

    def test_histogram(self):
        img = three_mode_image()
        self.assertTrue((spectral_local.fast_histogram(img) == spectral_local.calculate_histogram(img)).all())

    def test_multi_otsu_matches_notebook(self):
        img = three_mode_image(40)
        for k in (2, 3):
            self.assertEqual(spectral_local.fast_multi_otsu(img, k), spectral_local.multi_otsu_threshold(img, k))

    def test_three_classes_find_the_three_modes(self):
        t = spectral_local.fast_multi_otsu(three_mode_image(), 3)
        self.assertTrue(40 < t[0] < 120 < t[1] < 210, t)

    def test_apply_matches_notebook(self):
        img = three_mode_image(40)
        for t in ([100], [79, 158], [30, 90, 150]):
            self.assertTrue((spectral_local.fast_apply_multi_threshold(img, t)
                             == spectral_local.apply_multi_threshold(img, t)).all())

    def test_local_mean_matches_notebook(self):
        img = textured_image(48)
        for win, c in ((3, 0), (15, 5), (31, -5)):
            self.assertTrue((spectral_local.fast_local_thresholding(img, win, c)
                             == spectral_local.local_thresholding(img, win, c)).all(), (win, c))

    def test_too_few_grey_levels(self):
        self.assertIsNone(spectral_local.fast_multi_otsu(np.zeros((20, 20), np.uint8), 3))


class ThresholdingNotebookApiTests(TestCase):
    def setUp(self):
        self.media = tempfile.mkdtemp()
        self.override = override_settings(MEDIA_ROOT=self.media)
        self.override.enable()
        self.addCleanup(shutil.rmtree, self.media, ignore_errors=True)
        self.addCleanup(self.override.disable)

    def post(self, op, color=False, **extra):
        img = three_mode_image()
        if color:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return self.client.post("/api/process/", {"filter_type": op, "image": png_upload(img), **extra})

    def test_operations_are_listed_in_the_thresholding_group(self):
        ops = self.client.get("/api/operations/").json()["operations"]
        group = [o["id"] for o in ops if o["group"] == "Thresholding"]
        self.assertEqual(group[-3:], THRESH_NB_IDS)
        self.assertEqual(len({o["id"] for o in ops}), len(ops))

    def test_every_operation_runs_on_gray_and_colour(self):
        for color in (False, True):
            for op in THRESH_NB_IDS:
                res = self.post(op, color)
                self.assertEqual(res.status_code, 200, (op, color, res.content))
                self.assertIn("processed_image", res.json())

    def test_spectral_reports_thresholds_for_the_chosen_classes(self):
        info = self.post("spectral_threshold", spec_classes="3").json()["info"]
        self.assertIn("3 classes", info)
        self.assertEqual(self.post("otsu_threshold").json()["info"].count("Otsu"), 1)

    def test_local_mean_uses_window_and_c(self):
        info = self.post("local_threshold_mean", local_win="21", local_c="-3").json()["info"]
        self.assertIn("21×21", info)
        self.assertIn("C = -3", info)

    def test_parameter_validation(self):
        bad = [("spectral_threshold", {"spec_classes": "1"}), ("spectral_threshold", {"spec_classes": "9"}),
               ("local_threshold_mean", {"local_win": "301"})]
        for op, extra in bad:
            self.assertEqual(self.post(op, **extra).status_code, 400, (op, extra))
