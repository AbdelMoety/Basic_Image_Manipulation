import shutil
import tempfile

import cv2
import numpy as np
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from skimage import data

from . import face_detection

FACE_IDS = ["face_detect", "face_crops"]
FACE_GROUP = "Face Detection (Viola-Jones)"


def face_image():
    """scikit-image ships a portrait (the 'astronaut'); it contains exactly one clear frontal face."""
    return cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)


def png_upload(img, name="img.png"):
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return SimpleUploadedFile(name, buf.tobytes(), content_type="image/png")


class FaceDetectionAlgorithmTests(TestCase):
    def test_finds_the_face_in_a_portrait(self):
        _, boxes, _ = face_detection.find_faces(face_image())
        self.assertEqual(boxes.shape, (1, 4))
        x, y, w, h = boxes[0]
        self.assertTrue(150 < x + w / 2 < 300 and 40 < y + h / 2 < 180, boxes)   # face is in the upper middle

    def test_gray_input_is_accepted(self):
        gray = cv2.cvtColor(face_image(), cv2.COLOR_BGR2GRAY)
        _, boxes, _ = face_detection.find_faces(gray)
        self.assertEqual(len(boxes), 1)

    def test_featureless_image_has_no_faces(self):
        _, boxes, _ = face_detection.find_faces(np.full((200, 200, 3), 120, np.uint8))
        self.assertEqual(boxes.shape, (0, 4))

    def test_detect_draws_green_boxes_and_keeps_the_size(self):
        img = face_image()
        out, info = face_detection.run_face_detect(img)
        self.assertEqual(out.shape, img.shape)
        self.assertGreater(int((out != img).any(axis=2).sum()), 0)
        self.assertIn("1 face(s) detected", info)

    def test_crops_are_fixed_size_gray(self):
        _, boxes, _ = face_detection.find_faces(face_image())
        crops = face_detection.crop_faces(face_image(), boxes)
        self.assertEqual(len(crops), 1)
        self.assertEqual(crops[0].shape, (face_detection.CROP_SIZE, face_detection.CROP_SIZE))

    def test_crops_without_a_face_is_a_clear_error(self):
        with self.assertRaises(ValueError):
            face_detection.run_face_crops(np.full((200, 200, 3), 120, np.uint8))

    def test_parameter_validation(self):
        img = face_image()
        for kw in ({"scale_factor": 1.0}, {"scale_factor": 3}, {"min_neighbors": 0},
                   {"min_neighbors": 500}, {"min_size": 5}, {"min_size": 900}):
            with self.assertRaises(ValueError, msg=kw):
                face_detection.run_face_detect(img, **kw)
        with self.assertRaises(ValueError):
            face_detection.run_face_detect(np.zeros((10, 10, 3), np.uint8))


class FaceDetectionApiTests(TestCase):
    def setUp(self):
        self.media = tempfile.mkdtemp()
        self.override = override_settings(MEDIA_ROOT=self.media)
        self.override.enable()
        self.addCleanup(shutil.rmtree, self.media, ignore_errors=True)
        self.addCleanup(self.override.disable)

    def post(self, op, img=None, **extra):
        img = face_image() if img is None else img
        return self.client.post("/api/process/", {"filter_type": op, "image": png_upload(img), **extra})

    def test_section_is_in_the_operations_list_and_nothing_else_moved(self):
        ops = self.client.get("/api/operations/").json()["operations"]
        self.assertEqual([o["id"] for o in ops if o["group"] == FACE_GROUP], FACE_IDS)
        self.assertEqual(len({o["id"] for o in ops}), len(ops))
        self.assertEqual([o["id"] for o in ops if o["group"] == "Feature Matching (SIFT)"][:1], ["sift_scale_space"])

    def test_both_operations_run(self):
        for op in FACE_IDS:
            res = self.post(op, face_equalize="on", face_profile="on")
            self.assertEqual(res.status_code, 200, (op, res.content))
            body = res.json()
            self.assertIn("processed_image", body, op)
            self.assertTrue(body["info"], op)

    def test_detect_reports_boxes_and_settings(self):
        info = self.post("face_detect", face_neighbors="6", face_scale="1.2", face_min_size="40").json()["info"]
        self.assertIn("1 face(s) detected", info)
        self.assertIn("min neighbours 6", info)
        self.assertIn("scale 1.2", info)
        self.assertIn("frontal only", info)          # profile checkbox not sent -> off
        self.assertIn("equalisation off", info)

    def test_no_face_is_not_an_error_for_detect_but_is_for_crops(self):
        blank = np.full((200, 200, 3), 120, np.uint8)
        res = self.post("face_detect", blank)
        self.assertEqual(res.status_code, 200)
        self.assertIn("no faces detected", res.json()["info"])
        res = self.post("face_crops", blank)
        self.assertEqual(res.status_code, 400)
        self.assertIn("nothing to crop", res.json()["error"])

    def test_can_reuse_an_uploaded_id(self):
        up = self.client.post("/api/upload/", {"image": png_upload(face_image())}).json()["image_id"]
        res = self.client.post("/api/process/", {"filter_type": "face_detect", "image_id": up})
        self.assertEqual(res.status_code, 200, res.content)

    def test_parameter_validation(self):
        for extra in ({"face_scale": "1.0"}, {"face_scale": "5"}, {"face_neighbors": "0"},
                      {"face_min_size": "2"}):
            self.assertEqual(self.post("face_detect", **extra).status_code, 400, extra)

    def test_existing_operations_still_work(self):
        self.assertEqual(self.post("sobel").status_code, 200)