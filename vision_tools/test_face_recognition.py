import os
import shutil
import tempfile

import cv2
import numpy as np
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings

from . import face_recognition_pca as frp

REC_IDS = ["face_recognize", "eigenfaces_view"]
REC_GROUP = "Face Recognition (PCA / Eigenfaces)"


def selected_photo(name="s12"):
    path = frp.find_selected_image(name)
    assert path, f"selected photo {name} is missing from {frp.SELECTED_DIR}"
    return cv2.imread(path)


def png_upload(img, name="img.png"):
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return SimpleUploadedFile(name, buf.tobytes(), content_type="image/png")


def noise_image(seed=0):
    return (np.random.default_rng(seed).random((300, 400, 3)) * 255).astype(np.uint8)


class EigenfacesAlgorithmTests(TestCase):
    def test_model_loads_with_consistent_shapes(self):
        m = frp.load_model()
        w, h = m["img_size"]
        k = m["eigenfaces"].shape[1]
        self.assertEqual(m["eigenfaces"].shape[0], w * h)
        self.assertEqual(m["mean_face"].shape, (w * h,))
        self.assertEqual(m["train_weights"].shape, (len(m["train_labels"]), k))
        self.assertEqual(len(m["person_names"]), 50)

    def test_every_selected_photo_is_recognised_as_itself(self):
        m = frp.load_model()
        for name in m["person_names"]:
            pic, info = frp.run_face_recognize(selected_photo(name))
            self.assertIn(f"MATCH: {name},", info, name)
            self.assertEqual(pic.ndim, 3)

    def test_unknown_image_is_no_match(self):
        _, info = frp.run_face_recognize(noise_image())
        self.assertIn("NO MATCH", info)

    def test_threshold_decides_the_result(self):
        img = noise_image()
        self.assertIn("NO MATCH", frp.run_face_recognize(img, threshold=10)[1])
        self.assertIn("MATCH:", frp.run_face_recognize(img, threshold=500)[1])

    def test_gray_input_and_overview(self):
        gray = cv2.cvtColor(selected_photo(), cv2.COLOR_BGR2GRAY)
        self.assertIn("MATCH: s12", frp.run_face_recognize(gray)[1])
        pic, info = frp.run_eigenfaces_view(selected_photo())
        self.assertIn("RMS error", info)
        self.assertEqual(pic.dtype, np.uint8)

    def test_validation(self):
        img = selected_photo()
        for bad in (0, -1, 5000):
            with self.assertRaises(ValueError):
                frp.run_face_recognize(img, bad)
        with self.assertRaises(ValueError):
            frp.run_face_recognize(np.zeros((10, 10), np.uint8))


class EigenfacesApiTests(TestCase):
    def setUp(self):
        self.media = tempfile.mkdtemp()
        self.override = override_settings(MEDIA_ROOT=self.media)
        self.override.enable()
        self.addCleanup(shutil.rmtree, self.media, ignore_errors=True)
        self.addCleanup(self.override.disable)

    def post(self, op, img=None, **extra):
        img = selected_photo() if img is None else img
        return self.client.post("/api/process/", {"filter_type": op, "image": png_upload(img), **extra})

    def test_section_is_in_the_operations_list(self):
        ops = self.client.get("/api/operations/").json()["operations"]
        self.assertEqual([o["id"] for o in ops if o["group"] == REC_GROUP], REC_IDS)
        self.assertEqual(len({o["id"] for o in ops}), len(ops))

    def test_recognize_known_face(self):
        res = self.post("face_recognize")
        self.assertEqual(res.status_code, 200, res.content)
        body = res.json()
        self.assertIn("processed_image", body)
        self.assertIn("MATCH: s12", body["info"])

    def test_threshold_is_used(self):
        body = self.post("face_recognize", noise_image(), face_rec_threshold="10").json()
        self.assertIn("NO MATCH", body["info"])
        body = self.post("face_recognize", noise_image(), face_rec_threshold="500").json()
        self.assertIn("MATCH:", body["info"])

    def test_eigenfaces_view(self):
        res = self.post("eigenfaces_view")
        self.assertEqual(res.status_code, 200, res.content)
        self.assertIn("eigenfaces", res.json()["info"])

    def test_bad_threshold_is_a_clean_error(self):
        res = self.post("face_recognize", face_rec_threshold="-5")
        # a negative value is not "empty", so it reaches the validation
        self.assertEqual(res.status_code, 400)
        self.assertIn("threshold", res.json()["error"].lower())
