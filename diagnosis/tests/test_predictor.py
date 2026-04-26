import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
from django.test import SimpleTestCase

from .utils import make_jpeg_bytes


class PredictorPreprocessTests(SimpleTestCase):
    def test_preprocess_image_returns_correct_shape_and_range(self):
        from ml.predictor import IMG_SIZE, preprocess_image
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            f.write(make_jpeg_bytes((400, 300)))
            path = Path(f.name)
        try:
            arr = preprocess_image(path)
        finally:
            path.unlink(missing_ok=True)
        self.assertEqual(arr.shape, (1, IMG_SIZE[0], IMG_SIZE[1], 3))
        self.assertEqual(arr.dtype, np.float32)
        self.assertTrue(np.isfinite(arr).all())


class PredictorClassesTests(SimpleTestCase):
    def test_load_classes_reads_index_file(self):
        from ml.predictor import _load_classes
        with tempfile.TemporaryDirectory() as d:
            model_path = Path(d) / "model.h5"
            (Path(d) / "model.classes.txt").write_text("0\tnormal\n1\ttumor\n", encoding="utf-8")
            self.assertEqual(_load_classes(model_path), ("normal", "tumor"))

    def test_load_classes_falls_back_when_missing(self):
        from ml.predictor import DEFAULT_CLASSES, _load_classes
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(_load_classes(Path(d) / "missing.h5"), DEFAULT_CLASSES)

    def test_load_classes_respects_order(self):
        from ml.predictor import _load_classes
        with tempfile.TemporaryDirectory() as d:
            model_path = Path(d) / "model.h5"
            (Path(d) / "model.classes.txt").write_text("1\ttumor\n0\tnormal\n", encoding="utf-8")
            self.assertEqual(_load_classes(model_path), ("normal", "tumor"))


class PredictorPredictTests(SimpleTestCase):
    def setUp(self):
        import ml.predictor as predictor
        predictor._model = None
        predictor._classes = predictor.DEFAULT_CLASSES

    def test_predict_returns_label_confidence_distribution(self):
        import ml.predictor as predictor

        fake_model = MagicMock()
        fake_model.predict.return_value = np.array([[0.1, 0.9]], dtype=np.float32)

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            f.write(make_jpeg_bytes())
            img_path = Path(f.name)

        with patch("ml.predictor.get_model", return_value=fake_model):
            try:
                label, conf, dist = predictor.predict(img_path, Path("/fake/model.h5"))
            finally:
                img_path.unlink(missing_ok=True)

        self.assertEqual(label, "tumor")
        self.assertAlmostEqual(conf, 0.9, places=5)
        self.assertEqual(set(dist.keys()), {"normal", "tumor"})
        self.assertAlmostEqual(sum(dist.values()), 1.0, places=5)

    def test_predict_returns_normal_label_for_normal_class(self):
        import ml.predictor as predictor

        fake_model = MagicMock()
        fake_model.predict.return_value = np.array([[0.95, 0.05]], dtype=np.float32)

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            f.write(make_jpeg_bytes())
            img_path = Path(f.name)

        with patch("ml.predictor.get_model", return_value=fake_model):
            try:
                label, conf, _ = predictor.predict(img_path, Path("/fake/model.h5"))
            finally:
                img_path.unlink(missing_ok=True)

        self.assertEqual(label, "normal")
        self.assertAlmostEqual(conf, 0.95, places=5)

    def test_get_model_raises_when_path_missing(self):
        import ml.predictor as predictor
        with self.assertRaises(FileNotFoundError):
            predictor.get_model(Path("/nonexistent/model.h5"))
