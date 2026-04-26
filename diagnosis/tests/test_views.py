import shutil
import tempfile
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse

from diagnosis.models import AnalysisResult

from .utils import make_jpeg_bytes


TMP_MEDIA = tempfile.mkdtemp()


@override_settings(MEDIA_ROOT=TMP_MEDIA)
class IndexViewTests(TestCase):
    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        shutil.rmtree(TMP_MEDIA, ignore_errors=True)

    def test_get_renders_form_and_history(self):
        resp = self.client.get(reverse("index"))
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "form")
        self.assertContains(resp, "Загрузите")

    def _post(self, name: str = "scan.jpg", content: bytes = None, ct: str = "image/jpeg"):
        upload = SimpleUploadedFile(name, content or make_jpeg_bytes(), content_type=ct)
        return self.client.post(reverse("index"), data={"image": upload})

    def test_invalid_file_does_not_create_result(self):
        resp = self.client.post(
            reverse("index"),
            data={"image": SimpleUploadedFile("scan.txt", b"not an image", content_type="text/plain")},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(AnalysisResult.objects.count(), 0)

    @patch("diagnosis.views.predict", return_value=("tumor", 0.92, {"normal": 0.08, "tumor": 0.92}))
    def test_valid_upload_creates_result_and_redirects(self, _mock):
        resp = self._post()
        self.assertEqual(resp.status_code, 302)
        self.assertEqual(AnalysisResult.objects.count(), 1)
        obj = AnalysisResult.objects.first()
        self.assertEqual(obj.label, "tumor")
        self.assertAlmostEqual(obj.confidence, 0.92, places=4)
        self.assertEqual(obj.distribution, {"normal": 0.08, "tumor": 0.92})
        self.assertEqual(resp["Location"], reverse("result", kwargs={"pk": obj.pk}))

    @patch("diagnosis.views.predict", side_effect=FileNotFoundError("Model file not found: ..."))
    def test_missing_model_deletes_result_and_shows_error(self, _mock):
        resp = self._post()
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(AnalysisResult.objects.count(), 0)
        self.assertContains(resp, "Model file not found")

    @patch("diagnosis.views.predict", return_value=("normal", 0.99, {"normal": 0.99, "tumor": 0.01}))
    def test_history_shows_recent_uploads(self, _mock):
        for _ in range(3):
            self._post()
        resp = self.client.get(reverse("index"))
        self.assertEqual(AnalysisResult.objects.count(), 3)
        self.assertContains(resp, "scan.jpg", count=3)


@override_settings(MEDIA_ROOT=TMP_MEDIA)
class ResultViewTests(TestCase):
    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        shutil.rmtree(TMP_MEDIA, ignore_errors=True)

    def _make(self, label: str, conf: float) -> AnalysisResult:
        return AnalysisResult.objects.create(
            image=SimpleUploadedFile("scan.jpg", make_jpeg_bytes(), "image/jpeg"),
            original_name="scan.jpg",
            file_size=1234,
            label=label,
            confidence=conf,
            distribution={"normal": 1 - conf, "tumor": conf},
        )

    def test_404_for_unknown_result(self):
        resp = self.client.get(reverse("result", kwargs={"pk": 9999}))
        self.assertEqual(resp.status_code, 404)

    def test_high_confidence_tumor_shows_danger(self):
        obj = self._make("tumor", 0.95)
        resp = self.client.get(reverse("result", kwargs={"pk": obj.pk}))
        self.assertContains(resp, "alert-danger")
        self.assertContains(resp, "ОПУХОЛЬ ОБНАРУЖЕНА")

    def test_medium_confidence_tumor_shows_warning(self):
        obj = self._make("tumor", 0.70)
        resp = self.client.get(reverse("result", kwargs={"pk": obj.pk}))
        self.assertContains(resp, "alert-warning")
        self.assertContains(resp, "ВОЗМОЖНЫ ПРИЗНАКИ")

    def test_low_confidence_tumor_shows_uncertain_warning(self):
        obj = self._make("tumor", 0.55)
        resp = self.client.get(reverse("result", kwargs={"pk": obj.pk}))
        self.assertContains(resp, "alert-warning")
        self.assertContains(resp, "НЕОПРЕДЕЛЁННЫЙ")

    def test_normal_shows_success(self):
        obj = self._make("normal", 0.97)
        resp = self.client.get(reverse("result", kwargs={"pk": obj.pk}))
        self.assertContains(resp, "alert-success")
        self.assertContains(resp, "ОПУХОЛЬ НЕ ОБНАРУЖЕНА")

    def test_disclaimer_present_on_result_page(self):
        obj = self._make("tumor", 0.95)
        resp = self.client.get(reverse("result", kwargs={"pk": obj.pk}))
        self.assertContains(resp, "не заменяет")

    def test_progress_bar_uses_unlocalized_width(self):
        obj = self._make("tumor", 0.9999)
        resp = self.client.get(reverse("result", kwargs={"pk": obj.pk}))
        body = resp.content.decode()
        self.assertIn("width: 99.99%", body)
