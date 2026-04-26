import re

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase

from diagnosis.models import AnalysisResult, upload_to

from .utils import make_jpeg_bytes


class UploadToTests(TestCase):
    def test_upload_to_uses_uuid_with_lowercase_extension(self):
        path = upload_to(None, "Original Name With Spaces.JPG")
        self.assertTrue(path.startswith("scans/"))
        self.assertTrue(path.endswith(".jpg"))
        self.assertRegex(path, r"^scans/[0-9a-f]{32}\.jpg$")

    def test_upload_to_preserves_png(self):
        path = upload_to(None, "image.PNG")
        self.assertTrue(path.endswith(".png"))

    def test_upload_to_falls_back_when_no_extension(self):
        path = upload_to(None, "noext")
        self.assertTrue(path.endswith(".jpg"))

    def test_upload_to_uuids_are_unique(self):
        a = upload_to(None, "a.jpg")
        b = upload_to(None, "b.jpg")
        self.assertNotEqual(a, b)

    def test_upload_to_does_not_leak_original_name(self):
        original = "PersonalScan_PatientID_42.jpg"
        path = upload_to(None, original)
        self.assertNotIn("PersonalScan", path)
        self.assertNotIn("PatientID", path)


class AnalysisResultTests(TestCase):
    def _create(self, label: str, confidence: float) -> AnalysisResult:
        return AnalysisResult.objects.create(
            image=SimpleUploadedFile("scan.jpg", make_jpeg_bytes(), "image/jpeg"),
            original_name="scan.jpg",
            file_size=1234,
            label=label,
            confidence=confidence,
            distribution={"normal": 1 - confidence, "tumor": confidence},
        )

    def test_is_tumor_property_true_for_tumor(self):
        obj = self._create(AnalysisResult.LABEL_TUMOR, 0.9)
        self.assertTrue(obj.is_tumor)

    def test_is_tumor_property_false_for_normal(self):
        obj = self._create(AnalysisResult.LABEL_NORMAL, 0.9)
        self.assertFalse(obj.is_tumor)

    def test_confidence_percent_rounds_to_two_decimals(self):
        obj = self._create(AnalysisResult.LABEL_TUMOR, 0.87654)
        self.assertEqual(obj.confidence_percent, 87.65)

    def test_confidence_percent_zero_and_one(self):
        a = self._create(AnalysisResult.LABEL_NORMAL, 0.0)
        b = self._create(AnalysisResult.LABEL_TUMOR, 1.0)
        self.assertEqual(a.confidence_percent, 0.0)
        self.assertEqual(b.confidence_percent, 100.0)

    def test_image_path_is_uuid_based(self):
        obj = self._create(AnalysisResult.LABEL_TUMOR, 0.95)
        self.assertRegex(obj.image.name, r"^scans/[0-9a-f]{32}\.jpg$")

    def test_default_ordering_is_newest_first(self):
        a = self._create(AnalysisResult.LABEL_NORMAL, 0.9)
        b = self._create(AnalysisResult.LABEL_TUMOR, 0.9)
        ordering = list(AnalysisResult.objects.values_list("pk", flat=True))
        self.assertEqual(ordering, [b.pk, a.pk])

    def test_str_contains_filename_and_percent(self):
        obj = self._create(AnalysisResult.LABEL_TUMOR, 0.9123)
        s = str(obj)
        self.assertIn("scan.jpg", s)
        self.assertTrue(re.search(r"91\.\d+%", s))
