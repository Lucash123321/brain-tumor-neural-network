from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase

from diagnosis.forms import MAX_FILE_SIZE, ScanUploadForm

from .utils import make_jpeg_bytes, make_oversized_jpeg_bytes, make_png_bytes


class ScanUploadFormTests(TestCase):
    def _form(self, name: str, content: bytes, content_type: str) -> ScanUploadForm:
        upload = SimpleUploadedFile(name, content, content_type=content_type)
        return ScanUploadForm(data={}, files={"image": upload})

    def test_valid_jpeg_passes(self):
        form = self._form("scan.jpg", make_jpeg_bytes(), "image/jpeg")
        self.assertTrue(form.is_valid(), form.errors)

    def test_valid_jpeg_with_jpeg_extension_passes(self):
        form = self._form("scan.jpeg", make_jpeg_bytes(), "image/jpeg")
        self.assertTrue(form.is_valid(), form.errors)

    def test_valid_png_passes(self):
        form = self._form("scan.png", make_png_bytes(), "image/png")
        self.assertTrue(form.is_valid(), form.errors)

    def test_uppercase_extension_passes(self):
        form = self._form("SCAN.JPG", make_jpeg_bytes(), "image/jpeg")
        self.assertTrue(form.is_valid(), form.errors)

    def test_rejects_oversized_file(self):
        form = self._form(
            "huge.jpg", make_oversized_jpeg_bytes(MAX_FILE_SIZE + 1), "image/jpeg"
        )
        self.assertFalse(form.is_valid())
        self.assertIn("слишком большой", str(form.errors))

    def test_rejects_disallowed_extension(self):
        form = self._form("scan.bmp", make_jpeg_bytes(), "image/bmp")
        self.assertFalse(form.is_valid())
        self.assertIn("Допустимые форматы", str(form.errors))

    def test_rejects_no_extension(self):
        form = self._form("scan", make_jpeg_bytes(), "image/jpeg")
        self.assertFalse(form.is_valid())

    def test_rejects_disallowed_mime_type(self):
        form = self._form("scan.jpg", make_jpeg_bytes(), "image/gif")
        self.assertFalse(form.is_valid())
        self.assertIn("MIME", str(form.errors))

    def test_rejects_fake_jpeg_with_wrong_magic_bytes(self):
        fake = b"NOTAJPEG" + b"\x00" * 1024
        form = self._form("scan.jpg", fake, "image/jpeg")
        self.assertFalse(form.is_valid())
        self.assertIn("корректным JPEG/PNG", str(form.errors))

    def test_rejects_empty_file(self):
        form = self._form("scan.jpg", b"", "image/jpeg")
        self.assertFalse(form.is_valid())

    def test_form_requires_image_field(self):
        form = ScanUploadForm(data={}, files={})
        self.assertFalse(form.is_valid())
        self.assertIn("image", form.errors)
