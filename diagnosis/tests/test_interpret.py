from django.test import SimpleTestCase

from diagnosis.views import _interpret


class InterpretationThresholdTests(SimpleTestCase):
    def test_tumor_high_confidence_is_danger(self):
        r = _interpret("tumor", 0.95)
        self.assertEqual(r["level"], "danger")
        self.assertIn("ОПУХОЛЬ", r["title"])

    def test_tumor_at_85_threshold_is_danger(self):
        self.assertEqual(_interpret("tumor", 0.85)["level"], "danger")

    def test_tumor_just_below_85_is_warning(self):
        self.assertEqual(_interpret("tumor", 0.8499)["level"], "warning")

    def test_tumor_at_60_threshold_is_warning(self):
        r = _interpret("tumor", 0.60)
        self.assertEqual(r["level"], "warning")
        self.assertIn("ПАТОЛОГИИ", r["title"])

    def test_tumor_just_below_60_is_uncertain_warning(self):
        r = _interpret("tumor", 0.5999)
        self.assertEqual(r["level"], "warning")
        self.assertIn("НЕОПРЕДЕЛЁННЫЙ", r["title"])

    def test_normal_any_confidence_is_success(self):
        for c in [0.51, 0.75, 0.99]:
            r = _interpret("normal", c)
            self.assertEqual(r["level"], "success")
            self.assertIn("НЕ ОБНАРУЖЕНА", r["title"])

    def test_messages_are_in_russian(self):
        for label, conf in [("tumor", 0.95), ("tumor", 0.7), ("tumor", 0.55), ("normal", 0.95)]:
            msg = _interpret(label, conf)["message"]
            self.assertTrue(any(ch in msg for ch in "АБВГДЕЖЗИКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдежзийклмнопрстуфхцчшщъыьэюя"))
