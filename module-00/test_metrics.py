import unittest
from metrics import validate, tokens_per_second

class TestMetrics(unittest.TestCase):
    def test_prompt(self):
        self.assertEqual(validate({"prompt": " test "}), "test")
        with self.assertRaises(ValueError):
            validate({"prompt": "  "})

    def test_rate(self):
        self.assertEqual(tokens_per_second(30, 2), 15)
        with self.assertRaises(ValueError):
            tokens_per_second(1, 0)

    def test_zero_tokens(self):
        self.assertEqual(tokens_per_second(0, 2), 0)
