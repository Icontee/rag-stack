import unittest

from app.evaluate import BASE_URL, first_match, summarize


class EvaluateTest(unittest.TestCase):
    def test_section_must_match_exactly(self):
        urls = [f"{BASE_URL}a/#x-long", f"{BASE_URL}a/#x"]
        self.assertEqual(first_match(urls, ["a/#x"]), 2)

    def test_page_accepts_any_section(self):
        self.assertEqual(first_match([f"{BASE_URL}a/#x"], ["a/"]), 1)

    def test_summary(self):
        scores = summarize([1, 10, None, 2])
        self.assertEqual(scores["hit_top_k"], 0.5)
        self.assertEqual(scores["hit_depth"], 0.75)
        self.assertAlmostEqual(scores["mrr"], 0.4)


if __name__ == "__main__":
    unittest.main()
