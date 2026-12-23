import unittest

from app.rag import Source, build_prompt, check_citations


class RagTest(unittest.TestCase):
    def test_valid_citations_are_kept(self):
        self.assertEqual(
            check_citations("Pods restart [1]. Jobs end [2, 3].", 4),
            ("Pods restart [1]. Jobs end [2][3].", {1, 2, 3}),
        )

    def test_made_up_citations_are_removed(self):
        answer, cited = check_citations("Pods restart [1][9].", 4)
        self.assertEqual((answer, cited), ("Pods restart [1].", {1}))

    def test_prompt_numbers_the_sources(self):
        prompt = build_prompt("What is a Pod?", [Source(1, "Pods", "u", 0.9, "Smallest unit.")])
        self.assertIn("[1] Pods\nSmallest unit.", prompt)
        self.assertTrue(prompt.endswith("Question: What is a Pod?"))


if __name__ == "__main__":
    unittest.main()
