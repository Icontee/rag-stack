import tempfile
import unittest
from pathlib import Path

from app.docs import Cleaner, MAX_CHARS, pack, page_url, split_sections


class DocsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "hugo.toml").write_text('version = "v1.38"\n')
        self.cleaner = Cleaner(root)

    def test_shortcodes_become_text(self):
        raw = 'A {{< glossary_tooltip text="Pod" term_id="pod" >}} in {{< param "version" >}}.'
        self.assertEqual(self.cleaner.clean(raw), "A Pod in v1.38.")

    def test_page_url(self):
        base = Path("content/en/docs/concepts/workloads")
        self.assertEqual(
            page_url(base / "_index.md"), "https://kubernetes.io/docs/concepts/workloads/"
        )
        self.assertEqual(
            page_url(base / "pods.md"), "https://kubernetes.io/docs/concepts/workloads/pods/"
        )

    def test_headings_and_anchors(self):
        body = "Intro\n\n## Pod phase {#pod-phase}\n\nText\n\n### Next step\n\nMore"
        self.assertEqual(
            split_sections(body),
            [
                ("", "", "Intro"),
                ("Pod phase", "pod-phase", "Text"),
                ("Pod phase > Next step", "next-step", "More"),
            ],
        )

    def test_comment_in_code_is_not_a_heading(self):
        body = "## Run\n\n```shell\n# a comment\nkubectl get pods\n```"
        self.assertEqual(len(split_sections(body)), 1)

    def test_chunks_stay_under_the_limit(self):
        text = "\n\n".join(["word " * 100, "x" * 5000, "line\n" * 900])
        self.assertTrue(all(len(chunk) <= MAX_CHARS for chunk in pack(text)))


if __name__ == "__main__":
    unittest.main()
