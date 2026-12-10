import json
import tempfile
import unittest
from pathlib import Path

from scripts.verify_submission import FINAL_KEYS, FINAL_MANIFEST, ROOT, STARTER_FILES, verify


class SubmissionTest(unittest.TestCase):
    def test_checked_in_starter(self):
        verify(ROOT)

    def test_final_requires_manifest_and_checks_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in STARTER_FILES:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("test", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest.json: missing"):
                verify(root, final=True)

            path = root / FINAL_MANIFEST
            path.parent.mkdir(parents=True)
            evidence = {}
            for key in FINAL_KEYS:
                relative = f"results/{key}.txt"
                (root / relative).write_text("test evidence", encoding="utf-8")
                evidence[key] = relative
            path.write_text(json.dumps(evidence), encoding="utf-8")
            verify(root, final=True)

            evidence["report"] = "../outside.txt"
            path.write_text(json.dumps(evidence), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "path must stay inside"):
                verify(root, final=True)


if __name__ == "__main__":
    unittest.main()
