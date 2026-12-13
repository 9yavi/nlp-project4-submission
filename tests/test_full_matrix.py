import json
import tempfile
import unittest
from pathlib import Path

from scripts.check_full_matrix import audit, check, ROUTES


def encode(rows):
    return b"".join(json.dumps(row).encode() + b"\n" for row in rows)


class Coverage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ids = ["0", "1"]
        self.rows = [dict(id=k, source="u"+k, reference="k"+k,
                          translation="", pivot_en="en") for k in self.ids]
        self.base = encode(self.rows)
        for d in ("forward", "reverse"):
            (self.root / d).mkdir()
            for route in ROUTES:
                (self.root / d / (route+".jsonl")).write_bytes(encode(self.rows))
            self.rows = [dict(r, source=r["reference"], reference=r["source"]) for r in self.rows]
        self.path = self.root / "forward/m2m100-pivot.jsonl"

    def run_check(self):
        return audit(self.ids, self.base, "forward", self.root)

    def test_counts_and_both_orientations(self):
        report = self.run_check()
        self.assertEqual(len(report), 10)
        self.assertEqual(report["forward/m2m100-pivot"]["empty"]["translation"], 2)
        reverse = (self.root / "reverse/opus-pivot.jsonl").read_bytes()
        self.assertEqual(audit(self.ids, reverse, "reverse", self.root), report)

    def test_invalid_rows(self):
        a, b = self.rows
        for rows in ([a], [a,a], [b,a], [a,b,b], [a,dict(b, reference="x")],
                     [a,dict(b, source="x")], [a,dict(b, error="OOM")],
                     [a,dict(b, translation=None)], [a,dict(b, pivot_en=None)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.path.write_bytes(encode(rows))
                self.run_check()

    def test_missing_run(self):
        self.path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_check()

    def test_untrusted_manifest(self):
        with self.assertRaisesRegex(ValueError, "frozen"):
            check(self.path, self.path, self.root)
