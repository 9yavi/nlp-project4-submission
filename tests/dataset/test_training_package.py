"""Verify the distributable data against the recorded training experiment."""
import hashlib
import json
import unittest
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]


class TrainingPackage(unittest.TestCase):
    def test_files_and_alignment(self):
        evidence = json.loads((ROOT / "results/02-reverse/adaptation-comparison.json")
                              .read_text(encoding="utf8"))["preparation"]
        archive = ROOT / "data/raw/wikimedia.zip"
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(),
                         evidence["training_source"]["sha256"])
        with ZipFile(archive) as z:
            raw = {lang: z.read("wikimedia.kk-uz." + lang).decode().split("\n")
                   for lang in ("uz", "kk")}
        clean = ROOT / "data/clean"
        for name, sha in evidence["split_sha256"].items():
            self.assertEqual(hashlib.sha256((clean / name).read_bytes()).hexdigest(), sha)
        used = set()
        for split, count in (("train", 13485), ("validation", 250)):
            ids = [int(n) for n in (clean / f"{split}.opus-lines.txt").read_text().splitlines()]
            self.assertEqual(len(set(ids)), count)
            self.assertEqual(len(ids), count)
            self.assertTrue(used.isdisjoint(ids))
            self.assertTrue(all(1 <= i <= 18537 for i in ids))
            used.update(ids)
            for lang in raw:
                actual = (clean / f"{split}.{lang}.txt").read_text(encoding="utf8")
                self.assertEqual(actual, "".join(raw[lang][i-1].strip()+"\n" for i in ids))
