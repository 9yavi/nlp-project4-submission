import unittest

from src.reverse.adapter import disjoint_training
from src.reverse.audit import script_counts


class FinalAuditTests(unittest.TestCase):
    def test_script_audit_ignores_uzbek_apostrophes_and_keeps_other_letters(self):
        counts = script_counts(["Oʻzbek", "Қазақ", "Oʻzbek Қазақ", "Latin Ελληνικά", "123?!", " "])
        self.assertEqual(counts, {"latin_only": 1, "cyrillic_only": 1, "mixed_or_other": 2,
                                  "no_letters": 1, "empty": 1})

    def test_validation_overlap_is_excluded_on_either_side(self):
        train = [("Álpha!", "other"), ("bravo", "to discard"), ("safe", "retained")]
        validation = [("álpha", "validation"), ("some source", "near text")]
        kept, counts = disjoint_training(train, validation,
                                         lambda text, refs: text == "to discard" and "near text" in refs)
        self.assertEqual(kept, [("safe", "retained")])
        self.assertEqual(counts, {"exact": 1, "near": 1})
