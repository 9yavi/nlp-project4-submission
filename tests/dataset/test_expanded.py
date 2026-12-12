import unittest
from importlib.util import find_spec

from src.dataset.expanded import clean_pairs, screen_embedded_sentences, split_pairs


class ExpandedDataTest(unittest.TestCase):
    def test_cleaning_preserves_alignment_and_deduplicates_either_side(self):
        first = ("Bu juda yaxshi xabar.", "Бұл өте жақсы хабар.")
        second = ("Bugun juda yaxshi kun.", "Бүгін өте жақсы күн.")
        kept, _, audit = clean_pairs([
            first,
            ("BU JUDA YAXSHI XABAR!", "Бұл өте жақсы жаңалық."),
            ("Bu boshqa yaxshi xabar.", "Бұл өте жақсы хабар!"),
            ("Ушбу жуда яхши хабар.", "Бұл толық жаңа хабар."),
            second,
        ])
        self.assertEqual(kept, {first: 1, second: 5})
        self.assertEqual(audit["either_language_duplicates"], 2)
        self.assertEqual(audit["script_rejected"], 1)
        with self.assertRaisesRegex(ValueError, "unequal line counts"):
            clean_pairs([("Bu juda yaxshi xabar.", None)])

    def test_screening_finds_embedded_exact_matches(self):
        benchmark = [("0", "Maktab bugun yangi kitoblarni tarqatdi.", "Мектеп бүгін жаңа кітаптарды таратты.")]
        unrelated = ("Bolalar hovlida o‘ynab yuribdi.", "Балалар аулада ойнап жүр.")
        rows = [
            ("Kecha bayram edi va maktab bugun yangi kitoblarni tarqatdi deb yozishdi.", unrelated[1]),
            unrelated,
        ]
        self.assertEqual(screen_embedded_sentences(rows, benchmark), [unrelated])

    @unittest.skipUnless(find_spec("rapidfuzz"), "requires the adapter dependencies")
    def test_screening_finds_embedded_near_matches(self):
        benchmark = [("0", "Maktab bugun yangi kitoblarni tarqatdi.", "Мектеп бүгін жаңа кітаптарды таратты.")]
        rows = [("Bolalar hovlida o‘ynab yuribdi.", "Олар көшеде ойнап жүр. Мектеп бүгін жаңа кітаптарды таратады.")]
        self.assertEqual(screen_embedded_sentences(rows, benchmark), [])

    @unittest.skipUnless(find_spec("rapidfuzz"), "requires the adapter dependencies")
    def test_seeded_split_keeps_near_duplicates_out_of_training(self):
        pairs = [
            ("Yangi kitob maktabda saqlanadi.", "Жаңа кітап мектепте сақталады."),
            ("Yangi kitob maktabda saqlanardi!", "Олар көшеде ойнап жүр."),
        ]
        with self.assertRaisesRegex(ValueError, "0 training and 1 validation"):
            split_pairs(pairs, 1, 1)
        pairs.append(("Bolalar hovlida o‘ynab yuribdi.", "Балалар аулада ойнап жүр."))
        self.assertEqual(split_pairs(pairs, 1, 1), split_pairs(pairs, 1, 1))
