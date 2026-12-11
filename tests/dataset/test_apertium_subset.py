import unittest

from src.dataset.apertium_subset import matching_story_pairs


class ApertiumSubsetTests(unittest.TestCase):
    def test_matches_both_languages_of_the_same_row_in_upstream_order(self):
        uz = [f"{i}\tUzbek {i}" for i in range(1, 251)]
        kk = [f"{i}\tKazakh {i}" for i in range(1, 251)]
        candidate = [("UZBEK 249!", "Kazakh 249"), ("Uzbek 204", "Kazakh 204."),
                     ("Uzbek 205", "Kazakh 206"), ("Uzbek 206", "Kazakh 205"),
                     ("Uzbek 203", "Kazakh 203")]
        selected = matching_story_pairs(candidate, uz, kk)
        self.assertEqual(selected, [(204, "Uzbek 204", "Kazakh 204"), (249, "Uzbek 249", "Kazakh 249")])

    def test_rejects_a_mismatched_row_marker(self):
        uz = [f"{i}\tUzbek {i}" for i in range(1, 251)]
        kk = [f"{i}\tKazakh {i}" for i in range(1, 251)]
        kk[203] = "205\tKazakh 204"
        with self.assertRaisesRegex(ValueError, "invalid at 204"):
            matching_story_pairs([], uz, kk)
