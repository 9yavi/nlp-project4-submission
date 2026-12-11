import unittest

from src.dataset.apertium_wiki import wiki_rows


class ApertiumWikiTests(unittest.TestCase):
    def test_extracts_only_the_newly_attributed_numbered_rows(self):
        payload = "\n".join(f"{number}\ttext {number}" for number in range(1, 160)).encode()
        rows = wiki_rows(payload)
        self.assertEqual((len(rows), rows[0], rows[-1]), (112, "text 1", "text 112"))

    def test_rejects_a_changed_selection_boundary(self):
        payload = "\n".join(f"{number}\ttext {number}" for number in range(1, 160)).replace("112\t", "113\t")
        with self.assertRaisesRegex(ValueError, "row 112"):
            wiki_rows(payload.encode())
