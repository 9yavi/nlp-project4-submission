import unittest

from src.forward.dash_run import affected, generate, normalize
from src.forward.number_guard import choose, digits, matches
from src.forward.number_audit import decide, diagnostic, join


class DashRunTests(unittest.TestCase):
    def test_only_en_and_em_dashes_change(self):
        text = "O'zbek — 08:15–09:45, −4, 3-uy, 20 km²."
        clean = "O'zbek - 08:15-09:45, −4, 3-uy, 20 km²."
        self.assertEqual(normalize(text), clean)
        self.assertEqual(normalize(clean), clean)

    def test_matched_controls_use_same_direction_and_keep_last_batch(self):
        calls = []

        def translate(texts, source, target):
            calls.append((source, target, len(texts)))
            return texts

        rows = [{"id": str(i), "source": f"{i}–21"} for i in range(9)]
        rows.append({"id": "a", "source": "24 ta"})
        results = list(generate(affected(rows), translate))
        self.assertEqual(calls, [("uzn_Latn", "kaz_Cyrl", n) for n in [8, 8, 1, 1]])
        self.assertEqual(results[-1], {"id": "8", "raw": "8–21", "normalized": "8-21"})
        combined = join(rows, results)
        self.assertNotIn("normalized", rows[0])
        self.assertNotIn("normalized", combined[-1])
        for broken in (results[:-1], results[::-1], results + results[:1]):
            with self.assertRaises(ValueError):
                join(rows, broken)


class GuardTests(unittest.TestCase):
    def test_range_repair_selects_complete_output(self):
        self.assertEqual(choose("10–15 daqiqa", "1015 минут", "10-15 минут", "10-15 min", "10-15 мин"),
                         ("10-15 минут", "normalized"))

    def test_exponents_do_not_trigger_replacement(self):
        self.assertTrue(matches("20 km²", "20 км2"))
        self.assertTrue(matches("6 m³", "6 м3"))
        self.assertEqual(choose("20 km²", "20 км2", "", "20", "20"), ("20 км2", "direct"))
        self.assertFalse(matches("20 km²", "20 км"))

    def test_keep_order_duplicates_and_visible_markers(self):
        self.assertEqual(digits("7–7")["7"], 2)
        for src, wrong in [("7–7", "7"), ("3 → 5", "5 → 3"), ("40%", "40"), ("€42", "42"),
                           ("−5°", "5°"), ("No digits", ""), ("08:30", "08 30")]:
            self.assertFalse(matches(src, wrong))
        self.assertTrue(matches("08:30", "08.30"))

    def test_both_pivot_legs_must_pass(self):
        self.assertEqual(choose("№ 23", "№ 2", "№ 2", "No. 23", "№ 23"), ("№ 23", "pivot"))
        for english, target in (("", "23"), ("2", "23"), ("23", "2"), ("23", "")):
            self.assertEqual(choose("23", "2", "2", english, target), ("2", "review"))

    def test_no_source_digits_are_counted_separately(self):
        rows = [{"source": "besh", "direct": "5"}, {"source": "8", "direct": ""}]
        self.assertEqual(choose("besh", "5", "бес", "five", "бес"), ("5", "review"))
        stats = diagnostic(rows, ["direct"])
        self.assertEqual(stats["numbered"], 1)
        self.assertEqual(stats["by_output"]["direct"]["digit_mismatches"], 1)
        self.assertEqual(stats["by_output"]["direct"]["digits_added_to_unmarked_sources"], 1)

    def test_reference_cannot_change_the_choice(self):
        row = {"source": "8", "direct": "A", "pivot_en": "8", "pivot": "B8"}
        for reference in ("A", "B8", "neither"):
            picked = decide(dict(row, reference=reference))
            self.assertEqual((picked["guarded"], picked["action"]), ("B8", "pivot"))


class PublishedNumberEvidenceTests(unittest.TestCase):
    def test_published_totals_and_baseline_are_consistent(self):
        import json
        from src.forward.dash_run import EVIDENCE

        original = json.loads(EVIDENCE.read_bytes())["held_out_full"]["nllb"]
        evidence = json.loads(EVIDENCE.with_name("number-preservation.json").read_bytes())
        self.assertEqual(evidence["execution"]["baseline_sha256"], original["input_sha256"])
        self.assertEqual(evidence["execution"]["manifest_sha256"], original["frozen_manifest_sha256"])
        full = evidence["devtest_full"]
        stats = full["diagnostic"]
        self.assertEqual(stats["rows"], original["sentence_pairs"])
        self.assertEqual(sum(full["actions"].values()), stats["rows"])
        self.assertEqual(full["control_differences"], 0)
        for route in ("direct", "pivot"):
            for key, value in full["routes"][route].items():
                self.assertEqual(value, original["routes"][route][key])
        for key, transitions in full["mismatch_transitions"].items():
            self.assertEqual(sum(transitions.values()), stats["numbered"])
            mismatch = sum(n for k, n in transitions.items() if k.endswith("_to_mismatch"))
            self.assertEqual(mismatch, stats["by_output"][key]["digit_mismatches"])
