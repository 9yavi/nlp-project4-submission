import unittest
from unittest.mock import patch

from src.reverse import adaptation
from src.reverse.run import verify_adaptation_direction


class TaggedTokenizer:
    unk_token_id = 0

    def __init__(self, source, target):
        self.source, self.target = source, target

    def convert_tokens_to_ids(self, language):
        return {"uzn_Latn": 11, "kaz_Cyrl": 12}[language]

    def __call__(self, sources, *, text_target, max_length, truncation):
        self.last_pairs = list(zip(sources, text_target, strict=True))
        return {"input_ids": [[self.convert_tokens_to_ids(self.source)]] * len(sources),
                "attention_mask": [[1]] * len(sources),
                "labels": [[self.convert_tokens_to_ids(self.target)]] * len(sources)}


class BidirectionalTests(unittest.TestCase):
    def test_text_and_tags_swap_together(self):
        pairs = [("Uzbek", "Kazakh")]
        for direction, (source, target) in adaptation.DIRECTION_TAGS.items():
            tokenizer = TaggedTokenizer(source, target)
            rows = adaptation.encode_pairs(tokenizer, adaptation.tagged_pairs(pairs, direction), source, target)
            expected_pairs = pairs if direction == "forward" else [("Kazakh", "Uzbek")]
            self.assertEqual(tokenizer.last_pairs, expected_pairs)
            self.assertEqual(rows[0]["input_ids"], [tokenizer.convert_tokens_to_ids(source)])
            self.assertEqual(rows[0]["labels"], [tokenizer.convert_tokens_to_ids(target)])
            with self.assertRaisesRegex(ValueError, "lost a source or target language tag"):
                adaptation.encode_pairs(tokenizer, expected_pairs, target, source)

    def test_interleaving_covers_every_id_per_direction_and_keeps_the_tail(self):
        ids = list(range(13_485))
        shared = adaptation.merge_directed_examples(ids, {"forward": ids, "reverse": ids})
        order = [identity for identity, _ in shared]
        self.assertEqual(order, [(item, d) for item in ids for d in ("forward", "reverse")])
        sizes = [len(group) for group in adaptation.chunks(shared, 20)]
        self.assertEqual(sizes, [20] * 1348 + [10])
        with self.assertRaises(ValueError):
            adaptation.merge_directed_examples(ids, {"forward": ids, "reverse": ids[:-1]})

    def test_shared_validation_has_equal_weight(self):
        with patch.object(adaptation, "validation_loss", side_effect=[1.25, 2.75]):
            mean, scores = adaptation.validation_by_direction(None, None, {"forward": [1], "reverse": [2, 3]}, 4)
        self.assertEqual((mean, scores), (2.0, {"forward": 1.25, "reverse": 2.75}))

    def test_direction_check_blocks_unsupported_checkpoint_tags(self):
        coverage = {"direction_coverage": {"reverse": {"source_lang": "kaz_Cyrl", "target_lang": "uzn_Latn"}}}
        verify_adaptation_direction(coverage, "reverse", "kaz_Cyrl", "uzn_Latn")
        with self.assertRaisesRegex(ValueError, "was not trained"):
            verify_adaptation_direction(coverage, "forward", "uzn_Latn", "kaz_Cyrl")
        verify_adaptation_direction({}, "forward", "uzn_Latn", "kaz_Cyrl")
