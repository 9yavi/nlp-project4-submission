import hashlib
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from src.reverse import adaptation
from src.reverse.partial import (WEIGHTS, freeze_except_final_decoder, load_partial_weights, parameter_digest,
                                 save_partial_weights)


class AdaptationSplitTests(unittest.TestCase):
    def test_small_split_verifies_original_prefix_validation_and_exact_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_bytes(b"frozen")
            values = {
                "train.uz.txt": b"one\ntwo\nthree\n",
                "train.kk.txt": b"uno\ndos\ntres\n",
                "train.opus-lines.txt": b"12\n7\n8\n",
                "validation.uz.txt": b"four\n",
                "validation.kk.txt": b"cuatro\n",
                "validation.opus-lines.txt": b"34\n",
            }
            hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in values.items()}
            for name, raw in values.items():
                (root / name).write_bytes(raw)
            old_hashes = dict(hashes, **{"train.opus-lines.txt": adaptation.ordered_id_hash([12, 7])})
            prior = root / "prior.json"
            prior.write_text(json.dumps({"preparation": {"flores_revision": "dataset", "train_count": 2,
                                                          "split_sha256": old_hashes}}), encoding="utf-8")
            audit = {"train_count": 3, "validation_count": 1, "eligible_train_after_validation": 3,
                     "seed": 42, "flores_revision": "dataset", "manifest_sha256": adaptation.file_hash(manifest),
                     "manifest_commit": "initial", "training_source": {"sha256": adaptation.WIKIMEDIA_SHA256},
                     "split_sha256": hashes}
            audit_path = root / "split-audit.json"
            audit_path.write_text(json.dumps(audit), encoding="utf-8")
            with (patch.multiple(adaptation, PRIOR_RUN=prior, MANIFEST=manifest, TRAIN_COUNT=3, VALIDATION_COUNT=1),
                  patch.object(adaptation, "require_committed_manifest", return_value="initial")):
                train, valid, ids, evidence = adaptation.load_splits(root)
                self.assertEqual((len(train), valid, ids), (3, [("four", "cuatro")], [12, 7, 8]))
                self.assertEqual(evidence["previous_train_prefix_count"], 2)
                (root / "validation.uz.txt").write_bytes(b"changed\n")
                hashes["validation.uz.txt"] = adaptation.file_hash(root / "validation.uz.txt")
                audit_path.write_text(json.dumps(audit), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "original 5,000-pair run's validation split"):
                    adaptation.load_splits(root)

    def test_last_optimizer_group_contains_five_examples(self):
        sizes = [len(group) for group in adaptation.chunks(range(13_485), 20)]
        self.assertEqual(sizes, [20] * 674 + [5])


@unittest.skipUnless(all(find_spec(name) for name in ("torch", "transformers", "safetensors")),
                     "requires the adapter runtime dependencies")
class PartialCheckpointTests(unittest.TestCase):
    def test_only_final_decoder_parameters_change_and_reload(self):
        import torch
        from safetensors.torch import save_file
        from transformers import M2M100Config, M2M100ForConditionalGeneration

        config = M2M100Config(vocab_size=32, d_model=16, encoder_layers=2, decoder_layers=3,
                              encoder_attention_heads=2, decoder_attention_heads=2,
                              encoder_ffn_dim=32, decoder_ffn_dim=32, max_position_embeddings=32)
        model = M2M100ForConditionalGeneration(config).eval()
        original = M2M100ForConditionalGeneration(config).eval()
        original.load_state_dict(model.state_dict())
        updating = freeze_except_final_decoder(model)
        frozen = {name: value for name, value in model.named_parameters() if not value.requires_grad}
        self.assertEqual(set(updating), {name for name, value in model.named_parameters() if value.requires_grad})
        self.assertEqual({name.split(".")[3] for name in updating}, {"1", "2"})
        before = parameter_digest(frozen)
        tokens = torch.tensor([[7, 8, 2]])
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            with torch.no_grad():
                next(iter(updating.values())).add_(0.25)
                expected = model(input_ids=tokens, decoder_input_ids=tokens, use_cache=False).logits
            self.assertEqual(parameter_digest(frozen), before)
            save_partial_weights(model, checkpoint)
            load_partial_weights(original, checkpoint)
            with torch.no_grad():
                actual = original(input_ids=tokens, decoder_input_ids=tokens, use_cache=False).logits
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            self.assertEqual(parameter_digest({name: value for name, value in original.named_parameters()
                                               if name not in updating}), before)
            save_file({"model.decoder.embed_tokens.weight": torch.ones(3)}, checkpoint / WEIGHTS)
            with self.assertRaisesRegex(ValueError, "exactly the final two decoder blocks"):
                load_partial_weights(original, checkpoint)
