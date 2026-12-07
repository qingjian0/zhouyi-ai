import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch=None

if torch is not None:
    from prototype.classiang_native_language import BOS_ID
    from prototype.classiang_unicode_wavefront import (
        NativeUnicodeMaskedSuffixDenoiser,
        UnicodeCharacterVocabulary,
        generate_unicode_wavefront,
        generate_unicode_left_to_right_reference,
    )
    from prototype.classiang_unicode_wavefront_pretrain import (
        mask_unicode_suffix_after_prefix,
        train_unicode_wavefront,
    )


@unittest.skipIf(torch is None,"PyTorch is not installed")
class UnicodeWavefrontTests(unittest.TestCase):
    def rows(self,prefix):
        return [
            {"source_text_id":f"{prefix}-a","source_family_id":f"{prefix}-family-a","text":"天地玄黄宇宙洪荒日月盈昃"},
            {"source_text_id":f"{prefix}-b","source_family_id":f"{prefix}-family-b","text":"寒来暑往秋收冬藏闰余成岁律吕调阳"},
        ]

    def test_vocabulary_is_train_only_deterministic_and_round_trips(self):
        texts=["天地玄黄天地","宇宙洪荒"]
        vocab=UnicodeCharacterVocabulary.fit(texts,max_chars=16)
        ids,unknown=vocab.encode("天地天")
        decoded,decoded_unknown=vocab.decode(ids)
        self.assertEqual(decoded,"天地天")
        self.assertEqual(unknown,0)
        self.assertEqual(decoded_unknown,0)
        _,oov=vocab.encode("龘")
        self.assertEqual(oov,1)
        self.assertNotIn("龘",vocab.characters)
        self.assertEqual(UnicodeCharacterVocabulary.fit(texts,max_chars=16),vocab)

    def test_unicode_masking_never_masks_bos_eos_or_pad(self):
        vocab=UnicodeCharacterVocabulary.fit(["天地玄黄"],max_chars=8)
        encoded,_=vocab.encode("天地",add_special_tokens=True)
        ids=torch.tensor([encoded+[0]],dtype=torch.long)
        corrupted,mask=mask_unicode_suffix_after_prefix(
            ids,
            prefix_lengths=torch.tensor([1]),
            mask_ratio=1.0,
            mask_token_id=vocab.mask_token_id,
            generator=torch.Generator().manual_seed(17),
        )
        self.assertFalse(bool(mask[0,0]))  # BOS
        self.assertFalse(bool(mask[0,3]))  # EOS
        self.assertFalse(bool(mask[0,4]))  # PAD
        self.assertTrue(bool(mask[0,1:3].any()))
        self.assertEqual(int(corrupted[0,0]),1)
        self.assertEqual(int(corrupted[0,3]),2)
        self.assertEqual(int(corrupted[0,4]),0)

    def test_masked_wavefront_outputs_valid_unicode_and_freezes_prompt(self):
        torch.manual_seed(13)
        vocab=UnicodeCharacterVocabulary.fit(["天地玄黄宇宙洪荒","日月盈昃"],max_chars=32)
        model=NativeUnicodeMaskedSuffixDenoiser(
            vocab,dimension=16,slots=4,max_seq_len=32,max_depth=2,
        ).train()
        prompt_payload,_=vocab.encode("天地",add_special_tokens=False)
        prompt=torch.tensor([[BOS_ID,*prompt_payload]],dtype=torch.long)
        out,trace=generate_unicode_wavefront(
            model,prompt,max_new_tokens=8,denoising_steps=4,depth=2,
        )
        self.assertTrue(torch.equal(out[:,:prompt.shape[1]],prompt))
        self.assertFalse(bool(out.eq(model.mask_token_id).any()))
        text,unknown=vocab.decode(out[0,prompt.shape[1]:].tolist())
        text.encode("utf-8",errors="strict")
        self.assertTrue(model.training)
        self.assertEqual(sum(x["committed_count"] for x in trace),8)
        self.assertEqual(trace[-1]["remaining_count"],0)

    def test_left_to_right_reference_predicts_only_the_final_mask_and_preserves_prompt(self):
        torch.manual_seed(23)
        vocab=UnicodeCharacterVocabulary.fit(["天地玄黄宇宙洪荒日月盈昃"],max_chars=32)
        model=NativeUnicodeMaskedSuffixDenoiser(
            vocab,dimension=16,slots=4,max_seq_len=32,max_depth=2,
        ).train()
        prompt_payload,_=vocab.encode("天地",add_special_tokens=False)
        prompt=torch.tensor([[BOS_ID,*prompt_payload]],dtype=torch.long)
        generated=generate_unicode_left_to_right_reference(
            model,prompt,max_new_tokens=4,depth=2,
        )
        self.assertTrue(torch.equal(generated[:,:prompt.shape[1]],prompt))
        self.assertEqual(generated.shape[1],prompt.shape[1]+4)
        text,_=vocab.decode(generated[0,prompt.shape[1]:].tolist())
        text.encode("utf-8",errors="strict")
        self.assertTrue(model.training)

    def test_model_and_masked_loss_train_across_shared_depth(self):
        torch.manual_seed(17)
        vocab=UnicodeCharacterVocabulary.fit(["天地玄黄宇宙洪荒日月盈昃"],max_chars=32)
        model=NativeUnicodeMaskedSuffixDenoiser(vocab,dimension=16,slots=4,max_seq_len=32,max_depth=3)
        ids,_=vocab.encode("天地玄黄宇宙洪荒")
        targets=torch.tensor([ids],dtype=torch.long)
        from prototype.classiang_masked_wavefront import mask_suffix_after_prefix,masked_suffix_denoising_loss
        corrupted,mask=mask_suffix_after_prefix(
            targets,prefix_lengths=torch.tensor([2]),mask_ratio=0.75,
            mask_token_id=model.mask_token_id,generator=torch.Generator().manual_seed(7),
        )
        output=model(corrupted)
        loss,metrics=masked_suffix_denoising_loss(output["logits_by_depth"],targets,mask)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(len(output["logits_by_depth"]),3)
        self.assertGreater(metrics["masked_target_count"],0)
        self.assertTrue(all(p.grad is not None for p in model.shared_update.parameters()))

    def test_train_pilot_saves_vocab_checkpoint_and_provenance_report(self):
        snapshot={"license":"CC0-1.0","manifest":{"unsupervised_pretraining_admission":{
            "source_seed_manifest_sha256":"seed-digest","admission_ledger_sha256":"ledger-digest",
        }}}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch(
                "prototype.classiang_unicode_wavefront_pretrain.load_source_text_seed",
                return_value=(snapshot,self.rows("train"),self.rows("dev")),
            ):
                report=train_unicode_wavefront(
                    root,root/"unicode.pt",root/"report.json",
                    max_chars=32,dimension=8,slots=2,max_seq_len=64,max_depth=2,
                    batch_size=2,epochs=1,generation_tokens=4,wavefront_steps=2,seed=31,
                )
            disk=json.loads((root/"report.json").read_text(encoding="utf-8"))
            self.assertEqual(report,disk)
            self.assertEqual(report["train_record_count"],2)
            self.assertEqual(report["dev_record_count"],2)
            self.assertEqual(set(report["generation"]),{"1","2"})
            self.assertTrue(all(depth["utf8_valid_output_count"]==2 for depth in report["generation"].values()))
            self.assertEqual(set(report["initial_validation"]["per_depth"]),{"1","2"})
            self.assertEqual(len(report["epoch_metrics"]),1)
            self.assertIn("validation_nll_bits_per_codepoint",report["epoch_metrics"][0])
            self.assertGreater(report["validation"]["uniform_baseline_nll_bits_per_codepoint"],0)
            self.assertGreater(report["validation"]["unigram_baseline_nll_bits_per_codepoint"],0)
            self.assertTrue(report["source_seed_manifest_sha256"])
            self.assertFalse(report["locked_test_opened"])
            self.assertFalse(report["semantic_gold_used"])
            checkpoint=torch.load(root/"unicode.pt",map_location="cpu",weights_only=True)
            self.assertEqual(checkpoint["format"],"zhouyi-ai.native-unicode-wavefront-checkpoint")
            self.assertGreater(len(checkpoint["vocabulary"]),0)


if __name__=="__main__":
    unittest.main()
