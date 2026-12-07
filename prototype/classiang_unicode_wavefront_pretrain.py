"""Train/evaluate a train-only Unicode-codepoint CPG-EI wavefront model."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from prototype.classiang_native_language import BOS_ID, EOS_ID, PAD_ID
from prototype.classiang_masked_wavefront import masked_suffix_denoising_loss
from prototype.classiang_native_text_pretrain import load_source_text_seed
from prototype.classiang_unicode_wavefront import (
    UNICODE_UNK_ID,
    NativeUnicodeMaskedSuffixDenoiser,
    UnicodeCharacterVocabulary,
    generate_unicode_wavefront,
    generate_unicode_left_to_right_reference,
)


def mask_unicode_suffix_after_prefix(
    input_ids: torch.Tensor,
    *,
    prefix_lengths: torch.Tensor,
    mask_ratio: float,
    mask_token_id: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask only Unicode codepoint/UNK targets after the known prefix.

    BOS, EOS and PAD are structural tokens and are never corruption targets.
    Every row with at least one suffix codepoint masks at least one position.
    """
    if not torch.is_tensor(input_ids) or input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("input_ids must be an integer [batch,time] tensor")
    batch, time = input_ids.shape
    if not torch.is_tensor(prefix_lengths) or tuple(prefix_lengths.shape) != (batch,):
        raise ValueError("prefix_lengths must have [batch] shape")
    if prefix_lengths.dtype not in (torch.int32, torch.int64):
        raise TypeError("prefix_lengths must be integer")
    if isinstance(mask_ratio, bool) or not isinstance(mask_ratio, (int, float)) or not math.isfinite(mask_ratio) or not 0.0 < mask_ratio <= 1.0:
        raise ValueError("mask_ratio must be finite and in (0, 1]")
    if isinstance(mask_token_id, bool) or not isinstance(mask_token_id, int) or mask_token_id < 4:
        raise ValueError("mask_token_id must be outside reserved special token IDs")
    if bool(torch.any(prefix_lengths < 0)) or bool(torch.any(prefix_lengths > time)):
        raise ValueError("prefix_lengths must lie inside the sequence")
    corrupted = input_ids.clone()
    selected = torch.zeros_like(input_ids, dtype=torch.bool)
    for row in range(batch):
        prefix = int(prefix_lengths[row].item())
        positions = torch.arange(prefix, time, device=input_ids.device)
        suffix = input_ids[row, prefix:]
        eligible = positions[
            (suffix >= UNICODE_UNK_ID)
            & (suffix != PAD_ID)
            & (suffix != mask_token_id)
        ]
        if eligible.numel() == 0:
            continue
        random_values = torch.rand(eligible.numel(), device=input_ids.device, generator=generator)
        chosen = eligible[random_values < float(mask_ratio)]
        if chosen.numel() == 0:
            chosen = eligible[torch.randint(eligible.numel(), (1,), device=input_ids.device, generator=generator)]
        selected[row, chosen] = True
        corrupted[row, chosen] = mask_token_id
    return corrupted, selected


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _windows(rows: list[dict], vocabulary: UnicodeCharacterVocabulary, max_seq_len: int) -> list[list[int]]:
    windows: list[list[int]] = []
    for row in rows:
        text = row.get("text")
        if not isinstance(text, str) or not text:
            raise ValueError("admitted rows must contain non-empty text")
        ids, _ = vocabulary.encode(text)
        for start in range(0, len(ids), max_seq_len):
            chunk = ids[start:start + max_seq_len]
            if len(chunk) >= 2 and any(token >= UNICODE_UNK_ID for token in chunk):
                windows.append(chunk)
    if not windows:
        raise ValueError("records produced no Unicode training windows")
    return windows


def _collate(windows: list[list[int]], max_seq_len: int) -> torch.Tensor:
    rows = []
    for window in windows:
        if len(window) > max_seq_len:
            raise ValueError("window exceeds max_seq_len")
        rows.append(window + [PAD_ID] * (max_seq_len - len(window)))
    return torch.tensor(rows, dtype=torch.long)


def _sample_prefix_lengths(targets: torch.Tensor, *, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=targets.device).manual_seed(seed)
    lengths = targets.ne(PAD_ID).sum(dim=1)
    result = []
    for length in lengths.tolist():
        result.append(1 if length <= 2 else int(torch.randint(1, length - 1, (1,), generator=generator).item()))
    return torch.tensor(result, dtype=torch.long, device=targets.device)


def _batches(windows, *, batch_size: int, max_seq_len: int, seed: int, epoch: int, shuffle: bool):
    indices = list(range(len(windows)))
    if shuffle:
        random.Random(seed + epoch).shuffle(indices)
    for start in range(0, len(indices), batch_size):
        yield _collate([windows[index] for index in indices[start:start + batch_size]], max_seq_len)


def _evaluate(model, windows, *, batch_size: int, seed: int, unigram_counts: torch.Tensor) -> dict:
    model.eval()
    sums = [0.0] * model.max_depth
    counts = 0
    unigram_nll_bits_sum = 0.0
    unigram_prior = (unigram_counts.to(dtype=torch.float64) + 1.0)
    unigram_prior = unigram_prior / unigram_prior.sum()
    with torch.no_grad():
        for batch_index, targets in enumerate(_batches(
            windows, batch_size=batch_size, max_seq_len=model.config.max_seq_len,
            seed=seed, epoch=0, shuffle=False,
        )):
            prefix = _sample_prefix_lengths(targets, seed=seed + batch_index)
            corrupted, mask = mask_unicode_suffix_after_prefix(
                targets, prefix_lengths=prefix, mask_ratio=0.6,
                mask_token_id=model.mask_token_id,
                generator=torch.Generator().manual_seed(seed + batch_index + 7919),
            )
            output = model(corrupted, mask_ratio=mask.to(dtype=torch.float32) * 0.6)
            valid = mask & targets.ne(PAD_ID)
            count = int(valid.sum().item())
            counts += count
            target_ids = targets[valid].long()
            unigram_nll_bits_sum += float((-torch.log2(unigram_prior[target_ids])).sum().item())
            for depth, logits in enumerate(output["logits_by_depth"]):
                loss = F.cross_entropy(logits[valid].float(), targets[valid], reduction="mean")
                sums[depth] += float(loss.item()) * count
    return {
        "masked_target_count": counts,
        "unigram_baseline_nll_bits_per_codepoint": unigram_nll_bits_sum / max(1, counts),
        "uniform_baseline_nll_bits_per_codepoint": math.log2(model.vocab_size),
        "per_depth": {
            str(depth + 1): {
                "mean_cross_entropy_nats": sums[depth] / max(1, counts),
                "nll_bits_per_codepoint": sums[depth] / max(1, counts) / math.log(2.0),
                "perplexity": math.exp(min(80.0, sums[depth] / max(1, counts))),
            } for depth in range(model.max_depth)
        },
    }


def _generation(model, vocabulary, dev_rows, *, generation_tokens: int, wavefront_steps: int):
    results = {}
    prompts = []
    for row in dev_rows[:3]:
        text = row["text"]
        prompt = text[:min(8, max(1, len(text) // 4))]
        if not prompt:
            prompt = "天"
        prompt_payload, prompt_unknown = vocabulary.encode(prompt, add_special_tokens=False)
        prompt_ids = [BOS_ID, *prompt_payload]
        available = model.config.max_seq_len - len(prompt_ids)
        count = min(generation_tokens, available)
        if count < 1:
            continue
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long)
        prompts.append((prompt, prompt_tensor, prompt_unknown, count))
    if not prompts:
        raise ValueError("no validation prompts available for Unicode wavefront")
    for depth in range(1, model.max_depth + 1):
        rows = []
        outputs = []
        ar_rows = []
        ar_outputs = []
        for prompt, prompt_ids, prompt_unknown, count in prompts:
            generated, trace = generate_unicode_wavefront(
                model, prompt_ids,
                max_new_tokens=count,
                denoising_steps=min(wavefront_steps, count),
                depth=depth,
            )
            suffix = generated[0, prompt_ids.shape[1]:].tolist()
            text, output_unknown = vocabulary.decode(suffix)
            text.encode("utf-8", errors="strict")
            outputs.append(text)
            rows.append({
                "prompt": prompt,
                "generated": text,
                "prompt_unknown_codepoints": prompt_unknown,
                "output_unknown_codepoints": output_unknown,
                "utf8_valid": True,
                "unique_character_ratio": len(set(text)) / len(text) if text else 0.0,
                "bigram_repeat_rate": (
                    sum(text[i:i+2] in text[:i] for i in range(len(text)-1))
                    / max(1, len(text)-1)
                ),
                "trigram_repeat_rate": (
                    sum(text[i:i+3] in text[:i] for i in range(len(text)-2))
                    / max(1, len(text)-2)
                ),
                "wavefront_trace": trace,
            })

            ar_generated = generate_unicode_left_to_right_reference(
                model, prompt_ids, max_new_tokens=count, depth=depth,
            )
            ar_suffix = ar_generated[0, prompt_ids.shape[1]:].tolist()
            ar_text, ar_unknown = vocabulary.decode(ar_suffix)
            ar_text.encode("utf-8", errors="strict")
            ar_outputs.append(ar_text)
            ar_rows.append({
                "prompt": prompt,
                "generated": ar_text,
                "prompt_unknown_codepoints": prompt_unknown,
                "output_unknown_codepoints": ar_unknown,
                "utf8_valid": True,
                "unique_character_ratio": len(set(ar_text)) / len(ar_text) if ar_text else 0.0,
                "bigram_repeat_rate": (
                    sum(ar_text[i:i+2] in ar_text[:i] for i in range(len(ar_text)-1))
                    / max(1, len(ar_text)-1)
                ),
                "trigram_repeat_rate": (
                    sum(ar_text[i:i+3] in ar_text[:i] for i in range(len(ar_text)-2))
                    / max(1, len(ar_text)-2)
                ),
            })
        results[str(depth)] = {
            "prompt_count": len(rows),
            "distinct_output_count": len(set(outputs)),
            "utf8_valid_output_count": sum(row["utf8_valid"] for row in rows),
            "mean_unknown_codepoints": sum(row["output_unknown_codepoints"] for row in rows) / len(rows),
            "mean_unique_character_ratio": sum(row["unique_character_ratio"] for row in rows) / len(rows),
            "mean_bigram_repeat_rate": sum(row["bigram_repeat_rate"] for row in rows) / len(rows),
            "mean_trigram_repeat_rate": sum(row["trigram_repeat_rate"] for row in rows) / len(rows),
            "rows": rows,
            "left_to_right_reference": {
                "prompt_count": len(ar_rows),
                "distinct_output_count": len(set(ar_outputs)),
                "utf8_valid_output_count": sum(row["utf8_valid"] for row in ar_rows),
                "mean_unknown_codepoints": sum(row["output_unknown_codepoints"] for row in ar_rows) / len(ar_rows),
                "mean_unique_character_ratio": sum(row["unique_character_ratio"] for row in ar_rows) / len(ar_rows),
                "mean_bigram_repeat_rate": sum(row["bigram_repeat_rate"] for row in ar_rows) / len(ar_rows),
                "mean_trigram_repeat_rate": sum(row["trigram_repeat_rate"] for row in ar_rows) / len(ar_rows),
                "rows": ar_rows,
            },
        }
    return results




def train_unicode_wavefront(
    corpus_dir: str | Path,
    checkpoint_path: str | Path,
    report_path: str | Path,
    *,
    license_cohort: str = "CC0-1.0",
    max_chars: int = 2048,
    dimension: int = 32,
    slots: int = 8,
    max_seq_len: int = 128,
    max_depth: int = 3,
    batch_size: int = 16,
    epochs: int = 1,
    learning_rate: float = 2e-4,
    max_train_records: int = 0,
    max_dev_records: int = 0,
    generation_tokens: int = 16,
    wavefront_steps: int = 4,
    seed: int = 17,
) -> dict:
    for value, name in (
        (max_chars,"max_chars"),(dimension,"dimension"),(slots,"slots"),
        (max_seq_len,"max_seq_len"),(max_depth,"max_depth"),(batch_size,"batch_size"),
        (epochs,"epochs"),(generation_tokens,"generation_tokens"),(wavefront_steps,"wavefront_steps"),
    ):
        if isinstance(value,bool) or not isinstance(value,int) or value<1:
            raise ValueError(f"{name} must be a positive integer")
    for value,name in ((max_train_records,"max_train_records"),(max_dev_records,"max_dev_records")):
        if isinstance(value,bool) or not isinstance(value,int) or value<0:
            raise ValueError(f"{name} must be a non-negative integer")
    if max_seq_len<=generation_tokens or wavefront_steps>generation_tokens:
        raise ValueError("max_seq_len must exceed generation_tokens and wavefront_steps cannot exceed generation_tokens")
    if not math.isfinite(learning_rate) or learning_rate<=0:
        raise ValueError("learning_rate must be finite and positive")
    if isinstance(seed,bool) or not isinstance(seed,int):
        raise ValueError("seed must be an integer")
    if Path(checkpoint_path).resolve()==Path(report_path).resolve():
        raise ValueError("checkpoint and report paths must differ")

    torch.manual_seed(seed)
    snapshot,train_all,dev_all=load_source_text_seed(corpus_dir,license_cohort=license_cohort)
    train_rows=list(train_all);dev_rows=list(dev_all)
    random.Random(seed).shuffle(train_rows);random.Random(seed+1).shuffle(dev_rows)
    if max_train_records: train_rows=train_rows[:max_train_records]
    if max_dev_records: dev_rows=dev_rows[:max_dev_records]
    if not train_rows or not dev_rows:
        raise ValueError("Unicode wavefront requires non-empty train and dev records")

    vocabulary=UnicodeCharacterVocabulary.fit(
        [row["text"] for row in train_rows],max_chars=max_chars,
    )
    train_codepoints=sum(len(row["text"]) for row in train_rows)
    train_ids=[vocabulary.encode(row["text"],add_special_tokens=False) for row in train_rows]
    train_unknown=sum(unknown for _,unknown in train_ids)
    train_windows=_windows(train_rows,vocabulary,max_seq_len)
    dev_windows=_windows(dev_rows,vocabulary,max_seq_len)
    dev_codepoints=sum(len(row["text"]) for row in dev_rows)
    dev_unknown=sum(vocabulary.encode(row["text"],add_special_tokens=False)[1] for row in dev_rows)

    model=NativeUnicodeMaskedSuffixDenoiser(
        vocabulary,dimension=dimension,slots=slots,max_seq_len=max_seq_len,max_depth=max_depth,
    )
    unigram_counts = torch.ones(model.vocab_size, dtype=torch.float64)
    for window in train_windows:
        for token in window:
            if UNICODE_UNK_ID <= token < model.vocab_size:
                unigram_counts[token] += 1.0
    initial_validation = _evaluate(
        model, dev_windows, batch_size=batch_size, seed=seed+31337,
        unigram_counts=unigram_counts,
    )
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=0.01)
    epochs_report=[]
    validation=None
    for epoch in range(epochs):
        model.train()
        total=0;batch_count=0;losses=[0.0]*max_depth
        for batch_index,targets in enumerate(_batches(
            train_windows,batch_size=batch_size,max_seq_len=max_seq_len,
            seed=seed,epoch=epoch,shuffle=True,
        )):
            prefix=_sample_prefix_lengths(targets,seed=seed+epoch*100003+batch_index)
            ratio=0.25+0.65*((batch_index%5)/4.0)
            corrupted,mask=mask_unicode_suffix_after_prefix(
                targets,prefix_lengths=prefix,mask_ratio=ratio,
                mask_token_id=model.mask_token_id,
                generator=torch.Generator().manual_seed(seed+epoch*1009+batch_index),
            )
            optimizer.zero_grad(set_to_none=True)
            output=model(corrupted,mask_ratio=mask.to(dtype=torch.float32)*ratio)
            loss,metrics=masked_suffix_denoising_loss(output["logits_by_depth"],targets,mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step()
            count=int(metrics["masked_target_count"]);total+=count;batch_count+=1
            for depth in range(max_depth):
                losses[depth]+=metrics[f"depth_{depth+1}_cross_entropy"]*count
        if total<1: raise ValueError("training produced no masked targets")
        validation = _evaluate(
            model, dev_windows, batch_size=batch_size,
            seed=seed+31337, unigram_counts=unigram_counts,
        )
        epochs_report.append({
            "epoch":epoch+1,
            "batches":batch_count,
            "masked_targets":total,
            "per_depth_cross_entropy_nats":{str(d+1):losses[d]/total for d in range(max_depth)},
            "validation_nll_bits_per_codepoint":{
                depth:metrics["nll_bits_per_codepoint"]
                for depth,metrics in validation["per_depth"].items()
            },
            "validation_unigram_baseline_nll_bits_per_codepoint":validation["unigram_baseline_nll_bits_per_codepoint"],
            "validation_uniform_baseline_nll_bits_per_codepoint":validation["uniform_baseline_nll_bits_per_codepoint"],
        })

    if validation is None:
        raise RuntimeError("no validation result produced")
    generation=_generation(
        model,vocabulary,dev_rows,generation_tokens=generation_tokens,wavefront_steps=wavefront_steps,
    )
    checkpoint=Path(checkpoint_path);checkpoint.parent.mkdir(parents=True,exist_ok=True)
    torch.save({
        "format":"zhouyi-ai.native-unicode-wavefront-checkpoint","schema_version":1,
        "vocabulary":list(vocabulary.characters),
        "model_config":{"vocab_size":vocabulary.vocab_size,"dimension":dimension,"slots":slots,
                        "max_seq_len":max_seq_len,"max_depth":max_depth},
        "state_dict":model.state_dict(),
    },checkpoint)
    admission=snapshot["manifest"].get("unsupervised_pretraining_admission",{})
    report={
        "format":"zhouyi-ai.native-unicode-wavefront-report","schema_version":1,
        "license_cohort":snapshot["license"],"parameter_count":model.parameter_count(),
        "config":{"max_chars":max_chars,"actual_character_vocab_size":len(vocabulary.characters),
                  "dimension":dimension,"slots":slots,"max_seq_len":max_seq_len,"max_depth":max_depth,
                  "batch_size":batch_size,"epochs":epochs,"learning_rate":learning_rate,"seed":seed,
                  "objective":"masked_suffix_multi_depth_cross_entropy",
                  "sampler":"confidence_ordered_frozen_commit_codepoint_wavefront"},
        "train_record_count":len(train_rows),"train_record_count_available":len(train_all),
        "dev_record_count":len(dev_rows),"dev_record_count_available":len(dev_all),
        "train_window_count":len(train_windows),"dev_window_count":len(dev_windows),
        "train_codepoint_count":train_codepoints,"train_unknown_codepoint_count":train_unknown,
        "train_unknown_codepoint_rate":train_unknown/max(1,train_codepoints),
        "dev_codepoint_count":dev_codepoints,"dev_unknown_codepoint_count":dev_unknown,
        "dev_unknown_codepoint_rate":dev_unknown/max(1,dev_codepoints),
        "source_seed_manifest_sha256":admission.get("source_seed_manifest_sha256"),
        "pretraining_admission_ledger_sha256":admission.get("admission_ledger_sha256"),
        "epoch_metrics":epochs_report,"initial_validation":initial_validation,
        "validation":validation,"generation":generation,
        "checkpoint_sha256":_sha256_file(checkpoint),
        "locked_test_opened":False,"semantic_gold_used":False,
        "claim_boundary":"Codepoint-level tokens guarantee valid Unicode output, not semantic quality. Vocabulary is fitted only on selected train text; dev-only codepoints map to UNK. This is a small denoising-wavefront pilot, not an AR-equivalent decoder or a speedup claim.",
    }
    report_target=Path(report_path);report_target.parent.mkdir(parents=True,exist_ok=True)
    report_target.write_text(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir",required=True)
    parser.add_argument("--license-cohort",choices=("CC0-1.0","CC-BY-SA-4.0"),default="CC0-1.0")
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--report",required=True)
    parser.add_argument("--max-chars",type=int,default=2048)
    parser.add_argument("--dimension",type=int,default=32)
    parser.add_argument("--slots",type=int,default=8)
    parser.add_argument("--max-seq-len",type=int,default=128)
    parser.add_argument("--max-depth",type=int,default=3)
    parser.add_argument("--batch-size",type=int,default=16)
    parser.add_argument("--epochs",type=int,default=1)
    parser.add_argument("--learning-rate",type=float,default=2e-4)
    parser.add_argument("--max-train-records",type=int,default=0)
    parser.add_argument("--max-dev-records",type=int,default=0)
    parser.add_argument("--generation-tokens",type=int,default=16)
    parser.add_argument("--wavefront-steps",type=int,default=4)
    parser.add_argument("--seed",type=int,default=17)
    a=parser.parse_args(argv)
    report=train_unicode_wavefront(
        a.corpus_dir,a.checkpoint,a.report,license_cohort=a.license_cohort,
        max_chars=a.max_chars,dimension=a.dimension,slots=a.slots,max_seq_len=a.max_seq_len,
        max_depth=a.max_depth,batch_size=a.batch_size,epochs=a.epochs,learning_rate=a.learning_rate,
        max_train_records=a.max_train_records,max_dev_records=a.max_dev_records,
        generation_tokens=a.generation_tokens,wavefront_steps=a.wavefront_steps,seed=a.seed,
    )
    print(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2))


if __name__=="__main__":
    main()
