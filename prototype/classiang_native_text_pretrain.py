"""Unsupervised byte-LM pretraining from an isolated existing source-text license cohort.

This fast lane is independent of semantic Gold/M19/M2 admission. It preserves
the existing source-family train/dev split and never opens locked_test.
"""
from __future__ import annotations
import argparse, hashlib, json, math, random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence
try:
    import torch
except ImportError as exc:
    raise ImportError("Install the optional model extra: pip install -e '.[model]'") from exc
from prototype.classiang_native_language import (
    PAD_ID, NativeClassiangLanguageModel, NativeLanguageConfig, NativeLanguageStreamState,
    causal_language_loss, parallel_span_boundary_mask, parallel_span_loss, encode_utf8_bytes, save_native_language_checkpoint,
    native_language_model_sha256, native_language_model_parameter_versions,
)

UNSUPERVISED_USE = "unsupervised_byte_lm_pretraining"

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def iter_windows(text: str, max_seq_len: int):
    ids = encode_utf8_bytes(text)
    start = 0
    while start < len(ids) - 1:
        row = ids[start:start + max_seq_len]
        if len(row) >= 2:
            yield row
        if start + max_seq_len >= len(ids):
            break
        start += max_seq_len - 1

def collate(windows: Sequence[Sequence[int]]):
    width = max(map(len, windows))
    batch = torch.full((len(windows), width), PAD_ID, dtype=torch.long)
    for i, row in enumerate(windows):
        batch[i, :len(row)] = torch.tensor(row, dtype=torch.long)
    return batch

def _load_split(root: Path, split_specs: dict, split: str, license_id: str) -> list[dict]:
    spec = split_specs[split]
    rel = spec["path"]
    if Path(rel).name != rel:
        raise ValueError("unsafe split path")
    path = root / rel
    if _sha_file(path) != spec["sha256"]:
        raise ValueError(f"{split} split SHA-256 mismatch")
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{split} row {n} has empty text")
        raw = text.encode("utf-8")
        if row.get("text_sha256") != _sha(raw):
            raise ValueError(f"{split} row {n} text digest mismatch")
        if row.get("utf8_bytes") != len(raw):
            raise ValueError(f"{split} row {n} UTF-8 byte count mismatch")
        if row.get("license_id") != license_id:
            raise ValueError(f"{split} row {n} is outside the requested license cohort")
        if not row.get("source_family_id"):
            raise ValueError(f"{split} row {n} lacks source-family identity")
        # This byte-LM fast lane has a separate use-specific admission gate.
        # Neither an open-source license nor semantic_gold_admitted=False
        # implies permission to use a source row for unsupervised pretraining.
        if row.get("unsupervised_pretraining_permitted") is not True:
            raise ValueError(
                f"{split} row {n} lacks explicit unsupervised_pretraining_permitted=true"
            )
        review_id = row.get("unsupervised_pretraining_review_id")
        if not isinstance(review_id, str) or not review_id.strip():
            raise ValueError(
                f"{split} row {n} lacks an unsupervised pretraining review reference"
            )
        review_bindings = {
            "unsupervised_pretraining_review_source_text_sha256": row["text_sha256"],
            "unsupervised_pretraining_review_license_id": license_id,
            "unsupervised_pretraining_review_source_uri": row.get("source_uri"),
            "unsupervised_pretraining_review_upstream_commit": row.get("upstream_commit"),
            "unsupervised_pretraining_review_allowed_use": UNSUPERVISED_USE,
        }
        for field, expected in review_bindings.items():
            if (not isinstance(expected, str) or not expected.strip()
                    or row.get(field) != expected):
                raise ValueError(
                    f"{split} row {n} has an unsupervised pretraining review binding mismatch: {field}"
                )
        rows.append(row)
    if len(rows) != spec["record_count"]:
        raise ValueError(f"{split} record count mismatch")
    if {r["source_family_id"] for r in rows} != set(spec["source_families"]):
        raise ValueError(f"{split} source-family manifest mismatch")
    return rows

def load_source_text_seed(corpus_dir, license_cohort="CC0-1.0"):
    root = Path(corpus_dir)
    raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw.decode("utf-8"))
    if manifest.get("release_tier") != "provisional_source_text_seed":
        raise ValueError("unsupported source-text seed release tier")
    if manifest.get("status") != "candidate_source_text_package_ready":
        raise ValueError("source-text seed is not ready")
    if license_cohort == "CC0-1.0":
        if manifest.get("source_license_declaration") != "CC0-1.0 (primary cohort)":
            raise ValueError("CC0 primary cohort declaration is missing")
        split_root = root
        split_specs = manifest["splits"]
        cohort = {"license": "CC0-1.0", "source_repository": manifest.get("upstream_source"),
                  "source_commit": manifest.get("upstream_commit"),
                  "attribution_required": False, "share_alike_required": False}
    elif license_cohort == "CC-BY-SA-4.0":
        cohort = manifest.get("licensed_sets", {}).get("CC-BY-SA-4.0")
        if not isinstance(cohort, dict) or cohort.get("source_license") != "CC BY-SA 4.0":
            raise ValueError("CC BY-SA 4.0 cohort metadata is missing")
        if cohort.get("attribution_required") is not True or cohort.get("share_alike_required") is not True:
            raise ValueError("CC BY-SA attribution and share-alike requirements must be preserved")
        split_root = root / "cc_by_sa_4.0"
        split_specs = cohort["splits"]
        cohort = {"license": "CC-BY-SA-4.0",
                  "source_repository": cohort.get("source_repository"),
                  "source_commit": cohort.get("source_commit"),
                  "attribution_required": True, "share_alike_required": True}
    else:
        raise ValueError("unsupported source-text license cohort")
    train = _load_split(split_root, split_specs, "train", license_cohort)
    dev = _load_split(split_root, split_specs, "dev", license_cohort)
    train_families = {r["source_family_id"] for r in train}
    dev_families = {r["source_family_id"] for r in dev}
    if train_families & dev_families:
        raise ValueError("source-family leakage between train and dev")
    return {"manifest": manifest, "manifest_sha256": _sha(raw), **cohort}, train, dev

def _batches(rows, *, max_seq_len, batch_size, seed, epoch, shuffle):
    ordered = list(rows)
    if shuffle:
        random.Random(seed + epoch).shuffle(ordered)
    pending = []
    for row in ordered:
        for window in iter_windows(row["text"], max_seq_len):
            pending.append(window)
            if len(pending) == batch_size:
                yield collate(pending)
                pending = []
    if pending:
        yield collate(pending)

def _detach_stream_state(
    state: NativeLanguageStreamState, *, model: NativeClassiangLanguageModel,
) -> NativeLanguageStreamState:
    """Truncate BPTT and deliberately bind carried state to post-step weights.

    Stateful pretraining updates weights between chunks while retaining the
    detached recurrent summary. This explicit rebind records that documented
    truncated-BPTT transition; ordinary callers cannot silently relabel a stale
    state as belonging to new weights.
    """
    return NativeLanguageStreamState(
        recurrent_states=tuple(value.detach() for value in state.recurrent_states),
        position_offset=state.position_offset,
        batch_size=state.batch_size,
        next_token_logits=state.next_token_logits.detach(),
        next_parallel_logits=(None if state.next_parallel_logits is None
                              else state.next_parallel_logits.detach()),
        utf8_states=state.utf8_states,
        eos_finished=state.eos_finished,
        eos_finished_rows=state.eos_finished_rows,
        model_sha256=native_language_model_sha256(model),
        model_identity=id(model),
        model_parameter_versions=native_language_model_parameter_versions(model),
    )


def _run_stateful_stream_epoch(model, rows, *, max_seq_len, batch_size, seed=0,
                               epoch=0, shuffle=False, optimizer=None,
                               mask_cross_document_parallel_spans=True,
                               parallel_span_weight=0.25):
    """Pack admitted records into continuous lanes and carry GRU state across chunks.

    BOS/EOS delimit documents. Each lane is contiguous within the packed train
    split; hidden state is detached at chunk boundaries to bound BPTT memory.
    The same chunks train both next-byte and parallel-span prediction heads.
    """
    if type(mask_cross_document_parallel_spans) is not bool:
        raise ValueError("mask_cross_document_parallel_spans must be a boolean")
    if isinstance(parallel_span_weight, bool) or not isinstance(parallel_span_weight, (int, float)) or not math.isfinite(parallel_span_weight) or parallel_span_weight < 0:
        raise ValueError("parallel_span_weight must be finite and non-negative")

    ordered = list(rows)
    if shuffle:
        random.Random(seed + epoch).shuffle(ordered)
    tokens = []
    for row in ordered:
        tokens.extend(encode_utf8_bytes(row["text"]))
    if len(tokens) <= batch_size:
        raise ValueError("packed stream is too short for the requested batch size")
    lane_length = (len(tokens) - 1) // batch_size
    if lane_length < 1:
        raise ValueError("packed stream lanes must contain at least one prediction target")
    lane_starts = [index * lane_length for index in range(batch_size)]
    state = None
    offset = targets = steps = loss_sum = 0
    parallel_loss_sum = parallel_targets = parallel_correct = 0
    horizon = model.config.parallel_prediction_horizon
    while offset < lane_length:
        width = min(max_seq_len, lane_length - offset)
        input_ids = torch.tensor(
            [tokens[start + offset:start + offset + width] for start in lane_starts],
            dtype=torch.long,
        )
        target_ids = torch.tensor(
            [tokens[start + offset + 1:start + offset + width + 1] for start in lane_starts],
            dtype=torch.long,
        )
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        output, next_state = model.forward_stream(
            input_ids, state, include_parallel_logits=True,
        )
        next_byte_loss = torch.nn.functional.cross_entropy(
            output["logits"].reshape(-1, model.config.vocab_size), target_ids.reshape(-1),
        )
        parallel_target_mask = (
            parallel_span_boundary_mask(input_ids, horizon)
            if mask_cross_document_parallel_spans else None
        )
        span_loss = parallel_span_loss(
            output["parallel_logits"], input_ids, target_mask=parallel_target_mask,
        )
        objective = next_byte_loss + parallel_span_weight * span_loss
        if not torch.isfinite(objective):
            raise FloatingPointError("non-finite stateful stream language loss")
        count = int(target_ids.numel())
        span_count = 0
        loss_sum += float(next_byte_loss.detach().item()) * count
        targets += count
        for offset_h in range(1, horizon + 1):
            usable = width - offset_h
            if usable <= 0:
                continue
            predictions = output["parallel_logits"][:, :usable, offset_h - 1, :].argmax(dim=-1)
            expected = input_ids[:, offset_h:]
            valid_targets = expected.ne(PAD_ID)
            if parallel_target_mask is not None:
                valid_targets &= parallel_target_mask[:, :usable, offset_h - 1]
            span_count += int(valid_targets.sum().item())
            parallel_correct += int((predictions.eq(expected) & valid_targets).sum().item())
        parallel_loss_sum += float(span_loss.detach().item()) * span_count
        parallel_targets += span_count
        steps += 1
        if optimizer is not None:
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        state = _detach_stream_state(next_state, model=model)
        offset += width
    if not targets:
        raise ValueError("stateful stream produced no next-byte targets")
    mean = loss_sum / targets
    return {"mean_next_byte_cross_entropy": mean,
            "perplexity": math.exp(min(mean, 30.0)),
            "target_byte_count": targets,
            "window_count": steps * batch_size,
            "stream_chunk_count": steps,
            "stream_lane_tokens": lane_length,
            "stream_final_position_offset": state.position_offset,
            "mean_parallel_span_cross_entropy": parallel_loss_sum / max(1, parallel_targets),
            "parallel_span_top1_accuracy": parallel_correct / max(1, parallel_targets),
            "parallel_target_count": parallel_targets}


def _evaluate(
    model, rows, *, max_seq_len, batch_size,
    mask_cross_document_parallel_spans=True, parallel_span_weight=0.25,
):
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            metrics = _run_stateful_stream_epoch(
                model, rows, max_seq_len=max_seq_len, batch_size=batch_size,
                seed=0, epoch=0, shuffle=False,
                mask_cross_document_parallel_spans=mask_cross_document_parallel_spans,
                parallel_span_weight=parallel_span_weight,
            )
    finally:
        model.train(was_training)
    return metrics

def _source_distribution(rows):
    """Summarize byte/document/character balance without copying source text."""
    family_bytes = defaultdict(int)
    family_records = Counter()
    character_counts = Counter()
    document_lengths = []
    for row in rows:
        text = row["text"]
        family = row.get("source_family_id")
        if not isinstance(family, str) or not family:
            raise ValueError("source distribution requires source_family_id")
        byte_count = len(text.encode("utf-8"))
        family_bytes[family] += byte_count
        family_records[family] += 1
        document_lengths.append(byte_count)
        character_counts.update(text)
    total_bytes = sum(family_bytes.values())
    total_characters = sum(character_counts.values())
    entropy = (
        -sum((count / total_characters) * math.log2(count / total_characters)
             for count in character_counts.values())
        if total_characters else 0.0
    )
    ordered_lengths = sorted(document_lengths)
    p95_index = max(0, math.ceil(0.95 * len(ordered_lengths)) - 1)
    return {
        "record_count": len(rows),
        "utf8_byte_count": total_bytes,
        "source_family_count": len(family_bytes),
        "document_length_bytes": {
            "mean": total_bytes / len(rows) if rows else 0.0,
            "median": (
                (ordered_lengths[(len(ordered_lengths) - 1) // 2]
                 + ordered_lengths[len(ordered_lengths) // 2]) / 2
                if ordered_lengths else 0.0
            ),
            "p95": ordered_lengths[p95_index] if ordered_lengths else 0,
            "max": max(ordered_lengths, default=0),
        },
        "character_count": total_characters,
        "unique_character_count": len(character_counts),
        "character_entropy_bits": entropy,
        "top_characters": [
            {"character": character, "count": count,
             "share": count / total_characters}
            for character, count in character_counts.most_common(20)
        ],
        "source_families_by_bytes": [
            {"source_family_id": family, "record_count": family_records[family],
             "utf8_byte_count": count, "byte_share": count / total_bytes}
            for family, count in sorted(
                family_bytes.items(), key=lambda item: (-item[1], item[0])
            )
        ],
    }


def _sample_source_family_rows(
    rows, *, temperature: float = 1.0, max_repeat_factor: float = 1.5, seed: int = 17,
) -> tuple[list[dict], dict]:
    """Build a deterministic family-tempered whole-record sample from train rows.

    Family target byte budgets are proportional to original family bytes raised
    to temperature. Capped water filling redistributes budget when a family
    reaches max_repeat_factor. Whole source records are retained; a record can
    appear at most twice. This is exposure control, not semantic promotion.
    """
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or not 0.0 <= temperature <= 1.0):
        raise ValueError("source_family_temperature must be finite and in [0, 1]")
    if (isinstance(max_repeat_factor, bool)
            or not isinstance(max_repeat_factor, (int, float))
            or not math.isfinite(max_repeat_factor)
            or not 1.0 <= max_repeat_factor <= 2.0):
        raise ValueError("source_family_max_repeat_factor must be finite and in [1, 2]")
    if not rows:
        raise ValueError("source-family sampling requires non-empty train rows")

    grouped = defaultdict(list)
    row_bytes = {}
    for row in rows:
        family, text = row.get("source_family_id"), row.get("text")
        if not isinstance(family, str) or not family or not isinstance(text, str) or not text:
            raise ValueError("source-family sampling requires non-empty text and source_family_id")
        size = len(text.encode("utf-8"))
        if size < 1:
            raise ValueError("source-family sampling encountered an empty record")
        grouped[family].append(row)
        row_bytes[id(row)] = size

    family_bytes = {
        family: sum(row_bytes[id(row)] for row in family_rows)
        for family, family_rows in grouped.items()
    }
    total_bytes = sum(family_bytes.values())
    if temperature == 1.0:
        baseline_families = []
        for family in sorted(grouped):
            original_bytes = family_bytes[family]
            count = len(grouped[family])
            baseline_families.append({
                "source_family_id": family,
                "original_utf8_bytes": original_bytes,
                "target_utf8_bytes": original_bytes,
                "selected_utf8_bytes": original_bytes,
                "original_byte_share": original_bytes / total_bytes,
                "target_byte_share": original_bytes / total_bytes,
                "selected_byte_share": original_bytes / total_bytes,
                "original_records": count,
                "selected_records": count,
                "unique_selected_records": count,
                "repeated_record_count": 0,
                "max_record_repeats": 1,
                "repeat_factor": 1.0,
            })
        return list(rows), {
            "temperature": 1.0,
            "max_repeat_factor": float(max_repeat_factor),
            "max_record_repeats": 1,
            "original_utf8_bytes": total_bytes,
            "selected_utf8_bytes": total_bytes,
            "original_record_count": len(rows),
            "selected_record_count": len(rows),
            "source_family_count": len(grouped),
            "families": baseline_families,
        }
    weights = {family: family_bytes[family] ** float(temperature) for family in grouped}
    quotas = {}
    active = set(grouped)
    remaining = float(total_bytes)
    while active:
        weight_total = sum(weights[family] for family in active)
        capped = []
        for family in active:
            proposed = remaining * weights[family] / weight_total
            limit = family_bytes[family] * float(max_repeat_factor)
            if proposed > limit:
                quotas[family] = limit
                remaining -= limit
                capped.append(family)
        if not capped:
            for family in active:
                quotas[family] = remaining * weights[family] / weight_total
            break
        active.difference_update(capped)

    rng = random.Random(seed)
    selected_by_family = {}
    family_reports = []
    for family in sorted(grouped):
        original_rows = list(grouped[family])
        candidates = list(original_rows)
        rng.shuffle(candidates)
        original_bytes = family_bytes[family]
        target_bytes = quotas[family]
        chosen = []
        selected_bytes = 0
        if target_bytes <= original_bytes:
            # Down-sample complete records, preserving at least one witness.
            for row in candidates:
                if not chosen or selected_bytes < target_bytes:
                    chosen.append(row)
                    selected_bytes += row_bytes[id(row)]
                else:
                    break
        else:
            # Keep every original once; add at most one copy of each record.
            chosen.extend(original_rows)
            selected_bytes = original_bytes
            family_cap = original_bytes * float(max_repeat_factor)
            for row in candidates:
                size = row_bytes[id(row)]
                if selected_bytes >= target_bytes:
                    break
                if selected_bytes + size <= family_cap:
                    chosen.append(row)
                    selected_bytes += size
        if not chosen:
            raise RuntimeError(f"source-family sampler removed every row from {family}")
        repeat_counts = Counter(id(row) for row in chosen)
        if max(repeat_counts.values(), default=0) > 2:
            raise RuntimeError("source-family sampler repeated a source record more than twice")
        selected_by_family[family] = chosen
        family_reports.append({
            "source_family_id": family,
            "original_utf8_bytes": original_bytes,
            "target_utf8_bytes": round(target_bytes),
            "selected_utf8_bytes": selected_bytes,
            "original_byte_share": original_bytes / total_bytes,
            "target_byte_share": target_bytes / total_bytes,
            "original_records": len(original_rows),
            "selected_records": len(chosen),
            "unique_selected_records": len(repeat_counts),
            "repeated_record_count": len(chosen) - len(repeat_counts),
            "max_record_repeats": max(repeat_counts.values(), default=0),
            "repeat_factor": selected_bytes / original_bytes,
        })

    selected = [row for family in sorted(selected_by_family) for row in selected_by_family[family]]
    rng.shuffle(selected)
    selected_bytes_total = sum(row_bytes[id(row)] for row in selected)
    for item in family_reports:
        item["selected_byte_share"] = (
            item["selected_utf8_bytes"] / selected_bytes_total if selected_bytes_total else 0.0
        )
    report = {
        "temperature": float(temperature),
        "max_repeat_factor": float(max_repeat_factor),
        "max_record_repeats": 2,
        "original_utf8_bytes": total_bytes,
        "selected_utf8_bytes": selected_bytes_total,
        "original_record_count": len(rows),
        "selected_record_count": len(selected),
        "source_family_count": len(grouped),
        "families": family_reports,
    }
    return selected, report


def train_from_source_text_seed(*, corpus_dir, checkpoint_path, report_path,
        license_cohort="CC0-1.0", train_work=None,
        dimension=64, layers=1, slots=8, max_seq_len=256, batch_size=8,
        epochs=1, learning_rate=2e-4, weight_decay=0.01, seed=17,
        max_train_records=0, max_dev_records=0,
        mask_cross_document_parallel_spans=True, parallel_span_weight=0.25,
        source_family_temperature=1.0, source_family_max_repeat_factor=1.5):
    if min(dimension, layers, slots, batch_size, epochs) < 1 or max_seq_len < 2:
        raise ValueError("invalid model dimensions or training settings")
    if learning_rate <= 0 or weight_decay < 0:
        raise ValueError("invalid optimizer settings")
    if type(mask_cross_document_parallel_spans) is not bool:
        raise ValueError("mask_cross_document_parallel_spans must be a boolean")
    if isinstance(parallel_span_weight, bool) or not isinstance(parallel_span_weight, (int, float)) or not math.isfinite(parallel_span_weight) or parallel_span_weight < 0:
        raise ValueError("parallel_span_weight must be finite and non-negative")
    if (isinstance(source_family_temperature, bool)
            or not isinstance(source_family_temperature, (int, float))
            or not math.isfinite(source_family_temperature)
            or not 0.0 <= source_family_temperature <= 1.0):
        raise ValueError("source_family_temperature must be finite and in [0, 1]")
    if (isinstance(source_family_max_repeat_factor, bool)
            or not isinstance(source_family_max_repeat_factor, (int, float))
            or not math.isfinite(source_family_max_repeat_factor)
            or not 1.0 <= source_family_max_repeat_factor <= 2.0):
        raise ValueError("source_family_max_repeat_factor must be finite and in [1, 2]")
    if Path(checkpoint_path).resolve() == Path(report_path).resolve():
        raise ValueError("checkpoint and report paths must differ")
    snapshot, train, dev = load_source_text_seed(corpus_dir, license_cohort=license_cohort)
    if train_work is not None:
        train = [row for row in train if row.get("work_id") == train_work]
    if max_train_records > 0:
        train = train[:max_train_records]
    if max_dev_records > 0:
        dev = dev[:max_dev_records]
    if not train or not dev:
        raise ValueError("source-text train and dev splits must both be non-empty")
    torch.manual_seed(seed)
    random.seed(seed)
    model = NativeClassiangLanguageModel(NativeLanguageConfig(
        d_model=dimension, n_layers=layers, num_classiang_slots=slots,
        max_seq_len=max_seq_len))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  weight_decay=weight_decay)
    epoch_metrics = []
    family_sampling_epochs = []
    for epoch in range(epochs):
        epoch_rows, family_sampling = _sample_source_family_rows(
            train,
            temperature=source_family_temperature,
            max_repeat_factor=source_family_max_repeat_factor,
            seed=seed + epoch,
        )
        family_sampling_epochs.append(family_sampling)
        model.train()
        metrics = _run_stateful_stream_epoch(
            model, epoch_rows, max_seq_len=max_seq_len, batch_size=batch_size,
            seed=seed, epoch=epoch, shuffle=True, optimizer=optimizer,
            mask_cross_document_parallel_spans=mask_cross_document_parallel_spans,
            parallel_span_weight=parallel_span_weight,
        )
        epoch_metrics.append({
            "epoch": epoch + 1,
            "train_records_sampled": len(epoch_rows),
            "source_family_sampling": family_sampling,
            "train_cross_entropy": metrics["mean_next_byte_cross_entropy"],
            "train_target_bytes": metrics["target_byte_count"],
            "train_windows": metrics["window_count"],
            "stream_chunk_count": metrics["stream_chunk_count"],
            "stream_lane_tokens": metrics["stream_lane_tokens"],
            "stream_final_position_offset": metrics["stream_final_position_offset"],
            "train_objective": (
                f"next_byte_ce+{parallel_span_weight:g}*parallel_span_ce"
                + ("+within_document_eos_mask" if mask_cross_document_parallel_spans else "")
            ),
            "train_parallel_span_cross_entropy": metrics["mean_parallel_span_cross_entropy"],
            "train_parallel_span_top1_accuracy": metrics["parallel_span_top1_accuracy"],
            "parallel_target_count": metrics["parallel_target_count"],
        })
    validation = _evaluate(
        model, dev, max_seq_len=max_seq_len, batch_size=batch_size,
        mask_cross_document_parallel_spans=mask_cross_document_parallel_spans,
    )
    save_native_language_checkpoint(model, checkpoint_path)
    admission_metadata = snapshot["manifest"].get("unsupervised_pretraining_admission", {})
    report = {
        "format": "zhouyi-ai.native-classiang-source-text-pretraining-report",
        "schema_version": 1, "model_type": model.model_type,
        "architecture": model.architecture, "parameter_count": model.parameter_count(),
        "seed": seed, "config": {"dimension": dimension, "layers": layers, "slots": slots,
        "max_seq_len_bytes": max_seq_len, "batch_size": batch_size, "epochs": epochs,
        "parallel_prediction_horizon": model.config.parallel_prediction_horizon,
        "parallel_span_cross_document_masking": mask_cross_document_parallel_spans,
        "parallel_span_boundary_policy": (
            "within_document_only" if mask_cross_document_parallel_spans
            else "packed_stream_baseline"
        ),
        "learning_rate": learning_rate, "weight_decay": weight_decay,
        "parallel_span_loss_weight": parallel_span_weight,
        "source_family_temperature": source_family_temperature,
        "source_family_max_repeat_factor": source_family_max_repeat_factor,
        "stateful_stream_training": True, "truncated_bptt_chunk_bytes": max_seq_len,
        "training_objective": (
            f"next_byte_ce+{parallel_span_weight:g}*parallel_span_ce"
            + ("+within_document_eos_mask" if mask_cross_document_parallel_spans else "")
        )},
        "corpus_manifest_sha256": snapshot["manifest_sha256"],
        "source_seed_manifest_sha256": admission_metadata.get("source_seed_manifest_sha256", snapshot["manifest_sha256"]),
        "pretraining_admission_policy_id": admission_metadata.get("policy_id"),
        "pretraining_admission_ledger_sha256": admission_metadata.get("admission_ledger_sha256"),
        "seed_manifest_upstream_commit": snapshot["manifest"].get("upstream_commit"),
        "license_cohort": snapshot["license"],
        "source_repository": snapshot.get("source_repository"),
        "source_commit": snapshot.get("source_commit"),
        "attribution_required": snapshot["attribution_required"],
        "share_alike_required": snapshot["share_alike_required"],
        "unsupervised_pretraining_admission": {
            "policy": admission_metadata.get("policy", "explicit_per_record_permission_and_review_reference"),
            "policy_id": admission_metadata.get("policy_id"),
            "source_seed_manifest_sha256": admission_metadata.get("source_seed_manifest_sha256", snapshot["manifest_sha256"]),
            "admission_ledger_sha256": admission_metadata.get("admission_ledger_sha256"),
            "locked_test_opened": False,
            "train_rows_admitted": len(train),
            "dev_rows_admitted": len(dev),
            "review_references": sorted({
                row["unsupervised_pretraining_review_id"] for row in train + dev
            }),
        },
        "train_records": len(train), "dev_records": len(dev), "train_work_filter": train_work,
        "source_distribution": {"train": _source_distribution(train), "dev": _source_distribution(dev)},
        "source_family_sampling": {
            "method": "per-epoch UTF-8 byte quotas proportional to family_bytes ** temperature, capped whole-record resampling",
            "temperature": source_family_temperature,
            "max_repeat_factor": source_family_max_repeat_factor,
            "max_record_repeats": 2,
            "per_epoch": family_sampling_epochs,
            "claim_boundary": "Family exposure control only; this does not establish semantic quality or promote underrepresented works to Gold.",
        },
        "train_source_families": sorted({r["source_family_id"] for r in train}),
        "dev_source_families": sorted({r["source_family_id"] for r in dev}),
        "epoch_metrics": epoch_metrics, "validation_metrics": validation,
        "checkpoint_sha256": _sha_file(Path(checkpoint_path)),
        "locked_test_loaded": False, "cc_by_sa_cohort_loaded": snapshot["license"] == "CC-BY-SA-4.0",
        "semantic_gold_used": False, "m19_review_required": False,
        "claim_boundary": (f"Unsupervised byte-LM pretraining on a pinned, declared {snapshot['license']} source-text cohort; not semantic Gold, source authentication, or proof of CPG-EI reasoning capability."),
    }
    target = Path(report_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                      encoding="utf-8")
    return report

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus-dir", required=True)
    p.add_argument("--license-cohort", choices=("CC0-1.0", "CC-BY-SA-4.0"), default="CC0-1.0")
    p.add_argument("--train-work", default=None, help="optionally train only records from this work_id")
    p.add_argument("--checkpoint", default="artifacts/classiang-source-text-pretrain.pt")
    p.add_argument("--report", default="artifacts/classiang-source-text-pretrain-report.json")
    p.add_argument("--dimension", type=int, default=64)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--slots", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--parallel-span-weight", type=float, default=0.25)
    p.add_argument("--source-family-temperature", type=float, default=1.0,
                   help="family-byte sampling exponent in [0, 1]; 1.0 preserves the original mixture")
    p.add_argument("--source-family-max-repeat-factor", type=float, default=1.5,
                   help="maximum selected bytes per family divided by original bytes (1-2)")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--max-train-records", type=int, default=0)
    p.add_argument("--max-dev-records", type=int, default=0)
    p.add_argument(
        "--mask-cross-document-parallel-spans",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="exclude parallel-span targets that cross an EOS document boundary (default: enabled)",
    )
    a = p.parse_args(argv)
    report = train_from_source_text_seed(corpus_dir=a.corpus_dir, license_cohort=a.license_cohort, train_work=a.train_work,
        checkpoint_path=a.checkpoint, report_path=a.report, dimension=a.dimension,
        layers=a.layers, slots=a.slots, max_seq_len=a.max_seq_len,
        batch_size=a.batch_size, epochs=a.epochs, learning_rate=a.learning_rate,
        weight_decay=a.weight_decay, parallel_span_weight=a.parallel_span_weight, seed=a.seed,
        max_train_records=a.max_train_records, max_dev_records=a.max_dev_records,
        mask_cross_document_parallel_spans=a.mask_cross_document_parallel_spans,
        source_family_temperature=a.source_family_temperature,
        source_family_max_repeat_factor=a.source_family_max_repeat_factor)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
