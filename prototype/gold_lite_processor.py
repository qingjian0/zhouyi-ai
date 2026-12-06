"""One-pass AI preparation of classical text for ordinary pretraining.

The original source text is immutable. AI output is a separate training-text
view; uncertain readings are noted rather than silently invented.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Protocol


SYSTEM_PROMPT = """你是古籍文本整理助手。对输入的多条古籍原文一次性批量整理。
要求：
1. 保留原文含义、顺序、章节结构和古汉字；只修复明确的格式噪声和明显转录/OCR错误。
2. 不得根据常识补写缺文，不得把推测异文当成定本。
3. 疑难字、异文、争议句无法确定时，training_text 中保留原样，并在 notes 简短说明。
4. 不添加原文没有的注释、译文、现代解释或标题。
5. 完全重复的句段可在 training_text 中去除，但不得删除有意义的复现、章句或原文中的重复修辞。
6. 逐条返回输入的 id，且不得遗漏、增加或重复。
只输出 JSON 对象：{"records":[{"id":"...","training_text":"...","notes":[]}]}
notes 必须是字符串数组。"""


class BatchProvider(Protocol):
    def complete(self, *, payload: dict[str, Any]) -> dict[str, Any]: ...


class OpenAICompatibleProvider:
    def __init__(self, *, api_key: str, model: str, base_url: str, timeout: float = 180.0):
        if not api_key.strip() or not model.strip():
            raise ValueError("API key and model must be configured")
        if not base_url.startswith("https://"):
            raise ValueError("base URL must use HTTPS")
        self.api_key, self.model = api_key, model
        self.base_url, self.timeout = base_url.rstrip("/"), timeout

    @classmethod
    def from_environment(cls) -> "OpenAICompatibleProvider":
        key = os.environ.get("GOLD_LITE_API_KEY") or os.environ.get("OPENAI_API_KEY")
        model = os.environ.get("GOLD_LITE_MODEL")
        base = os.environ.get("GOLD_LITE_BASE_URL", "https://api.openai.com/v1")
        if not key:
            raise ValueError("Set GOLD_LITE_API_KEY or OPENAI_API_KEY outside the repository")
        if not model:
            raise ValueError("Set GOLD_LITE_MODEL outside the repository")
        return cls(api_key=key, model=model, base_url=base)

    def complete(self, *, payload: dict[str, Any]) -> dict[str, Any]:
        body = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        }
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": "Bearer " + self.api_key,
                     "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                envelope = json.loads(response.read().decode("utf-8"))
            content = envelope["choices"][0]["message"]["content"]
            result = json.loads(content)
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError,
                UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
            raise RuntimeError("Gold-Lite provider request/JSON response failed") from exc
        if not isinstance(result, dict):
            raise ValueError("AI response must be a JSON object")
        return result


def _load_records(path: Path, work: str, source: str) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        raise ValueError("input text is empty")
    records: list[dict[str, Any]] = []
    # JSONL is accepted when every non-empty line is a JSON object with text.
    lines = [line for line in raw.splitlines() if line.strip()]
    parsed: list[Any] = []
    is_jsonl = bool(lines)
    if is_jsonl:
        try:
            parsed = [json.loads(line) for line in lines]
            is_jsonl = all(isinstance(row, dict) and isinstance(row.get("text"), str)
                           for row in parsed)
        except json.JSONDecodeError:
            is_jsonl = False
    if is_jsonl:
        for index, row in enumerate(parsed):
            original = row["text"]
            if not original.strip():
                continue
            records.append({
                "id": str(row.get("id") or row.get("record_id") or index),
                "work": row.get("work") or work,
                "source": row.get("source") or source,
                "original_text": original,
                "source_metadata": {k: v for k, v in row.items()
                                    if k not in {"text", "id", "record_id", "work", "source"}},
            })
    else:
        # Paragraph-aware records; preserve paragraph boundaries in the original.
        for index, paragraph in enumerate(re.split(r"\n\s*\n", raw.strip())):
            if paragraph.strip():
                records.append({"id": str(index), "work": work, "source": source,
                                "original_text": paragraph, "source_metadata": {}})
    if not records:
        raise ValueError("no non-empty text records found")
    return records


def _chunks(records: list[dict[str, Any]], max_chars: int) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = 0
    for record in records:
        text_size = len(record["original_text"])
        if text_size > max_chars:
            raise ValueError(
                f"record {record['id']} exceeds --max-chars; split source at a paragraph boundary"
            )
        if current and size + text_size > max_chars:
            chunks.append(current)
            current, size = [], 0
        current.append(record)
        size += text_size
    if current:
        chunks.append(current)
    return chunks


def process_records(
    records: list[dict[str, Any]], provider: BatchProvider, *, max_chars: int = 12000,
) -> list[dict[str, Any]]:
    """One AI invocation per bounded batch; no review/adjudication round-trip."""
    completed: list[dict[str, Any]] = []
    for batch_number, batch in enumerate(_chunks(records, max_chars), start=1):
        response = provider.complete(payload={
            "batch": batch_number,
            "records": [{"id": row["id"], "original_text": row["original_text"]}
                        for row in batch],
        })
        output = response.get("records")
        if not isinstance(output, list):
            raise ValueError(f"batch {batch_number}: AI response records must be a list")
        by_id: dict[str, dict[str, Any]] = {}
        for item in output:
            if not isinstance(item, dict) or set(item) != {"id", "training_text", "notes"}:
                raise ValueError(f"batch {batch_number}: invalid AI record schema")
            item_id = item["id"]
            if not isinstance(item_id, str) or item_id in by_id:
                raise ValueError(f"batch {batch_number}: duplicate/invalid output id")
            if not isinstance(item["training_text"], str) or not item["training_text"].strip():
                raise ValueError(f"batch {batch_number}: training_text must be non-empty")
            if (not isinstance(item["notes"], list)
                    or any(not isinstance(note, str) for note in item["notes"])):
                raise ValueError(f"batch {batch_number}: notes must be strings")
            by_id[item_id] = item
        expected = {row["id"] for row in batch}
        if set(by_id) != expected:
            raise ValueError(f"batch {batch_number}: AI omitted or added record IDs")
        for row in batch:
            item = by_id[row["id"]]
            completed.append({
                **row,
                "training_text": item["training_text"],
                "notes": item["notes"],
                "original_sha256": hashlib.sha256(
                    row["original_text"].encode("utf-8")).hexdigest(),
                "training_sha256": hashlib.sha256(
                    item["training_text"].encode("utf-8")).hexdigest(),
                "processing": "gold-lite-one-pass-ai",
            })
    return completed


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="UTF-8 text or JSONL source")
    parser.add_argument("--work", required=True, help="classical work title")
    parser.add_argument("--source", required=True, help="source URL or source identifier")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-chars", type=int, default=12000,
                        help="maximum original characters per AI request")
    args = parser.parse_args(argv)
    if not 256 <= args.max_chars <= 50000:
        parser.error("--max-chars must be between 256 and 50000")
    output_jsonl = args.output_dir / "gold_lite_records.jsonl"
    output_text = args.output_dir / "training.txt"
    if output_jsonl.exists() or output_text.exists():
        parser.error("output already exists; choose a new output directory to preserve prior results")
    records = _load_records(args.input, args.work, args.source)
    provider = OpenAICompatibleProvider.from_environment()
    result = process_records(records, provider, max_chars=args.max_chars)
    jsonl = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in result)
    training = "\n\n".join(row["training_text"] for row in result) + "\n"
    _atomic_write(output_jsonl, jsonl)
    _atomic_write(output_text, training)
    print(json.dumps({
        "status": "completed",
        "work": args.work,
        "records": len(result),
        "ai_batches": len(_chunks(records, args.max_chars)),
        "output_jsonl": str(output_jsonl),
        "output_text": str(output_text),
        "original_text_preserved": True,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
