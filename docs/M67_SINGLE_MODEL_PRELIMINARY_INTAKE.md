# M67 single-model preliminary intake (non-Gold)

This intake preserves an interactive GPT-6 draft without impersonating the existing provider-backed M67 workflow.

## Guarantees

- Binds every record to an existing page/layer task and its pinned page-image SHA-256, size, and local filename.
- Before writing, verifies the actual local scan file's byte length and SHA-256 against the pinned manifest. The filename must be a basename inside the supplied scan directory.
- Records the model as one interactive ChatGPT GPT-6 session; it has no provider invocation ID and makes no independence claim.
- Hashes the UTF-8 draft and the complete canonical record.
- Revalidates unresolved-glyph structure on both creation and validation; every `□` maps to exactly one unresolved record with a location and reason.
- Revalidates fixed source/rights statuses and downstream booleans. The path cannot mark source verification, transcription rights, M1/M2 ingestion, Gold admission, or training eligibility.

## Use

Prepare an input JSON object containing `task_id`, `transcription_utf8`, `unresolved`, `notes`, and `session_disclosure`. Place the exact pinned scan derivatives in a directory, then run:

```bash
python -m prototype.m67_interactive_intake \
  --manifest data/m67/zhouyi_sibu_congkan_page_tasks_v1.json \
  --scan-dir /path/to/exact-m67-scan-pages \
  --input /path/to/draft.json \
  --output /path/to/m67-preliminary.jsonl
```

The tool validates the task, verifies the local image bytes, and writes one append-only JSONL record. It does not call any model API, OCR engine, M1/M2 store, rights service, M62 admission, or training pipeline.

## Relationship to the certified workflow

This is a staging lane only. The certified M67 workflow still requires two distinct blind reviewer provider/model identities and a separate adjudicator, plus transcription-object rights review and the existing M1/M2/M62 gates. A preliminary record cannot be promoted by editing its status field; it must be independently re-reviewed through the certified pipeline.