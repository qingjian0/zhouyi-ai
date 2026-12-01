# M67 first-tranche page transcription tasks v1

Status: page-image derivatives for digital pages 9/10 are acquired and SHA-256 verified; **no transcription has been produced**.

## Selection

The first bounded tranche is digital DJVU pages 9 and 10 of:

- Underlying exemplar as catalogued: Shanghai Hanfenlou-held Song-printed 《周易》.
- Reproduction: 《四部丛刊初编》 facsimile (1922 reprint metadata is recorded in the source audit).
- Digital witness: `Sibu_Congkan0001-王弼-周易-2-1.djvu`, 146 pages, 2,591 × 4,217 px, 14,929,631 bytes, SHA-1 `fc08090cca7b480ca657a82c6697ce7cd1f055f0`.
- Wikimedia Commons file metadata marks the mechanical scan PD-scan / Public Domain Mark 1.0. This is a scan-object statement only.

The source page-number suffixes are digital page identifiers, not original printed folio numbers. Original leaf/juan locators and exact column boundaries remain to be mapped against the image.

## Remote page-image access check (2026-11-30)

The 1920px Wikimedia page-image derivatives for DJVU pages 9 and 10 were opened through their Wikisource page-image links and visually inspected at a preliminary layout level. Both image URLs are reachable and render the corresponding page images.

The two page-image derivatives were subsequently downloaded from the retained GitHub Actions artifact and their SHA-256 values independently recomputed. The JPEG files are not committed as binary Git objects; the repository pins their URLs, byte sizes, hashes and artifact provenance in the acquisition manifest and task manifest. No original printed folio number, zero-based DJVU page-index mapping, column-region polygon, or character-by-character diplomatic transcription has been completed.

## Separate layer tasks

The machine-readable manifest `data/m67/zhouyi_sibu_congkan_page_tasks_v1.json` contains four tasks:

| Digital page | Layer | Work |
|---|---|---|
| 9 | Received base-text candidate | AI transcription workflow must identify exact columns and produce a diplomatic draft |
| 9 | Wang Bi commentary | Keep bracketed commentary separate from received 《文言》 |
| 10 | Received base-text candidate | AI transcription workflow must map exact continuation/column boundary |
| 10 | Wang Bi commentary | Keep explanatory text separate from received text |

Page 9 is especially important because the source audit identifies Wang Bi's commentarial passage beginning with the proposition that 易者象也. Do not conflate it with the separate received 《系辞下》 sentence or treat it as pre-Qin base text. The exact text itself is intentionally **not copied** into this task manifest.

## Data and rights guardrails

- No Wikisource CC BY-SA page transcription is copied into the project.
- No OCR is required or imported.
- Scan images are optional AI-review witnesses for character-level verification, never training inputs.
- The scan's PD-scan/PDM metadata does not clear rights in a separately created or transcribed text object.
- The project-owned UTF-8 transcription and its own training-use rights must be reviewed separately.
- Every task currently has null transcription/hash, no M1 document or EvidenceRefs, no M2 spans, no reviewer/adjudicator identities, `source_status=unverified_transcription`, `gold_admitted=false`, and `training_eligible=false`.

## Handoff to existing pipeline

Once a project-owned diplomatic UTF-8 draft exists and its edition/leaf/column/layer boundary is recorded:

1. Run two distinct blind AI transcription reviewers against the page witness; a separate AI adjudicator resolves disagreements, while unreadable characters remain unresolved.
2. Preserve reviewer disagreements and adjudicator rationale; provider-reported IDs are audit metadata, not cryptographic proof of independent execution.
3. Assess rights for the exact transcription object and intended use.
4. Ingest immutable UTF-8 bytes through the existing M1 store.
5. Create M2 byte-exact GoldUnitEvidenceSpan records and verify the immutable M1 spans.
6. Reuse M19 adjudication and M62 admission; split by source family/document lineage only after all gates pass.

This manifest is a task selector and provenance scaffold, not an alternative M19 or Gold store. Tests enforce that it cannot silently become Gold or training data.


## AI review-mode decision (2026-12-01)

Content and character-level transcription review use two distinct blind AI reviewers plus a separate AI adjudicator. The page image may be supplied only as an optional verification witness for that review; it is never a training input. Record model/provider and invocation provenance, prompt/input/output digests, timestamps and unresolved glyphs. AI review does not authenticate the witness or grant transcription/training rights. Rights authorization remains under the existing authorized rights process.


## Current execution blocker

The existing M19 executor is text-only and cannot send these page images to reviewers. DeepSeek documents image input for deepseek-flash, but the current second primary model deepseek-v4-pro is not documented as vision-capable. The two-distinct-AI-reviewer gate therefore remains blocked pending a tested image-input adapter and a second distinct vision-capable provider/model. No paid M67 review calls have been made.


## Verified page-image acquisition (2026-12-01)

The retained acquisition artifact from workflow run 46525623239 (artifact ID 15430260786; ZIP SHA-256 8cc7b9c245dcbd76110317a214979adb445f0fd9f0392b478f9c433f84e79ac4) was downloaded and re-hashed. Page 9 is 1,054,342 bytes with SHA-256 81971df166ab20ae54fabde0f40e0403b5b36ea72f7697a201607932bbba905c. Page 10 is 1,043,948 bytes with SHA-256 69f7ea672af9d46aedb027cbe50f6e0f17fd212db48873f076346e1794d8891b. The exact hashes are pinned in data/m67/scan_page_acquisition_manifest_v1.json and the four page/layer tasks.


## Reproducible acquisition utility

The repository now includes prototype/m67_scan_acquisition.py and tests/test_m67_scan_acquisition.py. The utility is restricted to the registered DJVU pages 9 and 10, validates JPEG responses and size bounds, records SHA-256 digests, and writes a separate run manifest by default. It refuses to overwrite the pinned scan_page_acquisition_manifest_v1.json. It performs no OCR, transcription, M1/M2 ingestion, review, rights clearance or Gold admission.
