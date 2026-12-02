# Classical Gold: text-first data contract v1

Status: normative Stage B data policy. Text is the model-facing corpus; page images are optional provenance witnesses for character-level AI verification; they may be supplied to AI reviewers solely to compare a project transcription with a pinned witness, but are never training inputs.

## 1. Decision

The canonical training and evaluation payload is UTF-8 source text plus structured annotations. Do not convert whole books to images, train the model on page images, or make image/OCR processing a prerequisite for corpus ingestion.

A scan, facsimile page, or manuscript image may be retained as an optional witness for AI-assisted character verification, resolving disputed glyphs, checking transcription fidelity, or confirming layout and textual layers. It is an evidence-archive object and may be used only for review, not as the primary training carrier.

Text-first does not mean provenance-free: a text fragment is not Gold merely because it is readable or has a URL.

Implementation boundary: this contract makes verified text the canonical corpus payload; it does not claim that the current native structural encoder already consumes arbitrary prose. The current Stage E structural core operates on typed SymbolGraph/relations. A from-scratch native language branch and explicit text/structure alignment are still required before claiming that Zhouyi-AI has trained a text-native language model. Until then, the text corpus is the authoritative source/evidence carrier, while current structural experiments consume reviewed structured representations derived from it.

## 2. Three-layer record model

### SourceText

The immutable source-text object contains the actual historical text supplied to training/evaluation:

- stable `source_text_id` and version;
- exact work/title and textual layer (base text, commentary, collation note, later gloss, etc.);
- period/attribution statement with uncertainty preserved;
- edition/witness identity and bibliographic provenance;
- chapter/juan/section locator;
- exact UTF-8 text bytes and content digest;
- transcription method/status, transcriber and review lineage;
- rights assessment for this specific text/transcription and permitted uses.

Keep the diplomatic transcription as the authoritative payload. Do not silently normalize variant characters, punctuation, paragraph boundaries, or textual layers. Any normalized/segmented derivative must have its own ID and version and a reversible mapping to the diplomatic source.

### Evidence

Evidence records prove where the SourceText came from and which exact source bytes support a claim:

- edition and witness chain (underlying exemplar, printed facsimile, digital file, and transcription are distinct objects);
- volume/juan/chapter and page/leaf/line locator where available;
- M1 immutable EvidenceRef to the ingested UTF-8 text;
- absolute UTF-8 byte offsets and SHA-256 for each supporting span;
- optional scan/manuscript image URI, page index, image digest and access metadata;
- verification status and verifier provenance.

The existing M2 `EvidenceRef` and `GoldUnitEvidenceSpan` contract uses byte offsets. This is intentional: byte spans are unambiguous against immutable UTF-8 source bytes. Character offsets may be stored as a convenience, but must never replace byte offsets as the integrity anchor.

A scan locator is optional when a source can be authenticated through another sufficiently reliable edition/transcription chain. When a scan exists, retain it as an optional AI verification witness. A vision-capable AI reviewer may inspect it solely to compare a project transcription; page images are never training inputs.

### GoldAnnotation

Gold annotations describe scholarly judgments over SourceText:

- stable annotation/claim ID and schema version;
- relation/claim type, subject, predicate, object and textual layer;
- positive, negative, counterexample or unresolved status;
- conditions, scope, context and counterevidence;
- one or more exact Evidence spans for every positive claim;
- independent AI reviewer identities, review decisions and final AI adjudication;
- split assignment and dataset version.

Preserve uncertainty and competing interpretations. Do not convert a textual observation into a modern causal law or computational fact without separate evidence. Distinguish the received base text from commentarial layers and later interpretations.

## 3. Admission path

`SourceText → source/edition verification → exact-span verification → independent annotation → adjudication → split-safe Gold manifest → training/evaluation`

Admission gates:

1. **Text identity:** exact work, edition/witness, textual layer and locator are recorded; uncertain dating/attribution stays uncertain.
2. **Text integrity:** the ingested UTF-8 bytes match the recorded digest; each cited span resolves against immutable M1 bytes. No OCR output is accepted as source text without two distinct AI transcription reviews and separate AI adjudication; unreadable characters remain unresolved.
3. **Rights:** rights are assessed separately for the underlying historical work, modern edition, digital transcription/database, and any scan. Public-domain status of an underlying work or scan is not automatically a license for a third-party transcription.
4. **Annotation:** positive claims have byte-exact spans; independent review and adjudication are recorded. Validation/test/OOD labels are adjudicated.
5. **Leakage control:** split by source document/lineage and source family before chunking or candidate expansion. Do not split adjacent chunks or annotations from one source across train and evaluation.
6. **Versioning:** corrections produce a new immutable dataset/annotation version and digest; do not rewrite historical results in place.

## 4. Reuse existing implementation

Do not create a second Gold framework. Reuse the existing project components:

- `prototype.streaming_evidence_ingest` and `prototype.evidence_ref_resolver`: immutable text ingestion and M1 byte resolution;
- `prototype.m2_extraction_dataset`: source-lineage/document split isolation and `GoldUnitEvidenceSpan` byte-span contract;
- `prototype.m2_gold_evidence_verifier`: verify full EvidenceRefs and exact span digests against M1 bytes;
- existing M2 adjudication/evaluation and M19/M1/M2 admission boundaries for their respective responsibilities.

These components establish engineering integrity, not historical truth by themselves. Independent AI review and adjudication are required; source authentication and rights authorization remain separate gates.

## 5. Historical-source policy

- Prioritize pre-Qing primary textual layers. Later commentaries and modern scholarship may fill explicitly marked gaps, never silently become primary evidence.
- Preserve edition and textual-layer distinctions. A Song exemplar, a 1922 facsimile, a 2017 scan, and a modern digital transcription are separate provenance objects.
- Do not use a later commentary as evidence for an earlier base-text claim unless the claim is explicitly about the commentary itself.
- A candidate catalogue entry, short quotation, search-result transcription, scan spot-check, or synthetic example is not a Gold record.
- Keep source authenticity, transcription accuracy, rights clearance, and annotation correctness as separate statuses.

## 6. Current M67 example: strict status

The 四部丛刊本《周易》 source audit identifies an accessible scan witness for pages 9–10 with verified derivative-image hashes. It does not yet contain a project-owned diplomatic transcription, AI character-level review, exact M1 byte spans, independent annotations, or adjudication. Therefore it remains metadata-reviewed/candidate material and is **not** text-sampled or Gold-admissible.

For this source, the future model input is a project-produced and reviewed UTF-8 transcription with commentary/base-text layers separated. The DJVU/page images are retained only as optional AI verification witnesses and are never training inputs. The existing Wikisource transcription is not imported as training text merely because it is associated with a public-domain scan.

## 7. Non-goals

This policy does not claim that the current corpus contains real Gold, that all source rights are cleared, that all text has been transcribed, or that CPG-EI has demonstrated historical-text understanding. It changes the canonical data design; source-by-source acquisition, transcription, review, adjudication and scientific evaluation remain outstanding.


## AI transcription-review boundary

For scan-backed source tasks, two distinct blind AI reviewers may compare the project-owned UTF-8 transcription against an optional page witness, followed by a separate AI adjudicator. This is a review-only use of the image and does not make page images part of the training corpus. Unreadable glyphs remain unresolved. Provider-reported model identities and hashes are audit metadata, not cryptographic proof of independent execution. Source authentication and rights authorization remain separate gates.


## Execution efficiency: reuse-first and 1.5× stop-loss

The normative operational rule is [CLASSICAL_TEXT_FIRST_STOP_LOSS_POLICY_V1.md](CLASSICAL_TEXT_FIRST_STOP_LOSS_POLICY_V1.md). It requires reuse of existing Git-pinned UTF-8 texts, M1 EvidenceRefs, M2 spans, candidate annotations and review queues before any new acquisition or transcription. For comparable work at the same pipeline stage, a work batch is stopped immediately once its cumulative active processing time exceeds 1.5 times the arithmetic mean of previously completed comparable works. Completed artifacts are retained; the unfinished work is excluded from the mean and processing continues with the next work. The machine-readable ledger is [ops/classical-text-stop-loss-ledger-v1.json](../ops/classical-text-stop-loss-ledger-v1.json).

The repository currently has no comparable per-work active-time history. Do not invent a historical mean: the first completed comparable work establishes the initial baseline, and subsequent works are measured against the rolling arithmetic mean of prior completed comparable works.
