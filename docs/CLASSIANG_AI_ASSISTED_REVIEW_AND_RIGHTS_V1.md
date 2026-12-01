# Classiang AI-assisted classical review and source-rights due diligence v1

**Status:** AI due-diligence sidecars only. This does not replace M19/M1/M2/M62 or the G1/G2/G3 admission contract.

## Decision

Move repetitive discovery and checking to AI, but keep human attestation and legal permission separate. AI may validate spans, triage claims, propose decomposition, surface counterevidence, collect public license statements and prepare source-specific rights dossiers. AI cannot be a human reviewer, adjudicator, rightsholder or legal approver.

## First bounded result

- `data/classical_ai_claim_integrity_audit_v1.json`: 141/141 candidate records joined to their source record; exact quote/code-point span 141/141; UTF-8 byte offsets 141/141.
- Existing M19 membership: 45 candidates are in the immutable 16-work queue; 96 are explicitly outside it. No extra M19 IDs were invented.
- `data/laozi_ai_second_pass_review_v1.json`: second AI critique of 15 Laozi candidates. It recommends decomposing compound relations, holding the punctuation-dependent passage, and retaining bounded claims with counterevidence.
- `data/classical_source_rights_ai_dossier_v1.json`: AI-collected public license evidence and risks by exact source group.

This is internal span alignment and AI semantic triage, not proof that the cleaned upstream text is a diplomatic transcription or that the printed edition is authenticated. All 15 Laozi candidates remain pending human review; all sources remain without approved training receipts.

## AI may perform automatically

1. Check candidate quote offsets against pinned source-record text and report deterministic mismatches.
2. Join source-record IDs to immutable M1/M19 inventories without guessing missing matches.
3. Identify unverified edition, witness, page/leaf, column and textual-layer fields.
4. Separate base text, commentary, editorial additions, variant witnesses and later scholarship.
5. Critique claim scope, propose splitting compound assertions and preserve counterevidence.
6. Search official repositories and license pages; record pinned commit, exact URL, access date, attribution, ShareAlike/NC/ND conditions and missing evidence.
7. Build a complete review packet, with proposed issue, source snapshot, text/context, AI caveats and rights evidence.

## AI must not do

- Invent a reviewer/adjudicator ID, report a human proofread that did not happen, or sign for a rightsholder.
- Set `annotation_status=human_reviewed`, issue a rights receipt, assign a split, or set `gold_admitted=true`.
- Infer training permission from ancient age, public accessibility, a scan-object rights mark or a license name detached from the exact object.
- Treat two packages of the same upstream master as independent witnesses.
- Promote AI-generated positives or negatives directly into Gold.

## Existing human gates remain

- **G1:** one named human annotation reviewer, plus a named rights reviewer and an exact purpose/split-scoped approved receipt. Exploratory training only.
- **G2:** two distinct human annotation reviewers, separate adjudicator and full-context review; rights review also uses two reviewers plus a separate adjudicator.
- **G3:** G2 plus actual source-witness/edition verification. An all-G3 locked-test set is required for benchmark claims.

The AI packet may prefill links and issues, but a real person must independently inspect the material and submit their own decision through the existing M19/rights workflow.

## Rights due-diligence summary

- **ECT-KRP:** the upstream repository declares CC BY-SA 4.0. The deed allows sharing/adaptation, including commercial use, subject to attribution and ShareAlike. The applicability of the license to exact data extraction, AI training and outputs requires a human fact- and jurisdiction-specific decision. Preserve the pinned source commit and attribution.
- **TLS:** the TLS repository declares CC BY 4.0 for its XML/text layer. This is a separate TEI/composite layer; it does not clear rights in every underlying manuscript or facsimile.
- **M67 Commons scan:** the Commons page marks the mechanical scan PD-scan/PDM. This is scan-object metadata, not a blanket license for a project transcription, modern edition, OCR or database.
- **Wikisource transcription:** project policy explicitly prohibits copying the platform transcription into training text. Use the image as an optional witness and produce a project-owned transcript.
- **ctext.org:** exact terms for the relevant text/database objects have not been verified. Hold.
- **Mawangdui/Guodian:** no object-specific rights package for facsimiles, images, transcriptions and database layers was verified. Hold and keep manuscript witnesses separate.

Creative Commons public deeds are summaries, not legal advice or warranties. Creative Commons itself notes that AI-training copyright questions are fact- and jurisdiction-dependent. This dossier records evidence; it does not decide the legal outcome.

## Data contract

Keep these states distinct:
- `ai_semantic_assessment`: AI-only triage.
- `m19_human_review_status`: remains pending until a named human submits a review.
- `rights_decision_status`: remains pending/hold until an authorized person decides.
- `rights_receipt_id`: null until an actual approved receipt is issued by the existing schema.
- `gold_admitted` and `training_eligible`: remain false until existing gates pass.

Tests recalculate all 141 quote ranges and reject silent upgrades from AI analysis to human approval.

## Official evidence references

- [ECT-KRP upstream and license statement](https://github.com/direct-phonology/ect-krp)
- [Pinned ECT-KRP source snapshot](https://github.com/direct-phonology/ect-krp/tree/b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f)
- [CC BY-SA 4.0 deed](https://creativecommons.org/licenses/by-sa/4.0/)
- [TLS text repository](https://github.com/tls-kr/tls-texts)
- [CC BY 4.0 deed](https://creativecommons.org/licenses/by/4.0/)
- [M67 Commons scan object](https://commons.wikimedia.org/wiki/File:Sibu_Congkan0001-%E7%8E%8B%E5%BC%BC-%E5%91%A8%E6%98%93-2-1.djvu)
- [Creative Commons AI licensing guidance](https://creativecommons.org/cc-license-guidance/)

No reference in this list alone creates a human source review or an approved source-specific training-rights receipt.
