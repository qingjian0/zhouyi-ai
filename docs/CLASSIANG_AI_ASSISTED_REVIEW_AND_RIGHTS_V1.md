# Classiang AI content review and source-rights authorization v1
> **Current policy update (2026-12-03):** Source-use authorization is now AI-delegated under the project owner's authority. This v1 document remains historical for its original wording; apply [AI Rights Authorization v2](CLASSIANG_AI_RIGHTS_AUTHORIZATION_V2.md) wherever it describes human rights reviewers or prohibits AI-issued internal authorization.


**Status:** AI content-review contracts are implemented in the M19 state machine and file-based Gold manifest schema v5. AI source-rights investigation remains a due-diligence aid only. Rights authorization remains the existing separate human-authorized process.

## Decision

AI replaces mandatory human content/semantic annotation and adjudication. The original G1/G2/G3 content-review cardinality is retained as AI roles: G1 has one AI reviewer; G2/G3 have two blind AI reviews plus a separate AI adjudicator. The adjudicator sees both primary results and uses a separate invocation.

This change does **not** replace source authentication, source/witness verification, or legal/rightsholder authorization. AI can collect and analyze public evidence, but it cannot grant third-party rights, issue a human rights receipt, or convert uncertainty into permission.

## Existing bounded evidence

- `data/classical_ai_claim_integrity_audit_v1.json`: 141/141 candidate records joined to their source record; exact quote/code-point span 141/141; UTF-8 byte offsets 141/141.
- Existing M19 membership: 45 candidates are in the immutable 16-work queue; 96 are explicitly outside it. No extra M19 IDs were invented.
- `data/laozi_ai_second_pass_review_v1.json`: second AI critique of 15 Laozi candidates. It recommends decomposing compound relations, holding the punctuation-dependent passage, and retaining bounded claims with counterevidence.
- `data/classical_source_rights_ai_dossier_v1.json`: AI-collected public license evidence and risks by exact source group.

These checks prove internal span alignment and candidate-to-queue membership only. They do not authenticate a printed edition, establish witness correspondence, or authorize training. The current 15 Laozi sidecar records remain pre-review candidates, not completed M19 review packets. Approved source-specific training rights receipts remain zero.

## AI review protocol

1. Bind each review to the exact source-object digest, group ID and examples. Recompute the input hash before admission.
2. Run primary reviews as separate invocations with prior reviewer outputs hidden.
3. Record provider, model ID/version, invocation ID, prompt hash, input hash, output hash and timestamp.
4. Validate each structured result's schema and recompute its output digest.
5. For G2/G3, pass both primary outputs to a distinct adjudication invocation and record the adjudicator's own prompt/input/output hashes and timestamp.
6. Preserve disagreement, counterevidence, scope conditions and abstentions. An abstention is a valid outcome, not an error to be forced into accept/reject.
7. Re-run deterministic text, source-span, rights, split and manifest checks before training.

The M19 packet state machine requires two distinct AI reviewer identities and invocations plus a separate AI adjudicator for native M19 Gold. It rejects human masquerading as an AI identity, reviewer-output exposure during primary review, duplicate invocation IDs, stale result digests, unverified source witnesses, and source-verifier overlap. This does not claim independent model-provider execution is cryptographically proven.

## AI may perform automatically

- Check candidate quote offsets against pinned source-record text and report deterministic mismatches.
- Join source-record IDs to immutable M1/M19 inventories without guessing missing matches.
- Identify unverified edition, witness, locator and textual-layer fields.
- Separate base text, commentary, editorial additions, variant witnesses and later scholarship.
- Critique claim scope, propose splitting compound assertions and preserve counterevidence.
- Search official repositories and license pages; record pinned commit, exact URL, attribution, license conditions and missing evidence.
- Prepare source-specific rights dossiers for an authorized rights decision-maker.

## AI must not do

- Invent source provenance, witness verification, a rightsholder identity, or a legal permission.
- Set a rights receipt to approved or impersonate a named rights reviewer/adjudicator.
- Infer training permission from ancient age, public accessibility, a scan-object rights mark or a license detached from the exact object.
- Treat two derivative packages of the same upstream master as independent witnesses.
- Promote candidate positives/negatives into Gold without passing the AI review state machine, exact evidence, source verification, rights authorization and split-isolation gates.
- Describe a model's self-reported invocation ID or hashes as cryptographic proof that a model actually ran.

## G1/G2/G3 and separate rights workflow

- **G1:** one AI content reviewer, exact source-byte verification, no content adjudicator; exploratory training only. A separate human rights reviewer must still issue the exact purpose/split-scoped receipt under the existing contract.
- **G2:** two blind AI content reviews, separate AI adjudicator and full-context review. Rights review remains two distinct human rights reviewers plus a separate rights adjudicator.
- **G3:** G2 plus source-witness/edition correspondence. An all-G3 locked-test set is still required for benchmark claims. Rights review remains unchanged.

For M19/M1/M2 native training, AI review and adjudication do not bypass M1 source verification, M2 byte-exact semantic spans, source-specific rights receipts, or M62 admission.

## Rights due-diligence summary

- **ECT-KRP:** the upstream repository declares CC BY-SA 4.0. Preserve the pinned source commit, attribution and ShareAlike conditions. The applicability to exact extraction, AI training and outputs remains a source-specific legal decision.
- **TLS:** the TLS repository declares CC BY 4.0 for its XML/text layer. This is a separate TEI/composite layer; it does not clear rights in every underlying manuscript or facsimile.
- **M67 Commons scan:** the Commons page marks the mechanical scan PD-scan/PDM. This scan-object status is not a blanket license for a separate transcription, modern edition or database. Image-based acquisition is no longer part of the active pipeline.
- **Wikisource transcription:** project policy explicitly excludes copying the platform transcription into training text.
- **ctext.org:** exact terms for the relevant text/database objects have not been verified. Hold.
- **Mawangdui/Guodian:** no object-specific rights package for transcriptions and database layers was verified. Hold and keep witnesses separate.

Creative Commons public deeds are summaries, not legal advice or warranties. This dossier records public evidence; it does not decide the legal outcome.

## Data contract

Keep these states distinct:

- `ai_content_review_status`: pending / reviewed / adjudicated;
- `source_verification_status`: pending / verified / hold;
- `rights_decision_status`: pending / approved / hold / revoked under the existing rights workflow;
- `rights_receipt_id`: null until an actual approved receipt is issued through that workflow;
- `gold_admitted` and `training_eligible`: false until all applicable gates pass.

The source-rights dossier is not a rights receipt. The 141 quote-range audit is not a Gold review. AI review approval alone does not grant training eligibility.

## Bounded M19 AI invocation executor (merged implementation)

The repository now has `prototype/m19_ai_review_executor.py`, a provider-neutral queue executor with a stdlib OpenAI-compatible chat-completions adapter.

For each queue row it performs exactly three separate HTTP requests:
1. Primary reviewer A receives the source candidate and M1 byte-reference allowlist.
2. Primary reviewer B uses a distinct provider/model identity, receives the same source-only payload, and does not receive reviewer A's result.
3. A separate adjudicator receives the source payload and both structured primary outputs.

Each returned packet records the provider-reported invocation ID/model, UTC review time, prompt/input/output SHA-256 digests, structured result, and final M19 packet digest. The executor validates that returned evidence references are in the queue row's M1 allowlist, and validates the completed packet through the canonical `assess_review_packet` state machine.

### Runtime configuration

The adapter reads configuration only from environment variables:
- `M19_AI_API_KEY` or `OPENAI_API_KEY` (shared fallback), or role-specific `M19_AI_REVIEWER_A_API_KEY`, `M19_AI_REVIEWER_B_API_KEY`, and `M19_AI_ADJUDICATOR_API_KEY`;
- **Required distinct primary models:** `M19_AI_REVIEWER_A_MODEL` and `M19_AI_REVIEWER_B_MODEL`. The executor rejects identical provider/model identities for the two primary reviewers.
- `M19_AI_ADJUDICATOR_MODEL` (required; may be a different model from the two reviewers);
- Optional role-specific `*_BASE_URL`, `*_PROVIDER`, and `*_TIMEOUT_SECONDS` variables; they fall back to the shared `M19_AI_BASE_URL`, `M19_AI_PROVIDER`, and `M19_AI_TIMEOUT_SECONDS` settings.
- Defaults remain `https://api.openai.com/v1`, provider `openai`, and timeout `120` seconds when the corresponding shared or role-specific value is omitted.

No API key is committed to Git, emitted in an output row, or included in exception diagnostics. The CLI requires an explicit `--limit` to bound API usage. It accepts one license cohort per input file and appends each completed JSONL row with flush/fsync. It also maintains `<output>.invocations.jsonl`, an append-only SHA-256-bound journal of each successful, schema-validated reviewer/adjudicator call. Each journal record is fsynced before the executor proceeds to the next role. `--resume` verifies the pinned manifest/task, invocation record, role-specific prompt/input and completed packet digests before reusing a call. For already completed output rows, it also reconstructs both primary annotations and the adjudication from their journaled model results and requires exact equality with the packet provenance and invocation sidecars; a packet and sidecar cannot be substituted independently of the call journal. This allows completed reviewer A/B calls to be reused after a later role fails while failing closed on output/journal disagreement.

The executor creates `<output>.lock` through exclusive file creation so two processes cannot run the same output concurrently. Locks are removed on normal exit and handled exceptions. Stale locks are never broken automatically: verify the owner process before manually removing the lock file.

This is crash-resumable successful-call checkpointing, **not exactly-once billing**. A provider may complete a request while the client loses the response, or the process may stop after the response arrives but before its checkpoint is durably fsynced. Such ambiguous outcomes may require repeating a call; only successfully journaled responses are guaranteed to be reused.

Example (use only after a provider key and model have been configured in the execution environment):

```bash
export M19_AI_API_KEY="..."
export M19_AI_REVIEWER_A_MODEL="reviewer-a-model"
export M19_AI_REVIEWER_B_MODEL="reviewer-b-model"
export M19_AI_ADJUDICATOR_MODEL="adjudicator-model"

python -m prototype.m19_ai_review_executor \
  --input .cache/upstream-classical-gold/m19_review_queue/cc0.jsonl \
  --manifest .cache/upstream-classical-gold/m19_review_queue/manifest.json \
  --output .cache/m19-ai-results/cc0.reviewed.jsonl \
  --limit 10

# Continue the same cohort output after verifying the prior rows:
python -m prototype.m19_ai_review_executor \
  --input .cache/upstream-classical-gold/m19_review_queue/cc0.jsonl \
  --manifest .cache/upstream-classical-gold/m19_review_queue/manifest.json \
  --output .cache/m19-ai-results/cc0.reviewed.jsonl \
  --limit 10 --resume
```

### Execution and admission boundary

- One task costs three provider invocations. A 756-task run would therefore require 2,268 calls; run explicit bounded batches and inspect cost, rate limits and failures before scaling. Successfully returned role outputs are checkpointed individually; ambiguous provider/network outcomes remain an at-least-once billing risk.
- Primary prompts are identical and contain no other review output; the two primary reviewers must resolve to distinct provider/model identities. The adjudication prompt is separate and receives both. Distinct provider response IDs are recorded, but they are not cryptographic proof of independent model execution.
- The executor rechecks queue-text SHA-256/UTF-8 length, M1 record byte range, and contiguous M1 chunk-reference coverage before calling the provider. It does not reopen the M1 SQLite database; M1 chunk resolution and cryptographic source-text validation remain the upstream queue builder's responsibility.
- M1 chunk references are byte locators only. They are not M2 semantic spans. The executor does not create M2 evidence, authenticate an edition/witness, populate source-verifier identities, issue rights receipts, or assign train/dev/locked-test splits.
- Source status is preserved exactly. For today's 756 `source_unverified` packets, completing all three AI calls still yields `source_unverified`, a non-Gold packet with no training eligibility until the independent source, M2, rights and M62 gates pass.
- The executor's automated tests use a fake provider; GitHub CI does not call a paid model endpoint. No provider secret is configured by this change, and no real M19 queue rows have been executed by the PR.

## Official evidence references

- [ECT-KRP upstream and license statement](https://github.com/direct-phonology/ect-krp)
- [Pinned ECT-KRP source snapshot](https://github.com/direct-phonology/ect-krp/tree/b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f)
- [CC BY-SA 4.0 deed](https://creativecommons.org/licenses/by-sa/4.0/)
- [TLS text repository](https://github.com/tls-kr/tls-texts)
- [CC BY 4.0 deed](https://creativecommons.org/licenses/by/4.0/)
- [Creative Commons AI licensing guidance](https://creativecommons.org/cc-license-guidance/)

No reference in this list alone authorizes training or creates a source-specific rights receipt.


## Character-level transcription review for scan-backed source tasks

For scan-backed, text-first source tasks such as M67, character-level transcription verification uses the same AI review contract: two distinct blind AI reviewers independently compare the project-owned UTF-8 transcription with the pinned optional page witness, followed by a separate AI adjudicator who receives both structured outputs. Record provider/model identity, invocation ID, prompt/input/output digests, timestamps, per-character disagreements, and unresolved glyphs. Do not infer an unreadable or damaged character from context; preserve it as unresolved with a precise locator. The AI review record is not human review and its provider-reported identity is not cryptographic proof of independent model execution.

This review-mode change does not alter the source-authentication or rights boundary. The page scan/facsimile/exemplar/transcription remain separate provenance objects; page images are optional verification witnesses and never training inputs. AI cannot authenticate an unverified witness, grant transcription or training rights, issue a rights receipt, or promote Gold. Rights authorization remains under the existing authorized rights process. M1 ingestion follows a completed, reviewable project transcription; M2 spans must then be verified against immutable M1 bytes before M62/Gold admission.


## M67 vision-review implementation gate

The current prototype/m19_ai_review_executor.py is text-only and does not construct image content blocks. It cannot compare a transcription against M67 page images. DeepSeek's official API documents image input for deepseek-flash; the currently used deepseek-v4-pro reviewer is not documented as vision-capable. The M67 protocol therefore remains blocked until a tested image-input adapter and a second distinct vision-capable reviewer/provider are configured. Do not spend review calls or mark tasks reviewed before that preflight passes. Official references: https://api-docs.deepseek.com/guides/vision/ and https://api-docs.deepseek.com/api/create-chat-completion/.
