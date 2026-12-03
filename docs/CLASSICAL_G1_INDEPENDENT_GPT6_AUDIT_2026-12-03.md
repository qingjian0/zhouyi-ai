# Independent AI content audit of G1-to-M2 candidates — 2026-12-03

## Audit status and trust boundary

This is an independent supplemental content audit by GPT-6 of the 13 G1 review units / 16 source suggestions in the archived G1-to-M2 import artifact (artifact 15698344235; workflow run 47066685614). The reviewer had access to the existing G1 decisions and candidate annotations. Therefore this is **not blind G2**, not a replacement for a formal independent reviewer chain, and not a source-rights grant or physical-witness authentication.

The audit directly inspected the archived JSONL inputs/results, invocation journal, M1 SQLite evidence store, M2 candidate records, receipts and sidecars.

## Reproducibility and byte-level checks

- M1 contains 104/104 complete document manifests and 7,992 evidence chunks.
- All 14 currently recorded quote spans (including the two overlapping Lüshi Chunqiu spans) were reconstructed from their M1 document/chunk byte offsets. Every recorded span matched its stored UTF-8 text and SHA-256.
- 13 G1 result rows, 13 invocation checkpoints, 13 M2 SemanticUnitCandidate rows and 13 append-only receipts were present.
- The M2 records correctly remain `kind=UNKNOWN`, `grounding_status=UNRESOLVED`, `epistemic_status=UNKNOWN`, `truth_status=UNKNOWN`; no Gold or training admission is implied.
- Byte integrity proves fidelity to the acquired M1 object only. It does not prove transcription correctness, edition identity, textual layer, or witness authenticity.

## Independent content decisions

| # | Unit | Decision | Audit finding |
|---:|---|---|---|
| 1 | 《周易·说卦传》观变立卦 | Accept with scope | The quote directly supports the textual pairing of 观变于阴阳/立卦 and 发挥于刚柔/生爻. Do not infer a historical origin mechanism. |
| 2 | 《墨子·小取》以类取予 | Revise evidence span | The 18-byte quote is exact but too narrow to support the stated argumentative context. Expand to the contiguous passage at bytes 153000–153084: “萬物之然論求羣言之比以名舉實以辭抒意以説出故以類取以類予”. SHA-256: `3565db2318765845cedd0dfaa04f0ea5c79b676b79dd1d371e3dfbb3da162b27`. Keep “推类方法” as an interpretive label, not a verbatim source term. |
| 3 | 《墨子·小取》辟侔援推之辞 | Revise evidence span | Current quote contains only the cautionary ending, while the reviewed claim relies on the four named forms and their failure modes. Use bytes 153618–153714: “是故辟侔援推之辭行而異轉而危逺而失流而離本則不可不審也不可常用也”. SHA-256: `f375de2e3dd652274d92fad9c2dbe8c7de020d90bb35415f6005d6cd1d7ca57e`. |
| 4 | 《荀子·正名》同类同情 | Revise evidence span | Current quote ends before the explicit consequence used in the rationale. Expand to bytes 169536–169635: “凡同類同情者其天官之意物也同故比方之疑似而通是所以共其約名以相期也”. SHA-256: `fdeac67a89f33405722a2ccb390fed6cd7832457eb7f1734ebe8ec8b42f7601a`. Keep the proposition textual; do not turn it into a modern cognitive mechanism. |
| 5 | 《吕氏春秋·应同》类召与声应 | Accept with scope; merge overlap | The longer span already contains the shorter one. Retain one evidence unit and link both suggestion IDs; do not count them as independent evidence. Limit to the text's analogy/correspondence, not a modern causal law. |
| 6 | 《荀子·正名》辨异而不过、推类而不悖 | Accept with scope | The passage supports the parallel wording. It does not establish formal non-contradiction, a prescribed operation order, or a modern anti-overfitting rule. Preserve one shared evidence locus for all three suggestions. |
| 7 | 《荀子·解蔽》众异不相蔽 | Accept with scope | The quoted clause is direct. “伦” should not be fixed as modern taxonomy or a general anti-bias theorem; retain chapter context. |
| 8 | 《荀子·解蔽》虚壹而静 | Accept with scope | The question-and-answer quote directly supports the textual answer to 心何以知. Definitions of 虚、壹、静 require the following context and commentary-layer separation. |
| 9 | 《周易·说卦传》雷风雨日功能配对 | Accept with scope | The four pairings are explicit. Treat as textual/symbolic correspondence, not physical causation. |
| 10 | 《管子·版法解》法天地、象四时 | Accept with scope | The quote supports a normative 法/象 formulation. It does not establish empirical natural causation of political institutions. |
| 11 | 《庄子·齐物论》道行、物谓与然 | Accept with scope | Retain only the textual association in “物谓之而然”. Do not infer a complete naming theory or that naming creates objects. |
| 12 | 《墨经·经说上》异的并列说明 | Revise claim | The quote supports a list of parallel differentiating descriptions. Remove the stronger negative “而非仅作为‘同’的单一反面”; it is not directly stated. Keep punctuation and technical parsing open to collation. |
| 13 | 《周易·系辞下传》穷则变 | Revise evidence span | Current span starts with the unmatched closing bracket “易》”. Correct to bytes 1252–1294: “《易》穷则变，变则通，通则久”. SHA-256: `88b168b339d24877c048cf419c2f885e65de6e0dd3a1abc078f1b0528c47432b`. Do not infer a universal dynamical law or causal mechanism. |

### Totals

- Accept with scope (including the overlap merge): 8 units.
- Revise evidence span: 4 units (#2, #3, #4, #13).
- Revise claim: 1 unit (#12).
- Reject: 0 units.
- These are supplemental audit decisions, not formal blind G2 dispositions and not automatic edits to the source candidate records.

## Cross-cutting holds

1. **Review independence:** the archived G1 set has one blind reviewer attestation per deduplicated unit. This supplemental review has seen the previous output; it cannot be counted as a second blind primary reviewer.
2. **Textual layer:** Xunzi records retain Yang Liang annotation/layer concerns. Guanzi and Lüshi Chunqiu retain composite-work/chapter boundary concerns. The acquired ECT-KRP data are received-text candidates, not diplomatic witness transcriptions.
3. **Rights:** the artifact has no source-specific rights receipt. The project owner's delegated internal AI decision process cannot create third-party permission or erase CC BY-SA conditions. The Gujilab CC0 declaration and ECT-KRP CC BY-SA declaration must remain source-object-specific.
4. **M2 semantics:** the 13 persisted records are correctly unresolved placeholders/candidates, not typed, grounded, truth-verified Gold units.
5. **Dataset readiness:** no leakage-safe source-family train/dev/locked-test manifest is established by this artifact.

## Recommended next actions

1. Apply the four exact evidence-span expansions/corrections and the one claim narrowing to the candidate sidecar, retaining original candidate IDs and append-only audit history.
2. Re-run deterministic M1 span/hash validation and the relevant M2 import/read-back checks; do not repeat the already completed G1 model calls.
3. Keep the 13 records as unresolved SemanticUnitCandidates until the source-layer, rights, formal review and GoldUnitEvidenceSpan gates are separately satisfied.
4. Continue with other existing candidate batches in parallel only where they reuse already acquired M1 evidence and do not trigger paid provider calls. Do not resume the paid M19 queue until usage/cost and provider balance are reconciled.

## Artifact provenance

- G1-to-M2 workflow run: 47066685614
- Artifact: 15698344235
- Acquisition manifest SHA-256: `8d2927917cb56b0d89844b36ebe057e3`
- Queue manifest SHA-256: `36cbced613936c6eb53369cda074d704e9b205645f3a50a2a04d4b07971672c3`
- G1 request SHA-256: `04eac732c7bedbbea483137cba7bef499fb008f3f8b47d965cd9b4e04593f9fa`

