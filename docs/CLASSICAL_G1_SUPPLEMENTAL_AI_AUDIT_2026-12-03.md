# Classical G1 supplemental AI audit — 2026-12-03

## Status and trust boundary

This is a **supplemental, non-blind GPT-6 AI review** of the 13 completed G1 review units (16 candidate suggestion IDs). The reviewer had already seen the G1 outputs. It is not a second blind primary review, not a G2 adjudication, and not a replacement for the required independent AI attestation chain.

The M1 SQLite source database was independently rechecked: all 100 stored document manifests recomputed successfully; all 14 quote spans across the 13 G1 units resolve to exact immutable UTF-8 bytes. This proves source-object byte integrity, not the correctness of the transcription or physical witness.

## Batch outcome

| Supplemental decision | Units |
|---|---:|
| Accept with scope | 8 |
| Accept but merge overlapping suggestions | 1 |
| Revise evidence span | 3 |
| Revise claim | 1 |
| **Total** | **13** |

The batch covers 16 candidate suggestion IDs. The two overlapping Lüshi Chunqiu suggestions remain one evidence unit. The three Xunzi Zhengming suggestions sharing a single passage remain one evidence locus, not three independent examples.

## Unit-by-unit review

1. **《周易·说卦传》—观变立卦** — Accept with scope. Keep as a textual observation that “观变于阴阳” is associated with “立卦” and “发挥于刚柔” with “生爻”; do not infer a historically proven origin mechanism. Exact quote: bytes 84–135.

2. **《墨子·小取》—以类取、以类予** — Accept with scope. The phrase “以類取以類予” occurs in the “摹略万物之然，论求群言之比” argument context. “推类” is an interpretive label, not a term the source explicitly uses for a modern method. Exact quote: bytes 153066–153084.

3. **《墨子·小取》—辟、侔、援、推之辞的审察** — Revise evidence span. The existing span captured only the warning, not the object and reasons being warned about. Replace it with the contiguous passage at bytes **153618–153714**:
   “是故辟侔援推之辭行而異轉而危逺而失流而離本則不可不審也不可常用也”
   SHA-256: `f375de2e3dd652274d92fad9c2dbe8c7de020d90bb35415f6005d6cd1d7ca57e`.

4. **《荀子·正名》—同类同情与比方** — Revise evidence span. Include the following adjacent conclusion, not only the first clause. Corrected contiguous span: bytes **169536–169635**:
   “凡同類同情者其天官之意物也同故比方之疑似而通是所以共其約名以相期也”
   SHA-256: `fdeac67a89f33405722a2ccb390fed6cd7832457eb7f1734ebe8ec8b42f7601a`.

5. **《吕氏春秋·有始览·应同》—类召、气合、声应** — Accept and merge overlap. The short suggestion is contained in the longer quotation. Keep one evidence unit linked to both candidate IDs; do not count them as independent examples. Use the longer contiguous span at bytes **100995–101061**:
   “類固相召氣同則合聲比則應鼓宫而宫動鼓角而角動”
   SHA-256: `b45466d584b78e2748294e1128928ce75a905b6da61488f524404e7a93d24b63`.

6. **《荀子·正名》—辨异而不过、推类而不悖** — Accept with scope. This supports a normative parallel in the text; it does not establish the modern formal-logic law of non-contradiction. Three suggestions share this one evidence locus. Exact quote: bytes 172026–172080.

7. **《荀子·解蔽》—众异不相蔽** — Accept with scope. The cited clause supports the textual relation between “兼陈万物而中县衡” and “众异不得相蔽以乱其伦”; do not reify “衡” as a modern algorithm or numeric weight. Exact quote: bytes 161387–161426.

8. **《荀子·解蔽》—虚壹而静** — Accept with scope. Retain as the chapter's question-and-answer statement about how the mind knows; interpret 虚、壹、静 only with the surrounding chapter, not as modern psychology. Exact quote: bytes 161897–161945.

9. **《周易·说卦传》—雷风雨日的功能配对** — Accept with scope. The four pairings are explicit in the text; classify them as symbolic/functional textual correspondences, not modern physical causal laws. Exact quote: bytes 606–663.

10. **《管子·版法解》—法天地、象四时** — Accept with scope. This is a normative “取法/象法” statement, not empirical proof that natural processes cause political institutions. Exact quote: bytes 270936–270987.

11. **《庄子·齐物论》—道行、物谓与然** — Accept with scope. Retain only the textual association between “谓之” and “然” in the question's context; do not claim that naming creates objects or categories. Exact quote: bytes 7405–7480.

12. **《墨经·经说上》—异的并列说明** — Revise claim. Keep the observation that the “异” entry presents “二必异”“不连属”“不同所”“不有同”等 parallel explanations. Remove the stronger negative “而非仅作为‘同’的单一反面”; it is interpretive and not directly stated by the quoted passage. Sentence parsing and technical terms remain subject to textual collation. Exact quote: bytes 138147–138219.

13. **《周易·系辞下传》—穷则变、变则通、通则久** — Revise evidence span. The original span omitted the opening title bracket. Correct the locator to bytes **1252–1294**:
   “《易》穷则变，变则通，通则久”
   SHA-256: `88b168b339d24877c048cf419c2f885e65de6e0dd3a1abc078f1b0528c47432b`.
   Keep the “通其变，使民不倦，神而化之，使民宜之” context; do not generalize the phrase into a universal dynamical law.

## ZPCM persistence result

The corrected M2 import workflow completed successfully:

- Workflow run: [47066685614](https://github.com/qingjian0/zhouyi-ai/actions/runs/47066685614)
- Artifact: `classical-g1-m2-candidate-handoff-20261203-classical-g1-m2-import-03`
- Artifact ID: `15698344235`
- 13 typed `SemanticUnitCandidate` records persisted as 13 append-only `m2_semantic_unit_candidate` events.
- 13 read-back receipts and 13 review sidecars were emitted.
- All candidates correctly remain `kind=UNKNOWN`, `grounding_status=UNRESOLVED`, `epistemic_status=UNKNOWN`, `truth_status=UNKNOWN`.

This proves the candidate records and their M1 references were persisted and read back. It does **not** mean the records are Gold.

## Formal Gold admission remains separate

Formal Gold admitted: **0**. Training eligible: **0**.

Remaining gates:
- Source-specific, purpose-specific human-authorized rights receipts for `classiang_text_span_training`. AI review cannot sign or replace this authorization.
- Source-object / textual-layer / edition-witness verification appropriate to the intended Gold tier.
- Formal `GoldUnitEvidenceSpan` records and a valid dataset manifest.
- Leakage-safe train/dev/locked-test separation. These 16 suggestions currently cover only two source families, so they cannot alone populate three source-family-disjoint splits.

The current source declarations (ECT-KRP CC BY-SA 4.0 and Gujilab CC0) are provenance inputs, not substitutes for the required source-specific rights receipts.
