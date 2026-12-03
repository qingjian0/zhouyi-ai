# Six-work classical candidate claims — supplemental AI audit (2026-12-03)

## Scope and verification

This supplemental GPT-6 content audit covers the existing six-work candidate sidecar:
- 30 candidate claims across Xunzi, Zhuangzi, Mozi, Hanfeizi, Guanzi and Lüshi Chunqiu;
- 24 unique M19 queue cases and six M1 source documents;
- 30/30 candidate quotations independently rechecked against the corresponding M19 queue text and exact M1 SQLite bytes;
- all 100 document manifests in the acquired M1 database recomputed successfully.

This is a supplemental AI audit, **not** a formal blind M19/G1 invocation, not a two-reviewer adjudication, and not a rights authorization. The candidate annotations were visible to the reviewer.

## Review outcome

| Decision | Count |
|---|---:|
| Accept with scope | 21 |
| Revise evidence span | 6 |
| Revise claim | 3 |
| **Total** | **30** |

Candidate-by-candidate decisions:

| Candidate | Work | Decision |
|---|---|---|
| ect6-xunzi-001-01 | 荀子 | accept_with_scope |
| ect6-xunzi-001-02 | 荀子 | accept_with_scope |
| ect6-xunzi-001-03 | 荀子 | accept_with_scope |
| ect6-xunzi-001-04 | 荀子 | accept_with_scope |
| ect6-xunzi-001-05 | 荀子 | accept_with_scope |
| ect6-zhuangzi-001-06 | 庄子 | accept_with_scope |
| ect6-zhuangzi-001-07 | 庄子 | revise_evidence_span |
| ect6-zhuangzi-002-08 | 庄子 | revise_evidence_span |
| ect6-zhuangzi-003-09 | 庄子 | accept_with_scope |
| ect6-zhuangzi-017-10 | 庄子 | revise_evidence_span |
| ect6-mozi-003-11 | 墨子 | revise_claim |
| ect6-mozi-004-12 | 墨子 | accept_with_scope |
| ect6-mozi-005-13 | 墨子 | accept_with_scope |
| ect6-mozi-002-14 | 墨子 | revise_evidence_span |
| ect6-mozi-012-15 | 墨子 | accept_with_scope |
| ect6-hanfeizi-002-16 | 韩非子 | accept_with_scope |
| ect6-hanfeizi-017-17 | 韩非子 | revise_evidence_span |
| ect6-hanfeizi-008-18 | 韩非子 | accept_with_scope |
| ect6-hanfeizi-010-19 | 韩非子 | revise_claim |
| ect6-hanfeizi-004-20 | 韩非子 | revise_evidence_span |
| ect6-guan_zi-001-21 | 管子 | accept_with_scope |
| ect6-guan_zi-013-22 | 管子 | accept_with_scope |
| ect6-guan_zi-014-23 | 管子 | accept_with_scope |
| ect6-guan_zi-002-24 | 管子 | revise_claim |
| ect6-guan_zi-016-25 | 管子 | accept_with_scope |
| ect6-lvshi_chunqiu-001-26 | 吕氏春秋 | accept_with_scope |
| ect6-lvshi_chunqiu-017-27 | 吕氏春秋 | accept_with_scope |
| ect6-lvshi_chunqiu-017-28 | 吕氏春秋 | accept_with_scope |
| ect6-lvshi_chunqiu-025-29 | 吕氏春秋 | accept_with_scope |
| ect6-lvshi_chunqiu-015-30 | 吕氏春秋 | accept_with_scope |

## Corrected M1 evidence spans

The following corrected spans were located in the same immutable M1 source objects and their hashes recomputed:

| Candidate | Corrected absolute M1 bytes | SHA-256 |
|---|---:|---|
| ect6-zhuangzi-001-07 | 423–534 | `6f9544de9ed26fb3fb4a7669ac9fc189ddf01abf2e32de7444a78f653d623316` |
| ect6-zhuangzi-002-08 | 4813–5173 | `964f8a406ce32327f81004fcf8848c91d7ae32678f0edb1752c4793c2a0774be` |
| ect6-zhuangzi-017-10 | 84919–85120 | `944f645d57d386e2c32678ac467f6f36ce21ee9333f6cec534aba0b09f528a9e` |
| ect6-mozi-003-11 | 28071–28227 | `ba9c3b7d6eafaa1a62dda0ebd76ffc57e25c120ec1e3c455c3f5b3c1c638e9b6` |
| ect6-mozi-002-14 | 14501–14615 | `73f3f4aff18bcaff94c18e7f4c04b08c5ca44af3bfcdcd1609fe1b5615dce09d` |
| ect6-hanfeizi-017-17 | 249957–250119 | `b3e68c8fe8ecb1bee2661e931dd3f9bdc957ccc2105c9da60668a1e94f940c03` |
| ect6-hanfeizi-010-19 | 147068–147182 | `1d1d7217bb1ffd81635de2eaa0e694647cf762e50eee6c85d8188d7b13221daa` |
| ect6-hanfeizi-004-20 | 43665–43806 | `4486e6711bd5e474c2ae24a20ec0269e7b88398146c548acc9ece057f9bc39d8` |

Key semantic corrections:
- Zhuangzi's water/boat example must include “置杯焉则胶，水浅而舟大也”; otherwise the boundary condition is omitted.
- The Qiwulun wind/aperture example needs its surrounding hole-shape and land-/human-/heavenly-music context.
- The River Earl example needs the following self-correction, not merely “不见水端”.
- Mozi's “一人一义、二人二义、十人十义” claim should state the textual count and subsequent mutual criticism, not silently add “缺少共同标准” as a direct quotation.
- The Mozi talent-incentive claim needs the result clause “然后国之善射御之士将可得而众也”.
- Hanfeizi's cloud/mist analogy needs the following explicit mapping to power and status.
- “托于似类” and “利害有反” are the third and fourth entries in the 六微 list, not one compound category.
- Hanfeizi's rule-following minister must be contrasted with the immediately following definition of “重人”.
- Guanzi's multi-condition passage is syntactically ambiguous; retain the enumeration and mark its relation to the subsequent category list for collation.

## Source-layer holds and Gold boundary

- Xunzi's five records contain Yang倞 commentary/collation traces; separate the received text from commentary before formal admission.
- Guanzi's five records require composite work/chapter source review.
- Lüshi Chunqiu's five records contain 高诱 commentary/collation traces; separate the base text and commentary.
- The remaining records are cleaned received-text candidates, not diplomatic transcriptions.

Formal Gold admitted: **0**. Training eligible: **0**. All 30 claims use the ECT-KRP CC BY-SA 4.0 source cohort. The repository still requires a source-specific, purpose-specific human-authorized rights receipt for `classiang_text_span_training`; this AI audit cannot provide it. Formal AI review attestations, source-layer/edition verification, M2 GoldUnitEvidenceSpan records and leakage-safe dataset splits remain separate gates.
