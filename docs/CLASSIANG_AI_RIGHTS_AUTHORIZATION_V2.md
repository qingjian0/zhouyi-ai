# Classiang AI rights authorization v2

**Status: active project policy, 2026-12-03.** This policy implements the project owner's delegation of autonomous source-use decisions to AI. It supersedes human-rights-review requirements in earlier v1/v3 documents for Zhouyi-AI's internal admission workflow.

## 1. Authority and boundary

The project owner has delegated to AI the authority to make internal Zhouyi-AI decisions about whether a specific source object may be used for a specified project purpose. No human rights reviewer is required for this internal decision.

An AI authorization is **not** a grant of rights from an external rightsholder, a legal opinion, or permission to override a source license. It records the project's evidence-based decision to rely on an identified public-domain status or license, subject to its terms. AI must hold or exclude a source whenever exact provenance, license scope, or permitted use is unclear.

The AI authorization decision must bind:
- exact source repository/object and pinned commit or version;
- exact M1 document ID, manifest digest and source-family lineage;
- work, digital edition/transcription identity and textual layer;
- license identifier, official license evidence and attribution requirements;
- exact permitted purposes and any conditions;
- split scope where the file-based Gold manifest requires it;
- AI reviewer identities, model/provider metadata, invocation and prompt/input/output digests where available, timestamps, expiry and revocation status.

A source-use authorization does not establish transcription accuracy, physical-witness authenticity, semantic correctness, or Gold admission.

## 2. AI review roles

- **G1 file-based Gold:** one AI rights reviewer; no rights adjudicator.
- **G2/G3 file-based Gold:** two distinct AI rights reviewers and a separate AI rights adjudicator.
- **Native M1/M2 training-rights receipts:** retain the stricter existing contract of two distinct AI reviewer identities and a separate AI adjudicator.
- Human identities must not be represented as AI reviewer identities. Use explicit AI identity labels such as `ai:<provider>:<model>:<role>`.
- AI invocation metadata is audit traceability, not cryptographic proof of model execution or identity.

The existing receipt validators now require explicit AI reviewer identities (the ai: prefix) and enforce tier-specific reviewer cardinality. The native M1/M2 validator accepts G1's single AI reviewer or G2/G3's two reviewers plus adjudicator. Receipts remain fail-closed on missing source digests, lineage, evidence URIs, purpose, expiry/revocation, or required reviewers.

## 3. Source decisions for the current 16-work queue

### 3.1 Gujilab pinned CC0 dataset

**AI decision: approve with exact scope and exceptions.**

Evidence:
- Pinned repository: https://github.com/gujilab/chinese-classical-corpus/tree/09a6873e46760f20027e20bf48814f5c5cc05d66
- Pinned LICENSE: https://github.com/gujilab/chinese-classical-corpus/blob/09a6873e46760f20027e20bf48814f5c5cc05d66/LICENSE
- Pinned README: https://github.com/gujilab/chinese-classical-corpus/blob/09a6873e46760f20027e20bf48814f5c5cc05d66/README.md
- CC0 1.0 legal code: https://creativecommons.org/publicdomain/zero/1.0/legalcode

The pinned LICENSE states that the classical source texts in `output/` are public domain and that the structured output data is released under CC0 1.0. The README identifies ctext.org as the source of specific Zhouyi and Shangshu gap fills.

For the current 535-row CC0 M19 cohort:
- **409 rows across 16 clean M1 documents** are internally authorized for the project's text-span and native-language-model training purposes, subject to exact M1-bound receipts and the remaining Gold gates.
- **126 rows in the two mixed M1 documents** `zhouyi_jing` and `shangshu` are not authorized as whole-document objects until the ctext-derived records are split into separate immutable source objects or the receipt validator supports and verifies exact byte-range scopes.
- The **four ctext-filled records in the current queue** remain held. The two ctext-filled Zizhi Tongjian records outside the queue remain held as well.
- Do not silently rewrite the pinned M1 objects. Any clean re-collation or source-object split creates a new immutable M1 lineage.

The 409-row authorization is a rights decision only. It does not make those rows M19-reviewed, source-verified, M2-Gold, or training-eligible by itself.

### 3.2 ECT-KRP pinned CC BY-SA 4.0 corpus

**AI decision: approve for training-input use with license conditions.**

Evidence:
- Pinned repository: https://github.com/direct-phonology/ect-krp/tree/b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f
- Pinned LICENSE: https://github.com/direct-phonology/ect-krp/blob/b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f/LICENSE
- Pinned README: https://github.com/direct-phonology/ect-krp/blob/b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f/README.md
- CC BY-SA 4.0 deed: https://creativecommons.org/licenses/by-sa/4.0/
- Creative Commons AI-training guidance: https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/

The 221-row ECT-KRP cohort is internally authorized for training-input use subject to:
1. attribution to ECT-KRP/Kanseki Repository and a source/license link;
2. clear indication of project modifications or preprocessing;
3. if an adapted version of the licensed material is publicly shared, apply CC BY-SA 4.0 or a compatible license to that adaptation;
4. preserve the exact composite lineage for Laozi and other source records; derivative packages from one upstream master are not independent witnesses.

CC BY-SA is not a NonCommercial license. The project does not add an NC restriction. Whether a particular model weight or generated output is an adaptation is not presumed either way; public model/checkpoint release remains a separate release-scope decision. This internal authorization relies on the pinned upstream license declaration and does not warrant that every third-party component has been independently licensed by its original author.

The authorization does not authenticate the transcription against a physical witness. G2 may use a sufficiently reliable pinned digital source chain; G3 still requires explicit witness/edition correspondence.

### 3.3 Other source groups

| Source | AI decision | Boundary |
|---|---|---|
| TLS TEI layer, CC BY 4.0 | Hold for separate exact-object authorization | Applies only to the identified TEI/text layer; not an independent physical witness and not a blanket grant for underlying manuscripts or facsimiles. |
| Commons Sibu Congkan scan / PDM | Review-only | May be used as an optional visual witness; not a text-training object and does not license a separate transcription or database. |
| Wikisource transcription | Excluded by project policy | Do not copy or ingest the platform transcription as training text. |
| ctext.org-filled records | Hold | Exact page/object and applicable text/database terms remain unresolved; the Gujilab CC0 declaration does not silently clear these lineage exceptions. |
| Mawangdui / Guodian materials | Hold | Exact object-level rights for image, transcription, database and training use are not established. |

## 4. Receipt issuance and Gold gates

The internal source decision above is not itself a receipt. Before training, issue the existing source-specific receipt against each exact M1 source object using the repository's existing validators. Do not create a receipt for a mixed object whose byte content includes held material.

For file-based Gold manifests, preserve the exact `classiang_text_span_training` purpose and split scope. For native M1/M2 training, preserve the exact M1 manifest digest, source lineage and required purpose. The receipt must include official evidence URIs and the applicable AI reviewer identities/adjudicator.

The complete admission path remains:

`AI source-use authorization → exact source-object receipt → source/transcription verification → M1 byte integrity → AI content review/adjudication → M2 GoldUnitEvidenceSpan → leakage-safe split manifest → M62 admission`

- G1 supports exploratory training only.
- G2 supports higher-confidence supervised training; a physical scan is not mandatory where the pinned digital source/transcription chain is sufficiently reliable.
- G3 requires explicit source-witness/edition correspondence and is required for benchmark-grade locked-test claims.

## 5. Current execution status

As of this policy change:
- AI source-use decisions are recorded for the eligible Gujilab CC0 scope and the ECT-KRP CC BY-SA cohort.
- No new source-rights receipt has been issued by this document.
- The four current-queue ctext exceptions and the two out-of-queue ctext records remain held.
- A separate exact-source audit now matches all 21 completed M19 record texts to their pinned upstream digital records. The 9 Xunzi records have a G1 AI rights receipt; the 12 Zhouyi records remain rights-held because their M1 document is mixed with ctext records. The original M19 packet states remain `source_unverified` until an external-verification re-assessment path is applied.
- Formal Gold-admitted records: **0**.
- Training-eligible records: **0**.

The next implementation step is to apply the 21-record digital verification evidence without changing the original blind-review digests, issue receipts for remaining eligible source documents, split the two mixed CC0 documents without mutating historical M1 objects, and complete the M2 evidence-span gates. The seven issued receipts do not make the 13 unresolved M2 candidates Gold or training-eligible.
