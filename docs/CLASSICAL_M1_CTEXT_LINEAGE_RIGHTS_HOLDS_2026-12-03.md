# CText lineage exceptions in the pinned M1 classical corpus — 2026-12-03

## Finding

The M1 candidate manifest records six Gujilab records with explicit `upstream_metadata._filled_from = "ctext.org"`. Four of these are part of the current 16-work M19 queue; two Zizhi Tongjian records are outside the current queue.

The Gujilab repository declares CC0 for its dataset, but the exact ctext text/database rights for these imported passages were not independently verified. The existing AI rights dossier already places ctext material on `unverified_hold`. This report makes the exact affected objects explicit; it does not decide the legal effect of the repository-wide CC0 declaration.

## Exact M1 objects

| Work | Source record | Current M19 case | M1 document | Absolute byte span | Source-record SHA-256 |
|---|---|---|---|---:|---|
| 周易经 | `zhouyi#68` | `classical16:zhouyi_jing:zhouyi#68` | `upstream-candidate:gujilab:zhouyi_jing:ed09bf852780d578` | 99,223–99,625 | `70e7793744d24bc43e5f73c4b03a28c8805f5e39cda32f1b46d69ebba8adcd87` |
| 周易经 | `zhouyi#69` | `classical16:zhouyi_jing:zhouyi#69` | `upstream-candidate:gujilab:zhouyi_jing:ed09bf852780d578` | 99,626–108,295 | `a402b483a3b2b9ecbd5a09f2889983103f80cd7705458d237323b658ca856119` |
| 尚书 | `shangshu#56` | `classical16:shangshu:shangshu#56` | `upstream-candidate:gujilab:shangshu:91ec2a7c878c86c9` | 100,486–103,036 | `9ab7e9d52bfe485e7f64b306e4d80f8f363c078f3b91ea3ef39e2c731691af9b` |
| 尚书 | `shangshu#57` | `classical16:shangshu:shangshu#57` | `upstream-candidate:gujilab:shangshu:91ec2a7c878c86c9` | 103,037–107,751 | `43c155133df5e7e2a7b24509326a12ceac30c12e32b604b3b5a2373a18b8758d` |
| 资治通鉴 | `zizhi-tongjian#158` | outside current queue | `upstream-candidate:gujilab:zizhi_tongjian:9b2bf861cd4f7234` | 7,151,662–7,187,198 | `71e9c221437b5e98447b8a131720aa4880d9139f6eb2aa7d5dced45fe510eb78` |
| 资治通鉴 | `zizhi-tongjian#171` | outside current queue | `upstream-candidate:gujilab:zizhi_tongjian:9b2bf861cd4f7234` | 7,732,417–7,769,461 | `0c0f1b751348590681d221e3d2792b400e4d2501ced7f8868ea30e4bf928cf5c` |

All six offsets and digests are taken from the pinned M1 candidate manifest. The first four rows map to the exact M19 case IDs shown above.

## Admission treatment

- Keep the four current M19 cases in the AI review queue for content triage; content review does not grant rights.
- Keep all six source records on `unverified_hold` for `classiang_text_span_training`.
- Do not use the repository-wide CC0 declaration as a substitute for exact source-level lineage and rights analysis.
- If the passages are re-collated from an independently identified public-domain witness, create a new project-owned transcription with a new M1 document/source lineage. Do not alter the immutable M1 object or silently replace its bytes.
- No rights receipt is created by this report. The existing rights workflow still requires its actual human-reviewed, purpose-specific receipt.

## Evidence boundary

This finding is deterministic metadata lineage triage, not legal advice and not a conclusion that ctext owns the underlying ancient work. It identifies the exact records whose declared upstream lineage is mixed and whose training permission must remain unresolved.
