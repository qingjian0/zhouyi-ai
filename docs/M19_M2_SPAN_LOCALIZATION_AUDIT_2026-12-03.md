# M19 → M2 claim-span localization audit (2026-12-03)

## Scope and status

This is a supplemental, non-blind AI localization audit of the 20 M19 accept/conditional candidates imported by workflow run [47096527274](https://github.com/qingjian0/zhouyi-ai/actions/runs/47096527274). It proposes exact M1 byte spans for future M2 claim-level annotation. It is **not** a formal G2 review, a `GoldUnitEvidenceSpan` admission, source authentication, or training clearance.

All 20 proposed strings were found exactly once in their respective complete M1 record. Their absolute byte ranges were checked against the M1 SQLite evidence chunks; each span is inside exactly one chunk, each chunk digest matches its stored bytes, and each complete M1 record span reproduces the candidate surface form byte-for-byte.

## Source identity

| M1 document | Manifest SHA-256 |
|---|---|
| `upstream-candidate:gujilab:zhouyi_jing:ed09bf852780d578` | `5c0c97d89e353c64856c7a3a5e76ea584ff5abfe75af996201cff9acf14502b0` |
| `upstream-candidate:ect-krp:xunzi:ece9ea6485737152` | `bc94384f1915509386f6605e8fa1c75f51bd9775341f4b848ce3ac404ca9b715` |

## Exact span candidates

Offsets are absolute UTF-8 byte offsets in the M1 document and use half-open ranges `[start, end)`. The span digest is SHA-256 of the exact UTF-8 bytes shown. Chunk IDs identify the single M1 EvidenceRef that contains each proposed span.

| M19 case | M1 byte range | M1 chunk ID | Span SHA-256 | Exact text |
|---|---:|---|---|---|
| `zhouyi#1` | `81–108` | `f4cb9bfa7fa61d89b407413445cb034195a339060aeb982b990e5ce7b9cbb122` | `f6d73c80e8aecab5c877f0aeae0bfc48a86c9d241bda487cdd01fd9f0dfabfff` | `初九：潜龙，勿用。` |
| `zhouyi#3` | `7922–7973` | `f4cb9bfa7fa61d89b407413445cb034195a339060aeb982b990e5ce7b9cbb122` | `ccb9fbdc3aa1b9faa82113f61dac7fb95e122df66ca9fbcb9f2e773406d8f6c6` | `《蒙》：亨。匪我求童蒙，童蒙求我。` |
| `zhouyi#5` | `10500–10548` | `0a09113a8dfd568eaf0615d460fbc95ac3361cc1076532d5a41c284892b65c2e` | `8b319102ed49c96ad93f3a2bd1177e7499fea593f6aa0c96b5d819d6822a5c23` | `天与水违行，讼。君子以作事谋始。` |
| `zhouyi#9` | `14496–14538` | `0a09113a8dfd568eaf0615d460fbc95ac3361cc1076532d5a41c284892b65c2e` | `f88d1db8b4a79c7db7475bce7e3c8e1d62057cef91795fb27647adb06df05567` | `《履》：履虎尾，不咥人。亨。` |
| `zhouyi#10` | `15569–15608` | `0a09113a8dfd568eaf0615d460fbc95ac3361cc1076532d5a41c284892b65c2e` | `661d20d4cbb95035fef9b1e8143413175b6a31db026b8be3c7b528a7b912d1c8` | `《泰》：小往大来，吉，亨。` |
| `zhouyi#12` | `18124–18169` | `e758b3fe0fc87474ed9590acc276295a7a00b3b369f4b1a19ef0313d3fd6838b` | `68f2cd1f6d5025ecdf2e155c09d227e8556517f85ef9caba7f61ed619186d42f` | `天与火，同人。君子以类族辨物。` |
| `zhouyi#4` | `9376–9418` | `0a09113a8dfd568eaf0615d460fbc95ac3361cc1076532d5a41c284892b65c2e` | `7c028a083e29cf7940f550a177656e313643e14598283f21615f2a68094a73c7` | `初九，需于郊，利用恒，无咎。` |
| `zhouyi#6` | `11534–11579` | `0a09113a8dfd568eaf0615d460fbc95ac3361cc1076532d5a41c284892b65c2e` | `f34c6cda9f35ff85f67f65a1089670d78ff89ae6802622334fd9b03d5effa1bd` | `地中有水，师。君子以容民畜众。` |
| `zhouyi#7` | `12682–12736` | `0a09113a8dfd568eaf0615d460fbc95ac3361cc1076532d5a41c284892b65c2e` | `0bce4d84bfae4035a3b0452aa9e40a04d24dddf90aea2fdaa9e454a287b673f4` | `地上有水，比。先王以建万国，亲诸侯。` |
| `zhouyi#11` | `16753–16813` | `e758b3fe0fc87474ed9590acc276295a7a00b3b369f4b1a19ef0313d3fd6838b` | `10d5781e2209adf31de3a569f2d8f4faf7d1592eb6fd30c97c445d9206ea5eee` | `《否》：否之匪人，不利君子贞，大往小来。` |
| `zhouyi#14` | `19902–19935` | `e758b3fe0fc87474ed9590acc276295a7a00b3b369f4b1a19ef0313d3fd6838b` | `7c566c0033224f54dab39278c4fc4a2674e71cd6508dc3fcc64ea539fa0567c1` | `《谦》：亨。君子有终。` |
| `KR3a0002_001` | `57–108` | `68be7c4d97f2b7a5b230abb6db5d8f1fe68d6dba9d83fa8bba03c46828d1442e` | `eb0d9f11bc0ecbdf81d6819e4758154dbe182091986f14aaa61dfca8dbf3578f` | `青取之於藍而青於藍冰水爲之而寒於水` |
| `KR3a0002_002` | `9569–9638` | `dd5b6a66e8477b443d16a70aac9cb8265de5ca9c9c76dc7a4a01a0860ca692c3` | `45d314feade041b99aa2282da1c6dee1a24bda5c4afa83210736c0f0669790ae` | `君子行不貴苟難說不貴苟察名不貴苟傳唯其當之爲貴` |
| `KR3a0002_006` | `62465–62525` | `e845c280bc9f73ae8980feb51775e77527625955f4ac00541e2d91e1185ee980` | `911dfda5780a89468fae9dba13152fa3c32780f96aba5b3081fa9c1c7373b69b` | `人之生不能無羣羣而無分則爭爭則亂亂則窮矣` |
| `KR3a0002_007` | `76289–76403` | `343cdabbe1ac6ba4cb2aa32327e10286ac9792a1022d686493c76f2c15c91a63` | `a9a79c1de16f20329ec1e7867ea7ec0ece8f3c21b228620734f04b1bac43ff5c` | `國無禮則不正禮之所以正國也譬之猶衡之於輕重也猶繩墨之於曲直也猶規矩之於方圓也` |
| `KR3a0002_008` | `89209–89257` | `ddf2509a8cafc65b70f0dfe860213e530e3d5aebc60da4290721fd60150414ea` | `dfa5c0e3837c52718a911c4f71a7e7322163cbb91f987b93ee6d04f5c56a9f15` | `君者民之原也源清則流清源濁則流濁` |
| `KR3a0002_009` | `102671–102767` | `f42edd64999ce8fee0c6f9e06e3e4d00e2c1b002a3967b3f8573d4679e7c6468` | `a1eacba5b68cf880610ac0d96cc1f087685bf4ca0c552a6bd35a1a751210085c` | `川淵深而魚鼈歸之山林茂而禽獸歸之刑政平而百姓歸之禮義備而君子歸之` |
| `KR3a0002_003` | `22164–22203` | `a88254f1e84a4b0ecca5f86d69c1b7612672fda3fce784eed6f7ce25d4f23c14` | `ea54b95d5791f711faff2823c48ca976153fb2c8cf3e9443fbdf7ac39aebc322` | `故相形不如論心論心不如擇術` |
| `KR3a0002_004` | `46730–46790` | `8f071b9a987be14dd0f7e9aa98946aeb5ca488dccdcc2d98d3afc244038ded72` | `d28102037ef722031094e08e574a02058892f08f36e54fb313be1d8426a73e21` | `積之而後髙盡之而後聖故聖人也者人之所積也` |
| `KR3a0002_005` | `50106–50175` | `5b39027807cb447a85d98a7897760fe9ad8b1e66defe6c175fb85ef0e099720c` | `99598fac16d570910502b64f4e82adcf0850568e987fd68c9ed22d507d030a64` | `傳曰君者舟也庶人者水也水則載舟水則覆舟此之謂也` |

## Findings that must survive the next stage

1. **20/20 exact M1 byte anchors exist**, each unique in its candidate record and inside one verified M1 chunk.
2. **All 20 anchors are already within the candidate's complete-record M1 context EvidenceRefs.** 18/20 are also within the M19 adjudicator's explicit claim EvidenceRefs. Two (`KR3a0002_007` and `KR3a0002_005`) are covered by the candidate envelope's full-record context refs but were not explicitly cited by the adjudicator. No source re-ingest is needed; those two need an explicit claim-span EvidenceRef selection and span-level adjudication before formal admission.
3. For Zhouyi candidates `zhouyi#5`, `zhouyi#6`, `zhouyi#7`, and `zhouyi#12`, the adjudicated claim layer is `象/象传`, not base `经`. Preserve the adjudicator's layer attribution; do not inherit the generic input `textual_layer_candidate=经`.
4. Xunzi candidate `KR3a0002_002` contains an internal wording variant: the first occurrence has `名不貴苟傳`, while a later restatement has `名不貴苟得`. Keep the exact first-occurrence span and record the variant; do not silently normalize it.
5. The Xunzi M1 source retains Yang Liang paratext/commentary traces. The source layer and annotation traces remain unresolved; the byte-exact anchor does not prove a pure base-text layer or a verified edition.
6. All 20 source packets remain `unverified_transcription`. These spans are localization candidates only, not historical-source verification or formal Gold spans.

## Admission boundary

No M2 candidate status was changed by this audit. All 20 remain `kind=UNKNOWN`, `grounding_status=UNRESOLVED`, `epistemic_status=UNKNOWN`, `truth_status=UNKNOWN`; Gold-admitted remains 0 and training-eligible remains 0. A future M2 span-import step must add the two missing EvidenceRefs, preserve layer and variant notes, and pass the existing `GoldUnitEvidenceSpan` verifier before any Gold admission.


## Pinned upstream record cross-check

All 20 exact span strings were also found in their matching records in the immutable upstream files pinned by the M1 manifests:

- Gujilab Zhouyi: `gujilab/chinese-classical-corpus`, commit `09a6873e46760f20027e20bf48814f5c5cc05d66`, `output/wujing/zhouyi.json` (11/11 record IDs and exact span strings matched).
- ECT-KRP Xunzi: `direct-phonology/ect-krp`, commit `b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f`, `jsonl/KR3a0002.jsonl` (9/9 record IDs and exact span strings matched).

The Gujilab pinned LICENSE declares `output/*.json` structured data CC0-1.0 and its classical source texts public domain. The ECT-KRP pinned LICENSE declares CC BY-SA 4.0; its README identifies the Kanseki Repository as the source and says preprocessing removes paratext/commentaries, punctuation and whitespace. These license/source declarations support the separate rights review, but do not establish a named historical edition or physical witness. The Zhouyi source-specific G1 receipt was added by merged PR [#694](https://github.com/qingjian0/zhouyi-ai/pull/694); the Xunzi source-specific G1 receipt was already in the rights ledger.

Therefore, the upstream check raises confidence in **digital-source identity and byte fidelity**, not historical-source authenticity. Both M1 source records remain `unverified_transcription` pending the edition/transcription-chain gate.
