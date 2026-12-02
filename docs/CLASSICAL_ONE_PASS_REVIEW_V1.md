# Classical one-pass AI triage v1

This is a low-cost first-pass triage layer for selected existing M19 packets. It reuses stronger existing M19 results and makes one `deepseek-flash` call for each remaining selected packet.

## Approved scope

- `laozi` (道德经)
- `zhouyi_jing` (周易经), with 经 / 彖 / 象 / 文言 kept distinct
- `zhouyi_shiyi` (十翼), preserving each wing as its own layer
- `lunyu`, `mengzi`, `zhuangzi`, `mozi`, `hanfeizi`, `xunzi`, `guan_zi`

The pinned queue currently contains 308 selected packets. Four Zhouyi packets already have stronger three-call M19 reviews and are reused only when their queue manifest and task digests match. The remaining 304 packets receive one call each.

## Decision labels

- `pass`: supplied text is legible and supports a cautious text-level proposition.
- `conditional`: mixed layers, commentary, variant text, or insufficient evidence needs later review.
- `reject`: obvious corruption, duplication, or non-text material.
- `abstain`: the model cannot decide from the supplied evidence.

A `pass` is not source authentication, rights clearance, M19 adjudication, Gold admission, or training eligibility. This workflow leaves `gold_admitted=false` and `training_eligible=false` for every row.

## Cost controls

The workflow uses the official DeepSeek Flash price card's peak rates as the conservative estimate: CNY 2 per million input tokens and CNY 8 per million output tokens. It caps output at 160 tokens, limits each text excerpt to 4,000 characters while preserving opening and closing context, estimates input at three tokens per Unicode character, reserves CNY 0.50, and refuses to start unless the preflight estimate is at most CNY 4.50. Provider-reported usage is recorded per row; after each call the executor rechecks the remaining budget before starting another call. It stops on missing usage, invalid output, or provider failure and preserves partial results.

The model's single-call result is a triage annotation only. It does not replace the existing M19 three-stage review for higher assurance tiers.
