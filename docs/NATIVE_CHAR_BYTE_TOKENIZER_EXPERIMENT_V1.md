# Native Chinese Character + UTF-8 Byte-Fallback Tokenizer Experiment v1

**Status:** implemented as an optional training backend; paired pilot workflow added  
**Default:** unchanged 259-ID UTF-8 byte vocabulary

## 1. Why test this

The current language model uses one token per UTF-8 byte. A common Chinese code point therefore consumes three recurrent positions. This is lossless and robust to unknown characters, but spends many sequence steps carrying UTF-8 continuation bytes rather than complete characters.

The alternative implemented here is a train-split-only frequent-character vocabulary plus the existing byte vocabulary as a fallback:

- PAD/BOS/EOS and all 256 byte IDs keep their existing IDs.
- Frequent non-ASCII Unicode code points receive IDs starting at 259.
- ASCII remains byte encoded.
- Any character not present in the selected train-only vocabulary is encoded as its original UTF-8 bytes.
- No normalization, lossy UNK, replacement character or closed-vocabulary assumption is introduced.
- The vocabulary is built separately for each license cohort and bound to the source manifest, exact selected training-record digest and license cohort.
- The vocabulary's canonical SHA-256 is stored in NativeLanguageConfig; extended-vocabulary checkpoints cannot load without a matching tokenizer.

The UTF-8 generation DFA treats a character token as one complete Unicode code point and permits it only when no byte continuation is pending. Byte fallback sequences continue to use the existing strict UTF-8 DFA.

## 2. Admitted-data diagnostic

This diagnostic reads only the exact admitted train and dev files in the expanded source artifact. It does not read, copy or derive vocabulary from locked-test data.

| Cohort | Train / dev records | Dev UTF-8 bytes | Dev non-ASCII code points | 4,096 train-only chars: dev non-ASCII coverage | Hybrid dev tokens | Sequence reduction |
|---|---:|---:|---:|---:|---:|---:|
| CC0-1.0 | 9,666 / 147 | 1,938,512 | 637,693 | 99.0597% | 675,114 | 65.1736% |
| CC BY-SA 4.0 | 561 / 79 | 1,058,350 | 352,704 | 99.0615% | 359,421 | 66.0395% |

The hybrid token count keeps ASCII at one byte/token, uses one token for each train-vocabulary hit, and uses the original UTF-8 byte count for every OOV code point.

A smaller 2,048-character vocabulary gives 63.0891% / 63.7824% dev sequence reduction, with 95.8918% / 95.6848% coverage of dev non-ASCII code points. This gives a useful compression/parameter trade-off.

**Interpretation:** a roughly 65% reduction in recurrent sequence positions is plausible on these source distributions, but it is not evidence of better language modeling. The vocabulary is derived from the observed source distribution; held-out generalization, generation quality and compute cost still require model experiments.

## 3. Parameter and compute trade-off

The current model ties the language output matrix to token embeddings but has four separate full-vocabulary future-offset heads. For a 64-dimensional, four-offset model, adding 4,096 character IDs adds approximately:

    4096 * (64 + 4 * (64 + 1)) = 1,327,104

parameters to the embedding and parallel output heads, before optimizer-state and runtime costs. The original expanded 64x2 byte model had 223,119 parameters. Therefore the full 4,096-token vocabulary is a substantial capacity increase, not a free sequence compression.

The first pilot deliberately uses a 512-character vocabulary and a small matched model configuration to verify:
- train-only vocabulary construction and checkpoint/tokenizer binding;
- lossless unknown-character fallback;
- UTF-8 DFA compatibility for extended token IDs;
- end-to-end train/evaluate operation;
- validation negative log-likelihood in bits per original UTF-8 byte;
- generation anti-collapse diagnostics;
- parameter-count and sequence-compression trade-offs.

A successful smoke or pilot run does not establish that the 4,096-token model is superior.

## 4. Comparable training metrics

Per-token perplexity is vocabulary-dependent and must not be compared as if it were the same unit across tokenizers.

The trainer therefore reports both:
- token-level cross-entropy / perplexity (useful within one tokenizer);
- mean_nll_bits_per_utf8_byte, computed as summed target-token NLL divided by the number of original UTF-8 payload bytes represented by those targets.

The pilot uses the same source cohort, selected training rows, dev rows, random seed, training epochs, optimizer, dimensions and context-token budget for the byte and character-byte variants. It reports parameter counts explicitly because the vocabulary changes model size. The initial pilot uses a bounded subset; a positive pilot result must be followed by a larger multi-seed experiment before promotion.

## 5. Training and inference contract

CLI example:

    python -m prototype.classiang_native_text_pretrain \
      --corpus-dir expanded_admitted_seed \
      --license-cohort CC0-1.0 \
      --checkpoint artifacts/classiang-char-byte-cc0.pt \
      --report artifacts/classiang-char-byte-cc0.json \
      --char-vocab-size 512

The trainer builds the tokenizer after applying the selected train-work and record filters, using only the resulting train records. It does not pass dev rows to the vocabulary builder. The tokenizer is saved beside the checkpoint by default as *.tokenizer.json; a custom path can be supplied with --tokenizer-output.

Generation evaluation loads the checkpoint's adjacent tokenizer, checks its SHA-256 and vocabulary size, and uses the mixed decoder. A mismatched tokenizer fails closed.

## 6. Claim boundary and promotion gates

This is a tokenizer/model-input experiment, not a new cognitive capability. It does not prove semantic understanding, historical reasoning or CPG-EI transfer.

Promotion requires:
1. Exact-head tokenizer, language, trainer and generation-evaluator tests.
2. Same-cohort byte-vs-hybrid validation comparisons using bits per UTF-8 byte.
3. Multiple seeds and a larger admitted train/dev subset.
4. Generation anti-collapse, prompt sensitivity and semantic task diagnostics.
5. Parameter-, optimizer-, context-window- and inference-compute-accounted comparisons.
6. Separate CC0 and CC BY-SA checkpoints/tokenizers; never mix license cohorts or their vocabulary artifacts.
7. Locked-test remains unopened until the exact checkpoint and tokenizer have been sealed.

The 259-ID byte tokenizer remains the default and the fallback baseline until these gates pass.
