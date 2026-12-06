"""Stable token IDs shared by lightweight tokenizers and the native language model.

Keep this module free of optional ML dependencies so corpus/tokenizer validation
can run without importing PyTorch.
"""
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
BYTE_OFFSET = 3
BYTE_COUNT = 256
VOCAB_SIZE = BYTE_OFFSET + BYTE_COUNT
