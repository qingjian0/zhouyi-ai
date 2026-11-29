"""Native UTF-8 byte language branch for Classiang.

This is a from-scratch causal language model. It uses recurrent state updates
and a learned Classiang slot workspace; it has no Transformer/self-attention
sequence block and loads no external pretrained weights.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
from typing import Sequence

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install the optional model extra: pip install -e '.[model]'") from exc

PAD_ID, BOS_ID, EOS_ID = 0, 1, 2
BYTE_OFFSET = 3
VOCAB_SIZE = 259


def encode_utf8_bytes(text: str, *, add_special_tokens: bool = True) -> list[int]:
    if not isinstance(text, str):
        raise TypeError("text must be str")
    ids = [byte + BYTE_OFFSET for byte in text.encode("utf-8")]
    return [BOS_ID, *ids, EOS_ID] if add_special_tokens else ids


def decode_utf8_bytes(ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
    payload = []
    for value in ids:
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < VOCAB_SIZE:
            raise ValueError("token ID is outside the UTF-8 byte vocabulary")
        if value < BYTE_OFFSET:
            if skip_special_tokens:
                continue
            raise ValueError("special tokens cannot be decoded as UTF-8 bytes")
        payload.append(value - BYTE_OFFSET)
    return bytes(payload).decode("utf-8", errors="replace")


@dataclass(frozen=True)
class NativeLanguageConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 128
    n_layers: int = 2
    num_classiang_slots: int = 16
    max_seq_len: int = 512
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.vocab_size != VOCAB_SIZE:
            raise ValueError("the canonical UTF-8 byte vocabulary has exactly 259 IDs")
        if self.d_model < 8 or self.n_layers < 1 or self.num_classiang_slots < 2:
            raise ValueError("invalid native language model dimensions")
        if self.max_seq_len < 2 or not 0.0 <= self.dropout < 1.0:
            raise ValueError("invalid sequence length or dropout")


class ClassiangSlotWorkspace(nn.Module):
    """Per-position role-like latent slots with bounded pairwise interaction."""

    def __init__(self, config: NativeLanguageConfig) -> None:
        super().__init__()
        width, count = config.d_model, config.num_classiang_slots
        self.slots = nn.Parameter(torch.randn(count, width) * (width ** -0.5))
        self.context = nn.Linear(width, width, bias=False)
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.relation_out = nn.Linear(width, width)
        self.readout = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.scale = width ** -0.5

    def forward(self, states: Tensor) -> tuple[Tensor, Tensor]:
        # states: [batch, time, width]; all sequence conditioning is causal.
        slots = self.slots.view(1, 1, *self.slots.shape)
        slots = slots + self.context(states).unsqueeze(-2)
        q, k, v = self.query(slots), self.key(slots), self.value(slots)
        relation = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
        related = slots + self.relation_out(torch.matmul(relation, v))
        assignment = torch.softmax(
            torch.sum(self.query(states).unsqueeze(-2) * related, dim=-1) * self.scale,
            dim=-1,
        )
        context = torch.sum(assignment.unsqueeze(-1) * related, dim=-2)
        return self.norm(states + self.readout(context)), relation


class NativeLanguageBlock(nn.Module):
    """Causal GRU state transition mixed with a Classiang relational workspace."""

    def __init__(self, config: NativeLanguageConfig) -> None:
        super().__init__()
        self.recurrent = nn.GRU(config.d_model, config.d_model, batch_first=True)
        self.workspace = ClassiangSlotWorkspace(config)
        self.mix = nn.Linear(2 * config.d_model, config.d_model)
        self.norm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        recurrent, _ = self.recurrent(x)
        relational, relation = self.workspace(recurrent)
        gate = torch.sigmoid(self.mix(torch.cat((recurrent, relational), dim=-1)))
        mixed = gate * relational + (1.0 - gate) * recurrent
        return self.norm(x + self.dropout(mixed)), relation


class NativeClassiangLanguageModel(nn.Module):
    """From-scratch causal byte LM with recurrent and structural latent paths."""

    model_type = "zhouyi-classiang-native-language-v1"
    architecture = "utf8-byte-embedding+causal-gru+classiang-slot-workspace"

    def __init__(self, config: NativeLanguageConfig = NativeLanguageConfig()) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model, padding_idx=PAD_ID)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        self.blocks = nn.ModuleList([NativeLanguageBlock(config) for _ in range(config.n_layers)])
        self.final_norm = nn.LayerNorm(config.d_model)
        self.structure_projection = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, input_ids: Tensor) -> dict[str, Tensor]:
        if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must be an integer tensor with shape [batch, time]")
        batch, time = input_ids.shape
        if time < 1 or time > self.config.max_seq_len:
            raise ValueError("sequence length is outside the configured range")
        if torch.any(input_ids < 0) or torch.any(input_ids >= self.config.vocab_size):
            raise ValueError("input token is outside the configured vocabulary")
        pad_mask = input_ids.eq(PAD_ID)
        if torch.any(pad_mask.cumsum(dim=1).gt(0) & input_ids.ne(PAD_ID)):
            raise ValueError("PAD tokens must be right-padded")
        valid_mask = input_ids.ne(PAD_ID)
        if torch.any(valid_mask.sum(dim=1).eq(0)):
            raise ValueError("each sequence must contain at least one non-padding token")
        positions = torch.arange(time, device=input_ids.device).unsqueeze(0)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
        relations = []
        for block in self.blocks:
            hidden, relation = block(hidden)
            relations.append(relation)
        hidden = self.final_norm(hidden)
        pool_mask = valid_mask.unsqueeze(-1).to(hidden.dtype)
        pooled_text = (hidden * pool_mask).sum(dim=1) / pool_mask.sum(dim=1).clamp_min(1.0)
        return {
            "logits": F.linear(hidden, self.token_embedding.weight),
            "hidden_states": hidden,
            "pooled_text": pooled_text,
            "relation_logits": torch.stack(relations, dim=0),
        }

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def generate(
        self, input_ids: Tensor, *, max_new_tokens: int = 64,
        temperature: float = 1.0, eos_token_id: int = EOS_ID,
    ) -> Tensor:
        if input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("generation input must have shape [batch, non-empty time]")
        if torch.any(input_ids == PAD_ID):
            raise ValueError("generation input must not contain padding")
        if max_new_tokens < 0 or temperature <= 0:
            raise ValueError("max_new_tokens must be non-negative and temperature positive")
        was_training = self.training
        self.eval()
        result = input_ids
        try:
            for _ in range(max_new_tokens):
                context = result[:, -self.config.max_seq_len:]
                next_logits = self(context)["logits"][:, -1, :] / temperature
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                result = torch.cat((result, next_token), dim=1)
                if bool(torch.all(next_token == eos_token_id)):
                    break
            return result
        finally:
            self.train(was_training)

    def structure_alignment_loss(
        self, pooled_text: Tensor, structure_vectors: Tensor, *, temperature: float = 0.07
    ) -> Tensor:
        if pooled_text.ndim != 2 or structure_vectors.shape != pooled_text.shape:
            raise ValueError("text and structure vectors must have matching [batch, width] shapes")
        if pooled_text.shape[0] < 2:
            raise ValueError("contrastive alignment requires at least two paired examples")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        text = F.normalize(self.structure_projection(pooled_text), dim=-1)
        structure = F.normalize(structure_vectors, dim=-1)
        scores = text @ structure.transpose(0, 1) / temperature
        targets = torch.arange(scores.shape[0], device=scores.device)
        return (F.cross_entropy(scores, targets) + F.cross_entropy(scores.T, targets)) / 2


def causal_language_loss(logits: Tensor, input_ids: Tensor, *, ignore_index: int = PAD_ID) -> Tensor:
    if logits.ndim != 3 or input_ids.ndim != 2 or logits.shape[:2] != input_ids.shape:
        raise ValueError("expected logits [batch,time,vocab] and input_ids [batch,time]")
    if input_ids.shape[1] < 2:
        raise ValueError("causal language loss requires at least two tokens")
    return F.cross_entropy(
        logits[:, :-1, :].contiguous().view(-1, logits.shape[-1]),
        input_ids[:, 1:].contiguous().view(-1),
        ignore_index=ignore_index,
    )


def save_native_language_checkpoint(model: NativeClassiangLanguageModel, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    torch.save({
        "model_type": model.model_type,
        "architecture": model.architecture,
        "config": asdict(model.config),
        "state_dict": model.state_dict(),
        "parameter_count": model.parameter_count(),
    }, temporary)
    temporary.replace(target)


def load_native_language_checkpoint(path: str | Path, *, map_location: str = "cpu") -> NativeClassiangLanguageModel:
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if payload.get("model_type") != NativeClassiangLanguageModel.model_type:
        raise ValueError("checkpoint model type mismatch")
    model = NativeClassiangLanguageModel(NativeLanguageConfig(**payload["config"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    if model.parameter_count() != payload.get("parameter_count"):
        raise ValueError("checkpoint parameter-count mismatch")
    return model
