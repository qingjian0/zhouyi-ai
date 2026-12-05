"""Native UTF-8 byte language branch for Classiang.

This is a from-scratch causal language model. It uses recurrent state updates
and a learned Classiang slot workspace; it has no Transformer/self-attention
sequence block and loads no external pretrained weights.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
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

    def forward_step(
        self, x: Tensor, recurrent_state: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        recurrent, next_state = self.recurrent(x, recurrent_state)
        relational, relation = self.workspace(recurrent)
        gate = torch.sigmoid(self.mix(torch.cat((recurrent, relational), dim=-1)))
        mixed = gate * relational + (1.0 - gate) * recurrent
        return self.norm(x + self.dropout(mixed)), relation, next_state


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


    def forward_step(
        self,
        input_ids: Tensor,
        recurrent_states: Sequence[Tensor | None] | None = None,
        *,
        position: int = 0,
    ) -> dict[str, object]:
        """Consume exactly one token while retaining each layer's GRU state.

        Position embeddings wrap at max_seq_len; long-range information is
        carried by the recurrent states, not by an ever-growing token cache.
        The returned tensors are caller-owned and can be checkpointed by a
        streaming runtime between generation calls.
        """
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(1)
        if input_ids.ndim != 2 or input_ids.shape[1] != 1:
            raise ValueError("streaming input_ids must have shape [batch] or [batch, 1]")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must be an integer tensor")
        if torch.any(input_ids < 0) or torch.any(input_ids >= self.config.vocab_size):
            raise ValueError("input token is outside the configured vocabulary")
        if torch.any(input_ids == PAD_ID):
            raise ValueError("streaming input must not contain PAD tokens")
        if isinstance(position, bool) or not isinstance(position, int) or position < 0:
            raise ValueError("position must be a non-negative integer")
        if recurrent_states is None:
            recurrent_states = [None] * len(self.blocks)
        if len(recurrent_states) != len(self.blocks):
            raise ValueError("one recurrent state is required per language block")
        position_id = position % self.config.max_seq_len
        positions = torch.full(
            (input_ids.shape[0], 1), position_id, dtype=torch.long, device=input_ids.device
        )
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
        next_states: list[Tensor] = []
        relations = []
        for block, state in zip(self.blocks, recurrent_states):
            hidden, relation, next_state = block.forward_step(hidden, state)
            relations.append(relation)
            next_states.append(next_state)
        hidden = self.final_norm(hidden)
        logits = F.linear(hidden[:, -1, :], self.token_embedding.weight)
        return {
            "logits": logits,
            "hidden_states": hidden,
            "relation_logits": torch.stack(relations, dim=0),
            "recurrent_states": next_states,
            "position": position + 1,
        }

    @torch.no_grad()
    def prefill_stream(self, input_ids: Tensor) -> dict[str, object]:
        """Prefill a bounded prompt and return a resumable recurrent state."""
        if input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("prefill input must have shape [batch, non-empty time]")
        # Recurrent state is bounded independently of prompt length. Position
        # embeddings wrap, so prefill can consume arbitrarily long input streams.
        if torch.any(input_ids == PAD_ID):
            raise ValueError("prefill prompt must not contain padding")
        was_training = self.training
        self.eval()
        try:
            states: Sequence[Tensor | None] | None = None
            output = None
            for offset in range(input_ids.shape[1]):
                output = self.forward_step(
                    input_ids[:, offset], states, position=offset
                )
                states = output["recurrent_states"]
            assert output is not None
            return {
                "logits": output["logits"],
                "recurrent_states": states,
                "position": input_ids.shape[1],
            }
        finally:
            self.train(was_training)

    @torch.no_grad()
    def stream_generate(
        self,
        input_ids: Tensor,
        *,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        eos_token_id: int = EOS_ID,
    ) -> dict[str, object]:
        """Generate incrementally without recomputing or retaining the prefix."""
        if max_new_tokens < 0 or temperature <= 0:
            raise ValueError("max_new_tokens must be non-negative and temperature positive")
        was_training = self.training
        self.eval()
        try:
            state = self.prefill_stream(input_ids)
            states = state["recurrent_states"]
            position = state["position"]
            logits = state["logits"]
            generated = []
            for _ in range(max_new_tokens):
                next_token = torch.argmax(logits / temperature, dim=-1)
                generated.append(next_token)
                if bool(torch.all(next_token == eos_token_id)):
                    break
                step = self.forward_step(next_token, states, position=position)
                logits = step["logits"]
                states = step["recurrent_states"]
                position = step["position"]
            suffix = (
                torch.stack(generated, dim=1)
                if generated
                else input_ids.new_empty((input_ids.shape[0], 0))
            )
            return {
                "sequences": torch.cat((input_ids, suffix), dim=1),
                "generated_ids": suffix,
                "recurrent_states": states,
                "next_logits": logits,
                "position": position,
            }
        finally:
            self.train(was_training)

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


def native_language_model_sha256(model: NativeClassiangLanguageModel) -> str:
    """Fingerprint every parameter and buffer to bind stream state to exact weights."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def save_native_language_stream_state(
    model: NativeClassiangLanguageModel, state: dict[str, object], path: str | Path
) -> None:
    """Atomically persist a validated inference state for exact process resume."""
    position = state.get("position")
    logits = state.get("next_logits", state.get("logits"))
    recurrent_states = state.get("recurrent_states")
    if isinstance(position, bool) or not isinstance(position, int) or position < 0:
        raise ValueError("stream state position must be a non-negative integer")
    if not isinstance(logits, Tensor) or logits.ndim != 2:
        raise ValueError("stream state logits must have shape [batch, vocab]")
    if logits.shape[1] != model.config.vocab_size:
        raise ValueError("stream state vocabulary dimension mismatch")
    if not isinstance(recurrent_states, (list, tuple)) or len(recurrent_states) != len(model.blocks):
        raise ValueError("stream state must contain one recurrent tensor per block")
    batch = logits.shape[0]
    tensors = []
    for value in recurrent_states:
        if not isinstance(value, Tensor) or tuple(value.shape) != (1, batch, model.config.d_model):
            raise ValueError("stream recurrent tensor shape mismatch")
        tensors.append(value.detach().cpu().contiguous())
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    torch.save({
        "model_type": model.model_type,
        "config": asdict(model.config),
        "model_sha256": native_language_model_sha256(model),
        "position": position,
        "next_logits": logits.detach().cpu().contiguous(),
        "recurrent_states": tensors,
    }, temporary)
    temporary.replace(target)


def load_native_language_stream_state(
    model: NativeClassiangLanguageModel, path: str | Path, *, map_location: str = "cpu"
) -> dict[str, object]:
    """Load and validate a stream state against the exact model configuration."""
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if payload.get("model_type") != model.model_type:
        raise ValueError("stream state model type mismatch")
    if payload.get("config") != asdict(model.config):
        raise ValueError("stream state model configuration mismatch")
    if payload.get("model_sha256") != native_language_model_sha256(model):
        raise ValueError("stream state model weights fingerprint mismatch")
    position = payload.get("position")
    logits = payload.get("next_logits")
    states = payload.get("recurrent_states")
    if isinstance(position, bool) or not isinstance(position, int) or position < 0:
        raise ValueError("stream state position is invalid")
    if not isinstance(logits, Tensor) or logits.ndim != 2:
        raise ValueError("stream state logits are invalid")
    if tuple(logits.shape[1:]) != (model.config.vocab_size,):
        raise ValueError("stream state vocabulary dimension mismatch")
    if not isinstance(states, list) or len(states) != len(model.blocks):
        raise ValueError("stream state recurrent layer count mismatch")
    batch = logits.shape[0]
    for value in states:
        if not isinstance(value, Tensor) or tuple(value.shape) != (1, batch, model.config.d_model):
            raise ValueError("stream state recurrent tensor shape mismatch")
    return {
        "logits": logits,
        "next_logits": logits,
        "recurrent_states": states,
        "position": position,
    }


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
