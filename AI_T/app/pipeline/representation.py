"""Safe serialization, integrity verification, and caching of encoder representations.

Uses safetensors + JSON metadata sidecars exclusively (never pickle or unsafe torch.load).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from app.core.exceptions import (
    RepresentationIntegrityError,
    RepresentationNotFoundError,
)

logger = logging.getLogger(__name__)

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")


def compute_tensor_sha256(tensor: torch.Tensor) -> str:
    """Compute a deterministic SHA-256 digest of a tensor's raw bytes and shape/dtype."""
    cpu_contig = tensor.detach().cpu().contiguous()
    # Convert to uint8 view without copying when possible; float32/int64 safe.
    raw = cpu_contig.view(torch.uint8).numpy().tobytes()
    h = hashlib.sha256()
    h.update(str(tuple(cpu_contig.shape)).encode("ascii"))
    h.update(str(cpu_contig.dtype).encode("ascii"))
    h.update(raw)
    return h.hexdigest()


@dataclass
class RepresentationMetadata:
    """Serializable metadata describing an encoded hidden-state bundle."""

    representation_id: str
    created_at: str
    batch_size: int
    sequence_length: int
    hidden_dim: int
    dtype: str
    encoder_model: str
    encoder_version: str
    tokenizer_name: str
    vocab_size: int
    input_chars: int
    attention_token_count: int
    hidden_states_sha256: str
    attention_mask_sha256: str
    encoder_latency_ms: float
    task_type: str | None = None
    modality: str = "text"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RepresentationMetadata":
        return cls(
            representation_id=str(data["representation_id"]),
            created_at=str(data["created_at"]),
            batch_size=int(data["batch_size"]),
            sequence_length=int(data["sequence_length"]),
            hidden_dim=int(data["hidden_dim"]),
            dtype=str(data["dtype"]),
            encoder_model=str(data["encoder_model"]),
            encoder_version=str(data.get("encoder_version", "1.0.0")),
            tokenizer_name=str(data.get("tokenizer_name", "")),
            vocab_size=int(data.get("vocab_size", 0)),
            input_chars=int(data.get("input_chars", 0)),
            attention_token_count=int(data.get("attention_token_count", 0)),
            hidden_states_sha256=str(data["hidden_states_sha256"]),
            attention_mask_sha256=str(data["attention_mask_sha256"]),
            encoder_latency_ms=float(data.get("encoder_latency_ms", 0.0)),
            task_type=data.get("task_type"),
            modality=str(data.get("modality", "text")),
            extra=dict(data.get("extra") or {}),
        )


@dataclass
class EncodedRepresentation:
    """Container holding CPU-detached encoder hidden states, mask, and metadata."""

    last_hidden_state: torch.Tensor
    attention_mask: torch.Tensor
    metadata: RepresentationMetadata
    input_ids: torch.Tensor | None = None
    pooled_output: torch.Tensor | None = None

    def validate(self, *, verify_checksum: bool = False) -> None:
        """Validate tensor ranks, shapes, dtypes, and optional SHA-256 digests."""
        if self.last_hidden_state.ndim != 3:
            raise RepresentationIntegrityError(
                f"Expected 3D hidden states (B, S, H), got shape {tuple(self.last_hidden_state.shape)}."
            )
        if self.attention_mask.ndim != 2:
            raise RepresentationIntegrityError(
                f"Expected 2D attention mask (B, S), got shape {tuple(self.attention_mask.shape)}."
            )
        b, s, h = self.last_hidden_state.shape
        if self.attention_mask.shape != (b, s):
            raise RepresentationIntegrityError(
                f"Attention mask shape {tuple(self.attention_mask.shape)} "
                f"does not match hidden states ({b}, {s})."
            )
        if not torch.isfinite(self.last_hidden_state).all():
            raise RepresentationIntegrityError("Encoded hidden states contain NaN or Inf values.")

        if (b, s, h) != (
            self.metadata.batch_size,
            self.metadata.sequence_length,
            self.metadata.hidden_dim,
        ):
            raise RepresentationIntegrityError(
                "Encoded tensor shape does not match metadata.",
                details={
                    "tensor_shape": [b, s, h],
                    "metadata_shape": [
                        self.metadata.batch_size,
                        self.metadata.sequence_length,
                        self.metadata.hidden_dim,
                    ],
                },
            )

        if verify_checksum:
            actual_hs = compute_tensor_sha256(self.last_hidden_state)
            if actual_hs != self.metadata.hidden_states_sha256:
                raise RepresentationIntegrityError(
                    "Hidden states checksum mismatch; stored representation may be corrupted."
                )
            actual_mask = compute_tensor_sha256(self.attention_mask)
            if actual_mask != self.metadata.attention_mask_sha256:
                raise RepresentationIntegrityError(
                    "Attention mask checksum mismatch; stored representation may be corrupted."
                )

    def to_device(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return hidden states and attention mask moved to the target device."""
        return (
            self.last_hidden_state.to(device=device),
            self.attention_mask.to(device=device),
        )


def build_encoded_representation(
    *,
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    encoder_model: str,
    encoder_version: str,
    tokenizer_name: str,
    vocab_size: int,
    input_chars: int,
    encoder_latency_ms: float,
    input_ids: torch.Tensor | None = None,
    pooled_output: torch.Tensor | None = None,
    task_type: str | None = None,
    modality: str = "text",
    extra: dict[str, Any] | None = None,
    representation_id: str | None = None,
) -> EncodedRepresentation:
    """Create a validated CPU-detached EncodedRepresentation with SHA-256 checksums."""
    hs_cpu = last_hidden_state.detach().cpu().contiguous()
    mask_cpu = attention_mask.detach().cpu().to(torch.int64).contiguous()
    ids_cpu = input_ids.detach().cpu().to(torch.int64).contiguous() if input_ids is not None else None
    pooled_cpu = pooled_output.detach().cpu().contiguous() if pooled_output is not None else None

    if hs_cpu.ndim != 3:
        raise RepresentationIntegrityError(f"Expected 3D hidden states, got {tuple(hs_cpu.shape)}.")

    rep_id = representation_id or f"rep_{uuid.uuid4().hex[:20]}"
    b, s, h = hs_cpu.shape
    metadata = RepresentationMetadata(
        representation_id=rep_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        batch_size=b,
        sequence_length=s,
        hidden_dim=h,
        dtype=str(hs_cpu.dtype).replace("torch.", ""),
        encoder_model=encoder_model,
        encoder_version=encoder_version,
        tokenizer_name=tokenizer_name,
        vocab_size=vocab_size,
        input_chars=input_chars,
        attention_token_count=int(mask_cpu.sum().item()),
        hidden_states_sha256=compute_tensor_sha256(hs_cpu),
        attention_mask_sha256=compute_tensor_sha256(mask_cpu),
        encoder_latency_ms=round(float(encoder_latency_ms), 3),
        task_type=task_type,
        modality=modality,
        extra=dict(extra or {}),
    )
    rep = EncodedRepresentation(
        last_hidden_state=hs_cpu,
        attention_mask=mask_cpu,
        metadata=metadata,
        input_ids=ids_cpu,
        pooled_output=pooled_cpu,
    )
    rep.validate(verify_checksum=False)
    return rep


class RepresentationStore:
    """Thread-safe LRU memory cache backed by safe safetensors disk persistence."""

    def __init__(
        self,
        store_dir: Path,
        *,
        max_cache_size: int = 128,
        ttl_seconds: int = 3600,
        persist_to_disk: bool = True,
    ) -> None:
        self.store_dir = Path(store_dir).resolve()
        self.max_cache_size = max(1, int(max_cache_size))
        self.ttl_seconds = max(0, int(ttl_seconds))
        self.persist_to_disk = persist_to_disk
        self._lock = threading.RLock()
        self._cache: OrderedDict[str, tuple[float, EncodedRepresentation]] = OrderedDict()

        if self.persist_to_disk:
            self.store_dir.mkdir(parents=True, exist_ok=True)

    def _validate_id(self, representation_id: str) -> str:
        rep_id = (representation_id or "").strip()
        if not _SAFE_ID_RE.match(rep_id):
            raise RepresentationIntegrityError(
                f"Invalid representation ID format: '{representation_id}'."
            )
        return rep_id

    def _paths(self, representation_id: str) -> tuple[Path, Path]:
        rep_id = self._validate_id(representation_id)
        tensor_path = (self.store_dir / f"{rep_id}.safetensors").resolve()
        meta_path = (self.store_dir / f"{rep_id}.json").resolve()
        if tensor_path.parent != self.store_dir or meta_path.parent != self.store_dir:
            raise RepresentationIntegrityError("Representation path traversal blocked.")
        return tensor_path, meta_path

    def save(self, rep: EncodedRepresentation) -> RepresentationMetadata:
        """Validate, cache, and safely persist an EncodedRepresentation."""
        rep.validate(verify_checksum=False)
        rep_id = self._validate_id(rep.metadata.representation_id)
        now = time.time()

        with self._lock:
            self._cache[rep_id] = (now, rep)
            self._cache.move_to_end(rep_id)
            while len(self._cache) > self.max_cache_size:
                self._cache.popitem(last=False)

            if self.persist_to_disk:
                self.store_dir.mkdir(parents=True, exist_ok=True)
                tensor_path, meta_path = self._paths(rep_id)
                tensors: dict[str, torch.Tensor] = {
                    "last_hidden_state": rep.last_hidden_state.contiguous(),
                    "attention_mask": rep.attention_mask.contiguous(),
                }
                if rep.input_ids is not None:
                    tensors["input_ids"] = rep.input_ids.contiguous()
                if rep.pooled_output is not None:
                    tensors["pooled_output"] = rep.pooled_output.contiguous()
                tmp_tensor = tensor_path.with_suffix(".safetensors.tmp")
                tmp_meta = meta_path.with_suffix(".json.tmp")
                save_file(tensors, str(tmp_tensor))
                tmp_meta.write_text(json.dumps(rep.metadata.to_dict(), indent=2), encoding="utf-8")
                tmp_tensor.replace(tensor_path)
                tmp_meta.replace(meta_path)

        return rep.metadata

    def _is_expired(self, saved_ts: float) -> bool:
        if self.ttl_seconds <= 0:
            return False
        return (time.time() - saved_ts) > self.ttl_seconds

    def load(
        self,
        representation_id: str,
        *,
        verify_checksum: bool = True,
    ) -> EncodedRepresentation:
        """Retrieve an EncodedRepresentation from cache or disk with integrity checks."""
        rep_id = self._validate_id(representation_id)
        with self._lock:
            cached = self._cache.get(rep_id)
            if cached is not None:
                saved_ts, rep = cached
                if not self._is_expired(saved_ts):
                    self._cache.move_to_end(rep_id)
                    return rep
                self._cache.pop(rep_id, None)

            if not self.persist_to_disk:
                raise RepresentationNotFoundError(
                    f"Encoded representation '{rep_id}' not found in cache."
                )

            tensor_path, meta_path = self._paths(rep_id)
            if not tensor_path.exists() or not meta_path.exists():
                raise RepresentationNotFoundError(
                    f"Encoded representation '{rep_id}' was not found."
                )

            if self._is_expired(meta_path.stat().st_mtime):
                self.delete(rep_id)
                raise RepresentationNotFoundError(
                    f"Encoded representation '{rep_id}' has expired."
                )

            try:
                meta = RepresentationMetadata.from_dict(
                    json.loads(meta_path.read_text(encoding="utf-8"))
                )
                tensors = load_file(str(tensor_path), device="cpu")
            except Exception as exc:
                raise RepresentationIntegrityError(
                    f"Failed to deserialize representation '{rep_id}': {exc}"
                ) from exc

            if "last_hidden_state" not in tensors or "attention_mask" not in tensors:
                raise RepresentationIntegrityError(
                    f"Representation '{rep_id}' is missing required tensors."
                )

            rep = EncodedRepresentation(
                last_hidden_state=tensors["last_hidden_state"],
                attention_mask=tensors["attention_mask"],
                metadata=meta,
                input_ids=tensors.get("input_ids"),
                pooled_output=tensors.get("pooled_output"),
            )
            rep.validate(verify_checksum=verify_checksum)

            self._cache[rep_id] = (time.time(), rep)
            self._cache.move_to_end(rep_id)
            while len(self._cache) > self.max_cache_size:
                self._cache.popitem(last=False)
            return rep

    def get_metadata(self, representation_id: str) -> RepresentationMetadata:
        """Return metadata for a stored representation without moving tensors to GPU."""
        rep = self.load(representation_id, verify_checksum=False)
        return rep.metadata

    def delete(self, representation_id: str) -> bool:
        """Delete a representation from both cache and disk."""
        rep_id = self._validate_id(representation_id)
        removed = False
        with self._lock:
            if rep_id in self._cache:
                self._cache.pop(rep_id, None)
                removed = True
            if self.persist_to_disk:
                tensor_path, meta_path = self._paths(rep_id)
                for path in (tensor_path, meta_path):
                    if path.exists():
                        path.unlink(missing_ok=True)
                        removed = True
        return removed

    def stats(self) -> dict[str, Any]:
        """Return lightweight cache and persistence stats."""
        with self._lock:
            disk_count = 0
            if self.persist_to_disk and self.store_dir.exists():
                disk_count = sum(1 for _ in self.store_dir.glob("*.safetensors"))
            return {
                "cached_count": len(self._cache),
                "max_cache_size": self.max_cache_size,
                "persist_to_disk": self.persist_to_disk,
                "disk_count": disk_count,
                "ttl_seconds": self.ttl_seconds,
                "store_dir": str(self.store_dir),
            }
