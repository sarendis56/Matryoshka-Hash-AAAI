"""Matryoshka hash retriever: encoder, pooler, linear hash head and optional code adaptor.

tanh and sign are elementwise, so every bit prefix of the full code is itself a code
and one forward pass yields all widths.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn
from transformers import AutoModel

from mhr.base.hf import load_transformers_component


class MeanPooler(nn.Module):
    def forward(self, token_embeddings: Tensor, attention_mask: Tensor) -> Tensor:
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        summed = torch.sum(token_embeddings * mask, dim=1)
        return summed / torch.clamp(mask.sum(dim=1), min=1e-9)


class CLSPooler(nn.Module):
    """First-token pooling, as used by BGE."""

    def forward(self, token_embeddings: Tensor, attention_mask: Tensor) -> Tensor:  # noqa: ARG002
        return token_embeddings[:, 0]


class ResidualCodeAdaptor(nn.Module):
    """Zero-initialized residual MLP over fixed-width binary-head logits.

    The adaptor starts as the identity map so loading a fixed-width teacher
    preserves its codes exactly at step zero. A single adapted 256-logit vector
    is sliced into every nested prefix; documents are still hard-signed only
    after this transformation.
    """

    def __init__(self, code_bits: int, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(code_bits)
        self.fc1 = nn.Linear(code_bits, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, code_bits)
        self.act = nn.GELU()
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, logits: Tensor) -> Tensor:
        residual = self.fc2(self.act(self.fc1(self.norm(logits))))
        return cast(Tensor, logits + residual)


class ResidualCodeAdaptorCascade(nn.Sequential):
    def __init__(
        self,
        code_bits: int,
        hidden_dim: int,
        depth: int,
    ) -> None:
        if depth < 2:
            raise ValueError("a residual adaptor cascade requires depth >= 2")
        super().__init__(
            *(ResidualCodeAdaptor(code_bits, hidden_dim) for _ in range(depth))
        )


class MatryoshkaHashRetriever(nn.Module):
    def __init__(
        self,
        encoder_name: str,
        code_bits: int,
        granularities: list[int],
        *,
        pooling: str = "cls",
        code_adaptor_type: str = "none",
        code_adaptor_hidden_dim: int | None = None,
        code_adaptor_depth: int = 2,
        hf_cache_dir: str | None = None,
        hf_local_files_only: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = load_transformers_component(
            AutoModel.from_pretrained,
            encoder_name,
            cache_dir=hf_cache_dir,
            local_files_only=hf_local_files_only,
        )
        self.pooler: nn.Module = CLSPooler() if pooling == "cls" else MeanPooler()
        self.binary_head = nn.Linear(int(self.encoder.config.hidden_size), code_bits)
        self.granularities = list(granularities)
        hidden_dim = code_adaptor_hidden_dim or code_bits
        self.code_adaptor: nn.Module = nn.Identity()
        if code_adaptor_type == "residual_mlp":
            self.code_adaptor = ResidualCodeAdaptor(code_bits, hidden_dim)
        elif code_adaptor_type == "residual_mlp_cascade":
            self.code_adaptor = ResidualCodeAdaptorCascade(code_bits, hidden_dim, code_adaptor_depth)

    def encode(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        trainable = any(p.requires_grad for p in self.encoder.parameters())
        with torch.set_grad_enabled(trainable and torch.is_grad_enabled()):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            emb = self.pooler(cast(Tensor, out.last_hidden_state), attention_mask)
        return emb if trainable else emb.detach()

    def base_binary_logits(self, pooled_emb: Tensor) -> Tensor:
        """Head output before code adaptation (the Stage I code)."""
        return cast(Tensor, self.binary_head(pooled_emb))

    def encode_with_binary_logits(
        self, input_ids: Tensor, attention_mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        emb = self.encode(input_ids=input_ids, attention_mask=attention_mask)
        z_f = nn.functional.normalize(emb, p=2, dim=-1)
        return emb, self.code_adaptor(self.base_binary_logits(emb)), z_f

    @staticmethod
    def hard_hash_from_logits(z_b: Tensor) -> Tensor:
        return torch.where(z_b >= 0, torch.ones_like(z_b), -torch.ones_like(z_b))
