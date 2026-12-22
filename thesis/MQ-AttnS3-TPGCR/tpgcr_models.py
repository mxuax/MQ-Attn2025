"""Accuracy-oriented Terminal-Preserving Gated Context Residual for S3Rec."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import S3RecModel
from modules import LayerNorm


class PrecedingContextAggregator(nn.Module):
    """Pool up to ``q-1`` preceding causal hidden states, never the terminal."""

    def __init__(self, hidden_size: int, aggregator: str):
        super().__init__()
        if aggregator not in {"attention", "mean"}:
            raise ValueError(f"Unsupported context aggregator: {aggregator}")
        self.aggregator = aggregator
        if aggregator == "attention":
            self.key = nn.Linear(hidden_size, hidden_size)
            self.score = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, q_term, preceding_states, preceding_mask):
        """Return ``q_ctx [B,T,H]`` and ``has_context [B,T,1]``."""
        has_context = preceding_mask.any(dim=-1, keepdim=True)
        if self.aggregator == "mean":
            weights = preceding_mask.to(dtype=preceding_states.dtype)
            q_ctx = (preceding_states * weights.unsqueeze(-1)).sum(dim=-2)
            q_ctx = q_ctx / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        else:
            # Keep q_ctx terminal-independent: q_term is only used later by
            # the gate, never by the preceding-context aggregation itself.
            logits = self.score(torch.tanh(self.key(preceding_states))).squeeze(-1)
            logits = logits.masked_fill(~preceding_mask, -torch.inf)
            weights = torch.softmax(logits, dim=-1)
            weights = torch.where(has_context, weights, torch.zeros_like(weights))
            q_ctx = torch.sum(preceding_states * weights.unsqueeze(-1), dim=-2)
        return q_ctx * has_context.to(dtype=q_ctx.dtype), has_context


class GatedContextResidual(nn.Module):
    """Terminal-preserving residual: ``q + alpha * gate * W(context)``."""

    def __init__(self, args):
        super().__init__()
        hidden_size = args.hidden_size
        self.context = PrecedingContextAggregator(hidden_size, args.context_aggregator)
        self.context_projection = nn.Linear(hidden_size, hidden_size)
        self.context_norm = LayerNorm(hidden_size, eps=1e-12) if args.context_residual_use_layernorm else nn.Identity()
        gate_hidden_size = args.context_gate_hidden_size or hidden_size
        self.gate = nn.Sequential(
            nn.Linear(hidden_size * 4, gate_hidden_size),
            nn.GELU(),
            nn.Dropout(args.context_gate_dropout),
            nn.Linear(gate_hidden_size, 1),
        )
        self.disable_gate = args.disable_context_gate
        self.alpha = nn.Parameter(torch.tensor(float(args.context_residual_alpha_init)))
        self.alpha.requires_grad_(not args.context_residual_fixed_alpha)

    def forward(self, q_term, preceding_states, preceding_mask):
        q_ctx, has_context = self.context(q_term, preceding_states, preceding_mask)
        delta = self.context_norm(self.context_projection(q_ctx))
        if self.disable_gate:
            gate = torch.ones_like(has_context, dtype=q_term.dtype)
        else:
            gate_input = torch.cat((q_term, q_ctx, q_term * q_ctx, (q_term - q_ctx).abs()), dim=-1)
            gate = torch.sigmoid(self.gate(gate_input))
        gate = gate * has_context.to(dtype=gate.dtype)
        residual = self.alpha * gate * delta
        return q_term + residual, gate, residual, has_context


class TPGCRS3RecModel(S3RecModel):
    """S3Rec with an optional, terminal-preserving preceding-context residual."""

    def __init__(self, args):
        super().__init__(args)
        self.use_gated_context_residual = args.use_gated_context_residual
        self.context_window_size = args.context_window_size
        if self.context_window_size < 2:
            raise ValueError("context_window_size must include terminal and be at least two.")
        self.gcr = GatedContextResidual(args)
        self.gcr.apply(self.init_weights)
        self._diagnostic_batches = []

    def load_q1_checkpoint(self, checkpoint_path, map_location="cpu"):
        """Warm-start matching q1 weights while preserving newly initialized GCR."""
        source = torch.load(checkpoint_path, map_location=map_location)
        current = self.state_dict()
        transferable = {key: value for key, value in source.items() if key in current and current[key].shape == value.shape}
        skipped = sorted(set(source) - set(transferable))
        current.update(transferable)
        self.load_state_dict(current, strict=True)
        return {"transferred_keys": len(transferable), "skipped_source_keys": skipped}

    def _preceding_window(self, hidden_states, input_ids):
        """Build left-padded preceding windows ``[B,T,q-1,H]`` and validity mask."""
        width = self.context_window_size - 1
        contexts, masks = [], []
        for offset in range(width, 0, -1):
            contexts.append(F.pad(hidden_states[:, :-offset, :], (0, 0, offset, 0)))
            masks.append(F.pad(input_ids[:, :-offset].gt(0), (offset, 0), value=False))
        return torch.stack(contexts, dim=-2), torch.stack(masks, dim=-1)

    def reset_gcr_diagnostics(self):
        self._diagnostic_batches = []

    def gcr_diagnostics(self, reset=False):
        if not self._diagnostic_batches:
            return None
        summary = {
            key: float(sum(batch[key] for batch in self._diagnostic_batches) / len(self._diagnostic_batches))
            for key in self._diagnostic_batches[0]
        }
        summary["alpha"] = float(self.gcr.alpha.detach())
        if reset:
            self.reset_gcr_diagnostics()
        return summary

    def finetune(self, input_ids):
        q_term = super().finetune(input_ids)
        if not self.use_gated_context_residual:
            return q_term
        preceding_states, preceding_mask = self._preceding_window(q_term, input_ids)
        q_final, gate, residual, has_context = self.gcr(q_term, preceding_states, preceding_mask)
        valid = has_context.squeeze(-1)
        if valid.any():
            residual_norm = residual.norm(dim=-1)
            ratio = residual_norm / q_term.norm(dim=-1).clamp_min(1e-8)
            selected_gate = gate.squeeze(-1)[valid]
            self._diagnostic_batches.append(
                {
                    "mean_gate": float(selected_gate.detach().mean()),
                    "std_gate": float(selected_gate.detach().std(unbiased=False)),
                    "frac_gate_lt_0.1": float((selected_gate.detach() < 0.1).float().mean()),
                    "frac_gate_gt_0.9": float((selected_gate.detach() > 0.9).float().mean()),
                    "mean_residual_norm": float(residual_norm[valid].detach().mean()),
                    "mean_residual_ratio": float(ratio[valid].detach().mean()),
                }
            )
        return q_final
