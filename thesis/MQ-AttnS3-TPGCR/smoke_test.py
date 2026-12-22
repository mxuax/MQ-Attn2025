"""CPU sanity checks for terminal exclusion and TP-GCR near-baseline behaviour."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
LEGACY = ROOT.parent / "MQ-AttnS3"
sys.path[:0] = [str(LEGACY), str(ROOT)]

from models import S3RecModel
from tpgcr_models import TPGCRS3RecModel


def args(enabled=True):
    return argparse.Namespace(
        max_seq_length=6, max_item=20, item_size=22, mask_id=21, attribute_size=3,
        item2attribute={}, mask_p=0.2, hidden_size=8, num_hidden_layers=2,
        num_attention_heads=2, hidden_act="gelu", attention_probs_dropout_prob=0.0,
        hidden_dropout_prob=0.0, initializer_range=0.02, num_queries=1,
        cuda_condition=False, use_gated_context_residual=enabled, context_window_size=3,
        context_aggregator="attention", disable_context_gate=False,
        context_gate_hidden_size=8, context_gate_dropout=0.0,
        context_residual_alpha_init=1e-4, context_residual_fixed_alpha=False,
        context_residual_use_layernorm=True,
    )


def main():
    torch.manual_seed(7)
    enabled = TPGCRS3RecModel(args(True)).eval()
    baseline = S3RecModel(args(False)).eval()
    baseline.load_state_dict({key: value for key, value in enabled.state_dict().items() if key in baseline.state_dict()})
    disabled = TPGCRS3RecModel(args(False)).eval()
    disabled.load_state_dict(enabled.state_dict())

    inputs = torch.tensor([[0, 0, 0, 0, 0, 3], [0, 0, 0, 2, 4, 6]])
    with torch.no_grad():
        q_term = baseline.finetune(inputs)
        q_disabled = disabled.finetune(inputs)
        q_final = enabled.finetune(inputs)
    assert q_final.shape == q_term.shape
    assert torch.allclose(q_disabled, q_term, atol=1e-6), "Disabled TP-GCR changed baseline output."
    assert torch.allclose(q_final[0], q_term[0], atol=1e-6), "No-context row must have zero residual."
    assert (q_final - q_term).norm() < 0.01, "Initialization is not near baseline."

    changed_terminal = inputs.clone()
    changed_terminal[1, -1] = 7
    with torch.no_grad():
        original_hidden = baseline.finetune(inputs)
        changed_hidden = baseline.finetune(changed_terminal)
        original_preceding, original_mask = enabled._preceding_window(original_hidden, inputs)
        changed_preceding, changed_mask = enabled._preceding_window(changed_hidden, changed_terminal)
        original_ctx, _ = enabled.gcr.context(original_hidden, original_preceding, original_mask)
        changed_ctx, _ = enabled.gcr.context(changed_hidden, changed_preceding, changed_mask)
    assert torch.allclose(original_ctx[1, -1], changed_ctx[1, -1], atol=1e-6), "Context contains terminal signal."

    enabled.train()
    enabled.zero_grad()
    enabled.finetune(inputs).sum().backward()
    assert enabled.gcr.alpha.grad is not None
    assert enabled.gcr.context_projection.weight.grad is not None
    assert enabled.gcr.gate[0].weight.grad is not None
    print("TP-GCR smoke test passed: shape, no-context, disabled equivalence, terminal exclusion, and gradients.")


if __name__ == "__main__":
    main()
