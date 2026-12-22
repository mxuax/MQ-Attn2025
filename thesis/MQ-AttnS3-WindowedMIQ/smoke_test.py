"""Fast, data-free checks for the windowed dummy-item MIQ implementation."""

from types import SimpleNamespace

import torch

from miq_models import WindowedMIQS3RecModel
from miq_modules import build_window_query_ids


def make_args():
    return SimpleNamespace(
        item_size=32,
        attribute_size=4,
        hidden_size=8,
        max_seq_length=6,
        num_hidden_layers=2,
        num_attention_heads=2,
        hidden_act="gelu",
        attention_probs_dropout_prob=0.0,
        hidden_dropout_prob=0.0,
        initializer_range=0.02,
        num_queries=3,
        mask_id=31,
        cuda_condition=False,
    )


def main():
    args = make_args()
    sequence = torch.tensor([[0, 0, 4, 5, 6, 7]])
    query_ids = build_window_query_ids(sequence, args.num_queries, args.item_size)
    expected = torch.tensor([[[0, 0, 0], [0, 0, 0], [4, 32, 33], [5, 4, 33], [6, 5, 4], [7, 6, 5]]])
    assert torch.equal(query_ids, expected), (query_ids, expected)

    model = WindowedMIQS3RecModel(args).eval()
    with torch.no_grad():
        output = model.finetune(sequence)
    assert output.shape == (1, args.max_seq_length, args.hidden_size)
    assert torch.isfinite(output).all()
    assert model.candidate_item_embeddings.shape[0] == args.item_size
    assert model.item_embeddings.weight.shape[0] == args.item_size + args.num_queries - 1

    model.train()
    attributes = torch.zeros((1, args.max_seq_length, args.attribute_size), dtype=torch.long)
    masked_sequence = torch.tensor([[0, 0, 4, args.mask_id, 6, args.mask_id]])
    positives = torch.tensor([[0, 0, 4, 5, 6, 7]])
    negatives = torch.tensor([[0, 0, 8, 9, 10, 11]])
    losses = model.pretrain(
        attributes,
        masked_sequence,
        positives,
        negatives,
        masked_sequence,
        positives,
        negatives,
    )
    assert all(torch.isfinite(loss) for loss in losses)
    print("Windowed MIQ smoke test passed.")


if __name__ == "__main__":
    main()
