"""Sanity checks for pair conversion and paper-aligned MIQ queries."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from convert_s3_to_sas import parse_pair_file, parse_sequence_file, write_pair_file, write_sequence_file
from models import GRU4Rec, SASRec, SASRecWindowedMIQ, SRGNN, model_for


class Namespace:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def tiny_args(**overrides):
    values = dict(
        item_size=12,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        hidden_act="gelu",
        attention_probs_dropout_prob=0.0,
        hidden_dropout_prob=0.0,
        initializer_range=0.02,
        max_seq_length=6,
        num_queries=3,
        step=1,
        model="sasrec",
    )
    values.update(overrides)
    return Namespace(**values)


class ConvertTests(unittest.TestCase):
    def test_sequence_pair_roundtrip(self):
        rows = [(1, [1, 2, 3, 4]), (2, [5, 6, 7])]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sequence_path = tmp / "seq.txt"
            pair_path = tmp / "pair.txt"
            write_sequence_file(sequence_path, rows)
            write_pair_file(pair_path, rows)
            self.assertEqual(parse_sequence_file(sequence_path), rows)
            self.assertEqual(parse_pair_file(pair_path), rows)


class ModelTests(unittest.TestCase):
    def test_forward_shapes(self):
        args = tiny_args()
        input_ids = torch.tensor([[0, 0, 1, 2, 3, 4], [0, 5, 6, 7, 8, 9]])
        for name in ("sasrec", "sas_miq", "gru4rec", "srgnn"):
            args.model = name
            model = model_for(args)
            output = model.finetune(input_ids)
            self.assertEqual(tuple(output.shape), (2, 6, 8), msg=name)

    def test_windowed_queries_use_history_not_prefix_dummy(self):
        from miq_modules import build_window_query_ids

        input_ids = torch.tensor([[0, 0, 1, 2, 3]])
        query_ids = build_window_query_ids(input_ids, num_queries=3, dummy_start=20)
        # Current item remains query 0; previous items fill later queries.
        self.assertEqual(query_ids[0, 4].tolist(), [3, 2, 1])
        self.assertEqual(query_ids[0, 2].tolist(), [1, 20, 21])
        # Padding timesteps stay padding for every query.
        self.assertEqual(query_ids[0, 0].tolist(), [0, 0, 0])

    def test_srgnn_uses_left_padded_transitions(self):
        args = tiny_args(model="srgnn")
        model = model_for(args)
        item_seq = torch.tensor([[0, 0, 1, 2, 3, 4]])
        alias, adjacency, _, mask = model._get_slice(item_seq)
        self.assertTrue(mask[0, 2:].all().item())
        self.assertGreater(float(adjacency[0].sum()), 0.0)
        self.assertEqual(alias.shape, (1, 6))

    def test_srgnn_builds_edges_on_left_padded_sessions(self):
        args = tiny_args(model="srgnn")
        model = SRGNN(args)
        item_seq = torch.tensor([[0, 0, 1, 2, 3]])
        _, adjacency, _, _ = model._get_slice(item_seq)
        self.assertGreater(float(adjacency[0].sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
