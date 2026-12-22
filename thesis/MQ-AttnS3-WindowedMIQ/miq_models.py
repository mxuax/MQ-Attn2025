"""S3Rec model with paper-aligned windowed dummy-item MIQ attention."""

from pathlib import Path
import sys

import torch
import torch.nn as nn

LEGACY_ROOT = Path(__file__).resolve().parent.parent / "MQ-AttnS3"
if str(LEGACY_ROOT) not in sys.path:
    sys.path.insert(0, str(LEGACY_ROOT))

from models import S3RecModel
from miq_modules import WindowedMIQEncoder, build_repeated_current_query_ids, build_window_query_ids


class WindowedMIQS3RecModel(S3RecModel):
    """S3Rec whose MIQ queries are distinct window items, not projections only.

    The standard item vocabulary remains ``[0, base_item_size)``. The final
    ``num_queries - 1`` rows in ``item_embeddings`` are reserved exclusively
    for learnable dummy query tokens and are never recommendation candidates.
    """

    def __init__(self, args):
        super().__init__(args)
        if args.num_queries < 2:
            raise ValueError("Windowed MIQ requires num_queries >= 2; use legacy S3Rec for one query.")

        self.base_item_size = args.item_size
        self.dummy_start = args.item_size
        self.num_dummy_items = args.num_queries - 1
        self.item_embeddings = nn.Embedding(
            args.item_size + self.num_dummy_items,
            args.hidden_size,
            padding_idx=0,
        )
        self.item_encoder = WindowedMIQEncoder(args)
        self.item_embeddings.weight.data.normal_(mean=0.0, std=args.initializer_range)
        self.item_embeddings.weight.data[0].zero_()
        self.item_encoder.apply(self.init_weights)
        self.query_construction = getattr(args, "query_construction", "window")

    @property
    def candidate_item_embeddings(self):
        """Embedding rows for real items, padding, and the original mask ID only."""

        return self.item_embeddings.weight[: self.base_item_size]

    def build_query_states(self, input_ids):
        """Embed target-time-aligned window query IDs as ``[B, T, Q, H]``."""

        builder = (
            build_repeated_current_query_ids
            if getattr(self, "query_construction", "window") == "repeat_current"
            else build_window_query_ids
        )
        query_ids = builder(input_ids, self.args.num_queries, self.dummy_start)
        sequence_length = input_ids.size(1)
        positions = torch.arange(sequence_length, device=input_ids.device).view(1, sequence_length, 1)
        positions = positions.expand(input_ids.size(0), -1, self.args.num_queries)
        query_states = self.item_embeddings(query_ids) + self.position_embeddings(positions)
        return self.dropout(self.LayerNorm(query_states))

    def encode_last_hidden(self, item_ids):
        return self._encode(item_ids, causal=False)[:, -1, :]

    def _encode(self, input_ids, causal, query_input_ids=None, return_query_contexts=False):
        """Encode backbone and MIQ query streams.

        ``query_input_ids`` permits inference-only counterfactual mixing:
        backbone K/V states use ``input_ids`` while MIQ query states use the
        separately supplied, time-aligned IDs. Defaults preserve training and
        existing inference behaviour. When requested, final query contexts are
        returned as ``[B, T, Q, H]`` alongside the encoded sequence.
        """
        query_input_ids = input_ids if query_input_ids is None else query_input_ids
        if query_input_ids.shape != input_ids.shape:
            raise ValueError("query_input_ids must have the same [B, T] shape as input_ids.")
        sequence_embeddings = self.add_position_embedding(input_ids)
        query_states = self.build_query_states(query_input_ids)
        padding_mask = (input_ids == 0).to(dtype=sequence_embeddings.dtype) * -10000.0

        if causal:
            sequence_length = input_ids.size(1)
            causal_mask = torch.triu(
                torch.ones((sequence_length, sequence_length), device=input_ids.device),
                diagonal=1,
            )
            causal_mask = causal_mask.to(dtype=sequence_embeddings.dtype) * -10000.0
            attention_mask = padding_mask[:, None, None, :] + causal_mask[None, None, :, :]
        else:
            attention_mask = padding_mask[:, None, None, :]

        encoded = self.item_encoder(
            sequence_embeddings,
            query_states,
            attention_mask,
            output_all_encoded_layers=True,
            return_query_states=return_query_contexts,
        )
        if return_query_contexts:
            encoded_layers, final_query_contexts = encoded
            return encoded_layers[-1], final_query_contexts
        return encoded[-1]

    def finetune(self, input_ids):
        """Causal next-item sequence encoding with paper-aligned MIQ queries."""

        return self._encode(input_ids, causal=True)

    def finetune_counterfactual(self, backbone_input_ids, query_input_ids):
        """Causal inference with independently supplied backbone/query inputs."""
        return self._encode(backbone_input_ids, causal=True, query_input_ids=query_input_ids)

    def finetune_with_query_contexts(self, input_ids, query_input_ids=None):
        """Return causal sequence output and final ``[B,T,Q,H]`` MIQ contexts."""
        return self._encode(
            input_ids,
            causal=True,
            query_input_ids=query_input_ids,
            return_query_contexts=True,
        )

    def pretrain(
        self,
        attributes,
        masked_item_sequence,
        pos_items,
        neg_items,
        masked_segment_sequence,
        pos_segment,
        neg_segment,
    ):
        """Original S3Rec objectives, with windowed MIQ used in every encoder call."""

        sequence_output = self._encode(masked_item_sequence, causal=False)
        attribute_embeddings = self.attribute_embeddings.weight

        aap_score = self.associated_attribute_prediction(sequence_output, attribute_embeddings)
        aap_loss = self.criterion(aap_score, attributes.view(-1, self.args.attribute_size).float())
        aap_mask = (masked_item_sequence != self.args.mask_id).float() * (masked_item_sequence != 0).float()
        aap_loss = torch.sum(aap_loss * aap_mask.flatten().unsqueeze(-1))

        pos_item_embeddings = self.item_embeddings(pos_items)
        neg_item_embeddings = self.item_embeddings(neg_items)
        pos_score = self.masked_item_prediction(sequence_output, pos_item_embeddings)
        neg_score = self.masked_item_prediction(sequence_output, neg_item_embeddings)
        mip_distance = torch.sigmoid(pos_score - neg_score)
        mip_loss = self.criterion(mip_distance, torch.ones_like(mip_distance, dtype=torch.float32))
        mip_loss = torch.sum(mip_loss * (masked_item_sequence == self.args.mask_id).float().flatten())

        map_score = self.masked_attribute_prediction(sequence_output, attribute_embeddings)
        map_loss = self.criterion(map_score, attributes.view(-1, self.args.attribute_size).float())
        map_loss = torch.sum(
            map_loss * (masked_item_sequence == self.args.mask_id).float().flatten().unsqueeze(-1)
        )

        sp_loss = self.compute_sp_loss(
            masked_segment_sequence, pos_segment, neg_segment, sequence_output
        )

        return aap_loss, mip_loss, map_loss, sp_loss

    def load_legacy_backbone(self, checkpoint_path, map_location="cpu"):
        """Warm-start shape-compatible parameters from a legacy projection-MQ checkpoint.

        This is intentionally non-strict: the old model has no dummy-token
        rows and its attention saw same-item projected queries. A warm start is
        useful for ablation, but a paper-aligned pretraining run remains the
        primary experiment.
        """

        legacy_state = torch.load(checkpoint_path, map_location=map_location)
        current_state = self.state_dict()
        transferable = {
            key: value
            for key, value in legacy_state.items()
            if key in current_state and value.shape == current_state[key].shape
        }
        if "item_embeddings.weight" in legacy_state:
            rows = min(self.base_item_size, legacy_state["item_embeddings.weight"].size(0))
            current_state["item_embeddings.weight"][:rows] = legacy_state["item_embeddings.weight"][:rows]
        current_state.update(transferable)
        self.load_state_dict(current_state, strict=True)
        return {
            "transferred_keys": len(transferable),
            "dummy_rows_initialized": self.num_dummy_items,
        }
