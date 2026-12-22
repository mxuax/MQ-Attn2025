"""Training adapters that exclude dummy query tokens from recommendation scores."""

from pathlib import Path
import sys

import torch
import torch.nn as nn

LEGACY_ROOT = Path(__file__).resolve().parent.parent / "MQ-AttnS3"
if str(LEGACY_ROOT) not in sys.path:
    sys.path.insert(0, str(LEGACY_ROOT))

from trainers import FinetuneTrainer


class WindowedMIQFinetuneTrainer(FinetuneTrainer):
    """S3Rec finetune trainer for ``WindowedMIQS3RecModel``.

    The inherited evaluation pipeline remains unchanged except that dummy
    item embeddings are removed from full-softmax training and ranking.
    """

    def cce_loss(self, seq_out, target_pos):
        positive_mask = target_pos.gt(0)
        sequence_mask = positive_mask.unsqueeze(-1).expand_as(seq_out)
        labels = target_pos.masked_select(positive_mask)
        representations = seq_out.masked_select(sequence_mask).view(-1, self.args.hidden_size)
        logits = torch.matmul(representations, self.model.candidate_item_embeddings.transpose(0, 1))
        return nn.CrossEntropyLoss()(logits, labels)

    def predict_full(self, seq_out):
        return torch.matmul(seq_out, self.model.candidate_item_embeddings.transpose(0, 1))
