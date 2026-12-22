# Windowed Dummy-Item MIQ-S3Rec

This independent implementation fixes the mechanism gap in the legacy
`MQ-AttnS3` project without modifying its source files or checkpoints.

At every valid timestep `t`, it builds query sources
`[s_t, s_{t-1}, ..., s_{t-m+1}]`. Missing history at the beginning of a
sequence is replaced by distinct learnable dummy-item embeddings. The original
sequence remains the shared key/value source. Therefore, queries differ by
their source items as required by Section 2.2 of the paper, rather than only
by different linear projections of the same item embedding.

## Layout

- `miq_modules.py`: window/dummy query construction and MIQ encoder.
- `miq_models.py`: S3Rec-compatible pretraining and causal finetuning model.
- `miq_trainer.py`: CCE/full-sort adapter that excludes dummy IDs from items
  that can be recommended.
- `run_pretrain.py`: independent pretraining entry point.
- `run_finetune.py`: independent finetuning and full-sort evaluation entry
  point.
- `smoke_test.py`: data-free shape, dummy-window, and finite-value checks.

## Validation

```powershell
cd thesis/MQ-AttnS3-WindowedMIQ
python smoke_test.py
```

## Training

Pretrain a paper-aligned model from scratch:

```powershell
python run_pretrain.py --data_name LastFM --num_queries 5 --hidden_size 128 --pre_epochs 700
```

Finetune a matching Windowed MIQ checkpoint:

```powershell
python run_finetune.py --data_name LastFM --num_queries 5 --hidden_size 128 `
  --windowed_pretrained_path output\pretrain\LastFM\...\epoch-700.pt
```

For a controlled ablation, a legacy projection-MQ checkpoint can warm-start
only shape-compatible rows and parameters:

```powershell
python run_finetune.py --data_name LastFM --num_queries 5 --hidden_size 128 `
  --legacy_checkpoint ..\MQ-AttnS3\our_model\LastFM-num_queries-5-128-epochs-700.pt
```

This warm-start is not equivalent to paper-aligned MIQ pretraining, because
the old checkpoint was trained without dummy-item window queries. Report it as
`windowed-MIQ warm-started from legacy projection-MQ`, not as a direct
reproduction of the original checkpoint.
