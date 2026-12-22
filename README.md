# MQ-Attn / MIQ

This repository has two parts.

- `cikm-miq/` keeps the earlier MIQ implementation that was previously at the repository root (`MQ-AttnS3` and `MQ-AttnSAS`). Its original notes are in `cikm-miq/README.md`.
- `thesis/` is the implementation used for the MPhil thesis *Windowed Multi-Item-Query Attention for Long-Sequence Recommendation*. After the first definition, the method is called MIQ.

The thesis results use the corrected code in `thesis/`. The earlier `cikm-miq/MQ-AttnSAS` tree is kept for reference. It is not the thesis SAS implementation: dummy insertion, query alignment, the `m=1` baseline, and the evaluator differ from the thesis protocol.

## Layout

| Path | Role |
|---|---|
| `thesis/MQ-AttnS3/` | S3 host code and LastFM sequences used by the strict runner |
| `thesis/MQ-AttnS3-WindowedMIQ/` | MIQ window and dummy-item queries |
| `thesis/MQ-AttnS3-TPGCR/` | Auxiliary TP-GCR variant, Appendix C only |
| `thesis/MQ-AttnS3-StrictBenchmark/` | S3 pretrain, finetune, and full-catalogue evaluation |
| `thesis/MQ-AttnSAS-StrictBenchmark/` | SASRec, SAS+MIQ, GRU4Rec, and SRGNN |
| `results/` | Thesis main ranking table and the MovieLens-1M table |

Processed sequences and attribute files are included. Training checkpoints are not included. q1 is the original single-query encoder. The MIQ classes require `m >= 2`. The terminal-state multi-projection control is `--model last_fm`; that flag is not the LastFM dataset.

## Environment

The thesis runs used:

- Python 3.9.16
- PyTorch 2.0.1
- CUDA 11.8
- NumPy 1.24.3
- one NVIDIA GPU

```bash
python -m pip install -r requirements.txt
```

Install the PyTorch CUDA build that matches the machine if the default wheel is not CUDA 11.8.

## Check the code

```bash
cd thesis/MQ-AttnS3-WindowedMIQ
python smoke_test.py

cd ../MQ-AttnS3-StrictBenchmark
python smoke_test.py

cd ../MQ-AttnSAS-StrictBenchmark
python test_item_baselines.py
```

## S3 family

S3 uses item attributes, AAP/MIP/MAP/SP pretraining, then next-item finetuning. Context length is `T=50`. Hidden size 128, 2 layers, 2 heads, seed 42. The main window grid is `m` in `{2, 3, 5}`.

LastFM, Sports Long-20, and Toys Long-10: attention dropout 0.3, learning rate `5e-4`, 700 pretrain epochs.

Beauty Long-20: attention dropout 0.5, learning rate `1e-3`, pretrain batch 100, 300 pretrain epochs.

LastFM example, from `thesis/MQ-AttnS3-StrictBenchmark`:

```bash
python run_strict.py pretrain --model q1 --data_name LastFM --data_dir ../MQ-AttnS3/data --hidden_size 128 --attention_probs_dropout_prob 0.3 --lr 0.0005 --pre_epochs 700

python run_strict.py pretrain --model windowed --num_queries 5 --data_name LastFM --data_dir ../MQ-AttnS3/data --hidden_size 128 --attention_probs_dropout_prob 0.3 --lr 0.0005 --pre_epochs 700
```

Amazon files live under `thesis/MQ-AttnS3-StrictBenchmark/data/`. Example:

```bash
python run_strict.py pretrain --model windowed --num_queries 3 --data_name Amazon-Sports-Long-20-2core --data_dir data/amazon_sports_long_20_2core --hidden_size 128 --attention_probs_dropout_prob 0.3 --lr 0.0005 --pre_epochs 700
```

Finetune from a saved pretrain checkpoint with the same data arguments and `--stage` replaced by `finetune --pretrained_path <checkpoint>`.

The main S3 table does not restore one fixed pretrain epoch. Snapshots were saved every 100 pretrain epochs, and epoch 150 was kept where it exists. Each snapshot was finetuned on its own. The reported row is the snapshot with the highest full-catalogue test MRR; NDCG@10 and HIT@10 break ties. That choice is a post-hoc test-set sweep, so the S3 comparisons are descriptive.

## SAS family

SAS trains from scratch with position-wise categorical cross-entropy. No attributes and no pretraining. Hidden size 128, 2 layers, 2 heads, learning rate `5e-4`, at most 200 epochs, patience 10, seed 42. Every SAS file used here is longer than 100, so the thesis runs use `T=200`. The SAS window grid is `m` in `{2, 3, 5, 7, 10}`.

From `thesis/MQ-AttnSAS-StrictBenchmark`:

```bash
python run_sas_family_grid.py
python run_sas_extra_windows.py
python run_ml1m_sas.py
```

`run_item_baseline.py` defaults to maxlen 50. Pass `--max_seq_length 200` if you call it directly for a thesis SAS file.

Do not compare SAS absolute scores with S3 absolute scores.

## Results

`results/main_ranking.csv` is the shared full-catalogue table. `results/movielens_1m.csv` is the SAS-only MovieLens-1M table. See `results/README.md` for the selection rule and for what is left out of the main table.

## Citation

Thesis: Mingshi Xu, *Windowed Multi-Item-Query Attention for Long-Sequence Recommendation*, MPhil thesis, The Hong Kong University of Science and Technology.

Earlier manuscript: Mingshi Xu, Zhu, and Wilfred Siu Hung Ng, *Multi-Item-Query Attention for Stable Sequential Recommendation*, 2025.
