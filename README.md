# MQ-Attn / MIQ

This repository has two parts.

- `cikm-miq/` keeps the earlier MIQ implementation that was previously at the repository root (`MQ-AttnS3` and `MQ-AttnSAS`). Its original notes are in `cikm-miq/README.md`.
- `thesis/` is the implementation used for the MPhil thesis *Windowed Multi-Item-Query Attention for Long-Sequence Recommendation*. After the first definition, the method is called MIQ.

The thesis results use the corrected code in `thesis/`. The earlier `cikm-miq/MQ-AttnSAS` tree is kept for reference. It is not the thesis SAS implementation: dummy insertion, query alignment, the `m=1` baseline, and the evaluator differ from the thesis protocol.

## MIQ architecture

![Overview of MIQ with query-window size m=3](figures/ModelArchitecture.png)

Overview of MIQ with query-window size \(m=3\). Queries are taken from the recent item window (with dummy IDs when earlier history is missing); keys and values come from the original sequence. A query-level \(m\times m\) attention mixes those outputs and a mean pools them into the sequence residual stream. Redrawn and extended from the author's earlier work. q1 remains the original single-query encoder; MIQ starts at \(m=2\).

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

Full-catalogue ranking on the four datasets shared by both families. S3 blocks use \(T=50\); SAS blocks use \(T=200\). The two families are separate studies. S3 `Pre` is the post-hoc test-MRR-selected pretraining snapshot. Each configuration uses seed 42. The window \(m\) is a reported grid, not a validation-selected choice. The same numbers are in `results/main_ranking.csv`.

### S3 family

| Dataset | Model | Pre | H@1 | H@5 | H@10 | H@20 | N@5 | N@10 | N@20 | MRR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LastFM | S3Rec | 100 | 0.0202 | 0.0541 | 0.0817 | 0.1303 | 0.0373 | 0.0461 | 0.0585 | 0.0451 |
| LastFM | MIQ m=2 | 300 | 0.0239 | 0.0651 | 0.0936 | 0.1367 | 0.0452 | 0.0545 | 0.0654 | 0.0516 |
| LastFM | MIQ m=3 | 300 | 0.0239 | 0.0578 | 0.0945 | 0.1431 | 0.0413 | 0.0529 | 0.0653 | 0.0500 |
| LastFM | MIQ m=5 | 700 | 0.0257 | 0.0651 | 0.0982 | 0.1440 | 0.0449 | 0.0555 | 0.0672 | 0.0521 |
| Sports L20 | S3Rec | 200 | 0.0077 | 0.0220 | 0.0430 | 0.0705 | 0.0151 | 0.0219 | 0.0289 | 0.0208 |
| Sports L20 | MIQ m=2 | 300 | 0.0077 | 0.0374 | 0.0518 | 0.0694 | 0.0224 | 0.0271 | 0.0315 | 0.0242 |
| Sports L20 | MIQ m=3 | 500 | 0.0088 | 0.0330 | 0.0540 | 0.0859 | 0.0206 | 0.0274 | 0.0354 | 0.0250 |
| Sports L20 | MIQ m=5 | 150 | 0.0110 | 0.0352 | 0.0540 | 0.0694 | 0.0231 | 0.0290 | 0.0329 | 0.0260 |
| Beauty L20 | S3Rec | 200 | 0.0731 | 0.1630 | 0.2215 | 0.3135 | 0.1180 | 0.1369 | 0.1600 | 0.1246 |
| Beauty L20 | MIQ m=2 | 200 | 0.0846 | 0.1588 | 0.2226 | 0.3020 | 0.1224 | 0.1426 | 0.1627 | 0.1311 |
| Beauty L20 | MIQ m=3 | 100 | 0.0784 | 0.1588 | 0.2236 | 0.3093 | 0.1197 | 0.1406 | 0.1623 | 0.1282 |
| Beauty L20 | MIQ m=5 | 150 | 0.0784 | 0.1546 | 0.2382 | 0.3062 | 0.1166 | 0.1433 | 0.1605 | 0.1265 |
| Toys L10 | S3Rec | 150 | 0.0210 | 0.0576 | 0.0892 | 0.1362 | 0.0393 | 0.0495 | 0.0613 | 0.0457 |
| Toys L10 | MIQ m=2 | 400 | 0.0238 | 0.0591 | 0.0900 | 0.1362 | 0.0420 | 0.0520 | 0.0636 | 0.0487 |
| Toys L10 | MIQ m=3 | 150 | 0.0253 | 0.0594 | 0.0953 | 0.1435 | 0.0425 | 0.0541 | 0.0661 | 0.0499 |
| Toys L10 | MIQ m=5 | 100 | 0.0245 | 0.0619 | 0.0895 | 0.1350 | 0.0438 | 0.0526 | 0.0640 | 0.0496 |

### SAS family

| Dataset | Model | H@1 | H@5 | H@10 | H@20 | N@5 | N@10 | N@20 | MRR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LastFM | SASRec | 0.0138 | 0.0459 | 0.0661 | 0.1101 | 0.0303 | 0.0367 | 0.0477 | 0.0362 |
| LastFM | MIQ m=2 | 0.0147 | 0.0404 | 0.0743 | 0.1000 | 0.0277 | 0.0386 | 0.0451 | 0.0355 |
| LastFM | MIQ m=3 | 0.0119 | 0.0468 | 0.0670 | 0.1037 | 0.0289 | 0.0356 | 0.0448 | 0.0343 |
| LastFM | MIQ m=5 | 0.0101 | 0.0422 | 0.0615 | 0.1046 | 0.0273 | 0.0333 | 0.0441 | 0.0331 |
| LastFM | MIQ m=7 | 0.0165 | 0.0440 | 0.0697 | 0.1193 | 0.0310 | 0.0390 | 0.0514 | 0.0384 |
| LastFM | MIQ m=10 | 0.0174 | 0.0450 | 0.0587 | 0.0963 | 0.0320 | 0.0366 | 0.0460 | 0.0379 |
| Sports L20 | SASRec | 0.0055 | 0.0286 | 0.0441 | 0.0705 | 0.0171 | 0.0220 | 0.0289 | 0.0200 |
| Sports L20 | MIQ m=2 | 0.0044 | 0.0308 | 0.0496 | 0.0683 | 0.0168 | 0.0227 | 0.0274 | 0.0185 |
| Sports L20 | MIQ m=3 | 0.0055 | 0.0220 | 0.0407 | 0.0650 | 0.0138 | 0.0198 | 0.0261 | 0.0179 |
| Sports L20 | MIQ m=5 | 0.0044 | 0.0176 | 0.0341 | 0.0584 | 0.0120 | 0.0173 | 0.0233 | 0.0163 |
| Sports L20 | MIQ m=7 | 0.0099 | 0.0220 | 0.0452 | 0.0584 | 0.0159 | 0.0233 | 0.0266 | 0.0208 |
| Sports L20 | MIQ m=10 | 0.0099 | 0.0275 | 0.0485 | 0.0639 | 0.0182 | 0.0247 | 0.0285 | 0.0216 |
| Beauty L20 | SASRec | 0.0690 | 0.1672 | 0.2268 | 0.2874 | 0.1190 | 0.1381 | 0.1531 | 0.1216 |
| Beauty L20 | MIQ m=2 | 0.0752 | 0.1588 | 0.2184 | 0.2978 | 0.1169 | 0.1361 | 0.1559 | 0.1228 |
| Beauty L20 | MIQ m=3 | 0.0648 | 0.1505 | 0.1985 | 0.2759 | 0.1094 | 0.1250 | 0.1446 | 0.1140 |
| Beauty L20 | MIQ m=5 | 0.0731 | 0.1536 | 0.1996 | 0.2675 | 0.1141 | 0.1289 | 0.1462 | 0.1187 |
| Beauty L20 | MIQ m=7 | 0.0700 | 0.1557 | 0.2027 | 0.2759 | 0.1139 | 0.1292 | 0.1475 | 0.1180 |
| Beauty L20 | MIQ m=10 | 0.0752 | 0.1505 | 0.2142 | 0.2863 | 0.1144 | 0.1349 | 0.1531 | 0.1224 |
| Toys L10 | SASRec | 0.0225 | 0.0538 | 0.0801 | 0.1180 | 0.0382 | 0.0466 | 0.0561 | 0.0437 |
| Toys L10 | MIQ m=2 | 0.0225 | 0.0538 | 0.0778 | 0.1208 | 0.0382 | 0.0460 | 0.0567 | 0.0435 |
| Toys L10 | MIQ m=3 | 0.0210 | 0.0546 | 0.0804 | 0.1218 | 0.0378 | 0.0461 | 0.0565 | 0.0429 |
| Toys L10 | MIQ m=5 | 0.0210 | 0.0548 | 0.0768 | 0.1147 | 0.0381 | 0.0452 | 0.0547 | 0.0426 |
| Toys L10 | MIQ m=7 | 0.0227 | 0.0569 | 0.0824 | 0.1233 | 0.0396 | 0.0478 | 0.0580 | 0.0444 |
| Toys L10 | MIQ m=10 | 0.0215 | 0.0574 | 0.0826 | 0.1216 | 0.0394 | 0.0474 | 0.0572 | 0.0440 |

MovieLens-1M is SAS-only and is reported separately in `results/movielens_1m.csv`. See `results/README.md` for the selection rule and for the files left out of the main table.

## Citation

Thesis: Mingshi Xu, *Windowed Multi-Item-Query Attention for Long-Sequence Recommendation*, MPhil thesis, The Hong Kong University of Science and Technology.

Earlier manuscript: Mingshi Xu, Zhu, and Wilfred Siu Hung Ng, *Multi-Item-Query Attention for Stable Sequential Recommendation*, 2025.
