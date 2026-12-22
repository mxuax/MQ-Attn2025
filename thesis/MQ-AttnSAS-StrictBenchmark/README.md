# SAS-family Windowed MIQ replication

This folder re-tests **windowed query attention inside SASRec** on the
reconstructed item sequences. It is not a SAS-versus-S3 leaderboard.

The comparison that will go into the thesis is:

`SASRec` vs `SAS+WindowedMIQ`

on the same leave-one-out item sequences. S3 remains a separate family
because it uses item attributes and SSL pretraining. See
`THESIS_EXPERIMENT_MEMORY.md` and `AUDIT.md`.

GRU4Rec and SRGNN are extra item-only sequential baselines. They exist
because the original S3-paper baseline artefacts cannot consume the
reconstructed Amazon/Yelp files.

## Data

`data/pairs/` is SAS-readable: one `user item` per line, no attributes.
`data/sequences/` is the canonical leave-one-out input and keeps the S3
user/item IDs and order.

```
python convert_s3_to_sas.py
```

Included: LastFM, Amazon Sports/Beauty/Toys Long-20, Toys Long-10,
Yelp Long-20 / 3-core, and the original SAS `ml-1m`.

## Train

```
python run_item_baseline.py --model sasrec --data_name LastFM
python run_item_baseline.py --model sas_miq --data_name LastFM --num_queries 3
python run_item_baseline.py --model gru4rec --data_name LastFM
python run_item_baseline.py --model srgnn --data_name LastFM
```

Thesis protocol: h128, two Transformer layers / two heads for SAS,
lr `5e-4`, 200 epochs, patience 10, seed 42, position-wise CCE,
full-catalogue ranking. `run_item_baseline.py` defaults to maxlen 50;
the thesis SAS runs use `--max_seq_length 200`, which
`run_sas_family_grid.py` sets from the file length. Do not compare these
scores with the S3 family.
