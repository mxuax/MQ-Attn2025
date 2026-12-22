# MQ-AttnSAS audit (2026-09-08)

The original `MQ-AttnSAS` tree is kept as a historical prototype. It is **not**
the registered SAS-family implementation.

## Scientific goal of the SAS family

Re-test Windowed MIQ **inside SASRec** on the current item sequences. The
comparison is SASRec vs SAS+WindowedMIQ. This is not a SAS-versus-S3
leaderboard: attributes and SSL pretraining cannot be aligned.

## What is reusable

- SAS pair-file reader: one `user item` interaction per line, user IDs and
  item IDs start at 1, chronological order is the file order.
- Leave-one-out split in `data_partition`: train `[:-2]`, valid `[-2]`, test
  `[-1]`. This matches `strict_matched_v1`.

## Blocking issues

1. **Query construction is not thesis Windowed MIQ.**
   `SASRecMultiQuery.add_dummy_items` left-shifts the whole sequence and inserts
   a dummy at the start of the valid prefix. Thesis / S3 Windowed MIQ builds,
   at timestep `t`, queries from `[s_t, s_{t-1}, ..., dummy]`. Those two
   mechanisms are not interchangeable.
2. **`maxlen` is hardcoded to 200.**
   `valid_indices = 200 - valid_mask.sum(dim=1)` is independent of
   `args.maxlen`. Registered Amazon / LastFM runs use `max_seq_length=50`.
3. **There is no vanilla SASRec.**
   `query_window=1` still allocates dummy embeddings and runs query-fusion
   attention. A within-SAS test needs a plain Transformer SASRec.
4. **Evaluation is not `strict_matched_v1`.**
   Validation / test randomly subsample users (`1000` or `10000`), do not
   consume the shared 99-negative manifest, and `evaluate_valid` excludes
   `test[u][0]` rather than the validation target from the candidate set.
5. **Windows multiprocessing sampler.**
   `WarpSampler` uses `Process` workers. That is fragile on this Windows
   workstation and is replaced by a PyTorch `DataLoader`.

## Decision

`MQ-AttnSAS-StrictBenchmark` implements paper-aligned SASRec and
SAS+WindowedMIQ, plus GRU4Rec / SRGNN as item-only sequential baselines on the
reconstructed files. Pair files drop attributes on purpose. Sequence files
preserve S3 user/item IDs so SASRec and SAS+MIQ are matched to each other.
