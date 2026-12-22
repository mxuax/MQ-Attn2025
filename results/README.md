# Thesis ranking tables

These files copy the thesis tables. They are not a new evaluation.

- `main_ranking.csv` is `tab:main-ranking`: full-catalogue ranking on the four datasets shared by both families.
- `movielens_1m.csv` is `tab:ml1m`: MovieLens-1M, SAS family only.

Rules that the tables already follow:

- S3 and SAS are separate families. Do not compare absolute HIT or NDCG across the two blocks, or across datasets.
- S3 uses `T=50`. SAS uses `T=200`.
- Each reported configuration uses training seed 42. The window `m` is a reported grid, not a validation-selected choice.
- The S3 `pre` column is the pretraining snapshot with the highest full-catalogue test MRR among the saved snapshots. Ties use NDCG@10, then HIT@10. This is a post-hoc test-set sweep, so the S3 comparisons are descriptive and the table has no S3 p-values.
- SAS early stopping uses validation. In the MovieLens-1M table, the only starred cell is `m=7` NDCG@20.
- Yelp, Sports/Beauty Long-15, and Toys Long-20 are not in the main table.
- 99-negative scores are not the claim protocol.

Best and second-best marks in the thesis are within each family and dataset block. The CSV stores the scores only.
