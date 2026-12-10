# Mixed-source Transformer BPR results

Snapshot generated at 2026-12-08T11:03:42.416348+00:00 (UTC).
Generated from mixed-source Transformer runs with a Slurm COMPLETED state and saved
pooled all-source test metrics. Task-only and per-source results are excluded.
Regenerate with `python findings/transformer_bpr_report.py` on the Slurm cluster.
Main results use a single seed-42 standard pair-level split, not a held-out fold.
The per-source split is approximately 80/10/10 train/validation/test and is disjoint
at pair-index level; it does not hold out entire subjects or queries, and repeated
texts or trials may occur across partitions.

Experiments are separated by batch and split; independently submitted batches are not
combined. All-source metrics use that run's pooled test-document index.
For held-out results, grey bars are mean unique-document counts, averaged over seeds
within a fold and then over completed folds; lines use the same aggregation. Main
results show the document count and metrics for the single run.
Bars show the EEG evaluation's index; noise evaluation rebuilds its index independently,
so dynamic masking can produce a different set and number of documents.
Folds are not independent replicates, and 10/10 denotes folds, not independent seeds.
Task response documents are not masked.
The evaluation code reports Hit@10 as zero when the candidate pool contains fewer than
10 documents. Those erroneous values are suppressed, not corrected; an aggregate point
is unavailable if any contributing run has that problem. The original values are retained
in the CSV's raw columns.
These results are descriptive, and candidate pools differ across runs. Missing, running
and unsuccessful runs are not counted.
The separate combined-task expanded-index files are 90%-only evaluations and are not
interchangeable with these six-level source/pooled plots.

Included runs: 90. Excluded runs with configurations: 10.
See [fold-level metrics](fold_metrics.csv) and [excluded runs](excluded_runs.csv).

## LaTeX tables
- [Standard pair-split main tables](main_tables.tex)
- [Query-held-out tables](query_held_out_tables.tex)
- [Subject-held-out tables](subject_held_out_tables.tex)

## Figures
- mixed reading 20261125 | query-held-out | reading | All sources (10/10 folds; seeds 42,43,44): [PDF](figures/mixed_reading_20261125__query__reading__all_sources.pdf) | [PNG](figures/mixed_reading_20261125__query__reading__all_sources.png)
- mixed transformer 20261127 | query-held-out | imagining | All sources (10/10 folds; seeds 42): [PDF](figures/mixed_transformer_20261127__query__imagining__all_sources.pdf) | [PNG](figures/mixed_transformer_20261127__query__imagining__all_sources.png)
- mixed transformer 20261127 | query-held-out | reading | All sources (10/10 folds; seeds 42): [PDF](figures/mixed_transformer_20261127__query__reading__all_sources.pdf) | [PNG](figures/mixed_transformer_20261127__query__reading__all_sources.png)
- mixed transformer 20261127 | query-held-out | typing continuous | All sources (9/10 folds; seeds 42): [PDF](figures/mixed_transformer_20261127__query__typing_continuous__all_sources.pdf) | [PNG](figures/mixed_transformer_20261127__query__typing_continuous__all_sources.png)
- mixed transformer 20261127 | subject-held-out | imagining | All sources (9/10 folds; seeds 42): [PDF](figures/mixed_transformer_20261127__subject__imagining__all_sources.pdf) | [PNG](figures/mixed_transformer_20261127__subject__imagining__all_sources.png)
- mixed transformer 20261127 | subject-held-out | reading | All sources (10/10 folds; seeds 42): [PDF](figures/mixed_transformer_20261127__subject__reading__all_sources.pdf) | [PNG](figures/mixed_transformer_20261127__subject__reading__all_sources.png)
- mixed transformer 20261127 | subject-held-out | typing continuous | All sources (9/10 folds; seeds 42): [PDF](figures/mixed_transformer_20261127__subject__typing_continuous__all_sources.pdf) | [PNG](figures/mixed_transformer_20261127__subject__typing_continuous__all_sources.png)
- mixed transformer 20261207 | standard pair split | imagining | All sources (seed 42): [PDF](figures/mixed_transformer_20261207__pair__imagining__all_sources.pdf) | [PNG](figures/mixed_transformer_20261207__pair__imagining__all_sources.png)
- mixed transformer 20261207 | standard pair split | reading | All sources (seed 42): [PDF](figures/mixed_transformer_20261207__pair__reading__all_sources.pdf) | [PNG](figures/mixed_transformer_20261207__pair__reading__all_sources.png)
- mixed transformer 20261207 | standard pair split | typing continuous | All sources (seed 42): [PDF](figures/mixed_transformer_20261207__pair__typing_continuous__all_sources.pdf) | [PNG](figures/mixed_transformer_20261207__pair__typing_continuous__all_sources.png)
