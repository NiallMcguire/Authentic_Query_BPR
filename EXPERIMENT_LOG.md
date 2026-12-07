# Experiment Log

## 2026-10-20 13:00 BST (+0100): Task EEG Query-to-Response BPR Ablations

### Correction to the previous experiment description

The earlier Task BPR runs did **not** test the primary research question: whether EEG recorded while a participant reads a query can retrieve the response shown for that query. They instead used two separate pair types:

- Question-reading EEG from a sampled question span -> the full question text.
- Response-reading EEG from a sampled displayed-response span -> that displayed response.

I incorrectly described those runs as answering query-to-response retrieval. They did not. The required primary pair is question-reading EEG -> the exact `response_seen` text for the same trial, used as the positive document. It reuses the question-reading EEG query representation; response-reading EEG is a separate auxiliary source. `ground_truth_response` is not substituted for the displayed response.

### Data prepared

The Task builder now writes three pair sources and a union:

- `authentic_query_response`: sampled question-span EEG -> same-trial `response_seen`.
- `authentic_question_ict`: sampled question-span EEG -> full question.
- `authentic_response_ict`: sampled displayed-response-span EEG -> full `response_seen`.

Full files retain the explicit unverified-offset P001/P002 samples for sensitivity analysis. Separate `_aligned_pairs.npy` files filter to `alignment_status=aligned_word_index` and are the only Task files used by the primary jobs.

| Pair source | Full pairs | Aligned primary pairs |
|---|---:|---:|
| Query EEG -> displayed response | 1,410 | 1,328 |
| Question ICT | 1,410 | 1,328 |
| Response ICT | 2,028 | 1,860 |

The aligned-only counts reflect exclusion of unverified offset EEG. Source manifests retain alignment and generation metadata.

### Experimental design

All seven arms train on the authentic query-to-response source. The auxiliary Task sources and Alice/Nieuwland are added one at a time or together:

| Condition | Training sources | Slurm job |
|---|---|---:|
| Query-response baseline | Query-response | 8208840 |
| Add question ICT | Query-response + question ICT | 8208841 |
| Add response ICT | Query-response + response ICT | 8208842 |
| Full Task | Query-response + both ICT sources | 8208836 |
| Full Task + Audio | Full Task + Alice ICT | 8208837 |
| Full Task + Visual | Full Task + Nieuwland ICT | 8208839 |
| Full Task + Audio + Visual | Full Task + Alice + Nieuwland ICT | 8208838 |

Normalized question text determines the deterministic 80/10/10 split globally across participants and Task pair types. The same seed (42) and source-independent hash assignment make the primary Task train/validation/test query set identical across ablations. Checkpoint selection and early stopping use only held-out `authentic_query_response` validation. Final test evaluation uses its same-source held-out response candidate pool, with MRR/Recall@k and Gaussian-noise baseline; source-specific auxiliary metrics are also logged.

Question ICT and query-response pairs for the same question EEG span share a query-group ID. If both appear in an in-batch loss, both their full-question and displayed-response documents count as positives, not negatives. Task types and external sources are balanced in mixed training.

### Model and training settings

- Dual encoder; simple EEG encoder, hidden dimension 768; mean pooling.
- Frozen pretrained ColBERT-v2 text encoder; LoRA disabled.
- Batch size 32; AdamW learning rate `1e-5`; max 200 epochs; early-stopping patience 5.
- Seed 42; training masking 90%; validation masking at 0/25/50/75/90/100% for ICT. The primary query-to-response target remains unmasked.
- One GPU, 12 CPUs, 128 GB RAM, 24-hour time limit; `gpu04` excluded.
- W&B project: `Authentic Queries BPR`; run names use `aqbpr_<condition>_mean_seed42_dynamic_mask` and log condition, source set, input files, split, model, and primary evaluation source.

### Submission and correction history

Two earlier pending batches were cancelled before any job started:

- `8208817`-`8208823`: cancelled after finding that shuffling only the groups present in each ablation could change the primary split when an auxiliary source was added.
- `8208826`-`8208832`: cancelled after noticing that the primary analysis was supposed to exclude P001/P002's unverified EEG alignment.

The final aligned-only batch above was submitted on 2026-10-20. At log time, all seven jobs were pending for GPU resources; no performance results are available yet. The corrected matrix and job metadata are in `Audio_BPR/prepared_experiments_20261020_query_response_ablations/experiment_matrix.json`.

### Verification

All 11 Audio_BPR smoke tests passed after the pair builder, multi-positive objective, source-independent split, primary validation selection, W&B naming, and aligned-only file selection changes.

## 2026-10-26: Audio BPR Protocol Runs (Original Random Split)

### Why the setup changed

The question-held-out, target-grouped, trial-grouped and per-source pair splits used between 2026-10-20 and 2026-10-22 were not the Audio BPR protocol. Their results (noise-level query→response MRR) are superseded. All runs below reuse the Audio BPR non-holdout setup exactly, with our Task data added as extra sources.

### Data (v4, aligned participants only; P001/P002 excluded)

| Source | Query EEG | Positive document | Aligned pairs | Masked at test? |
|---|---|---|---:|---|
| `authentic_query_response` | All question fixations for the trial (full question read) | Same-trial `response_seen` | 691 | No |
| `authentic_question_ict` | Question span | Full question (span removed when masked) | 1,328 | Yes |
| `authentic_response_ict` | Displayed-response span | Full response | 1,860 | No |
| Alice (audio) | ICT span | Masked sentence context | 8,134 | Yes |
| Nieuwland (visual) | ICT span | Masked sentence context | 8,132 | Yes |

25 aligned participants, 48 question IDs and 48 responses.

### Protocol (same as Audio BPR when `--holdout_subjects` is off)

- Split (`--split-strategy original`): all loaded pairs are pooled and shuffled with `random.seed(42)`. Train is the first 80%, validation is the remaining 20%, and test is the second half of validation (validation and test overlap, as in the original). The split is pair-level, so participants and trials appear in more than one split.
- Index: test documents are de-duplicated by masked text, with one correct document per query. The index grows with masking.
- Testing: one `test_model` pass over the full test set at masking 0/25/50/75/90/100, with per-dataset ranking (100-document subsets) and a Gaussian-noise baseline at 90% masking.
- Early stopping: on the full validation loss.
- Model and training: dual encoder; simple EEG encoder (hidden 768); mean pooling; frozen pretrained ColBERT-v2 (no LoRA); batch size 32; AdamW lr 1e-5; up to 200 epochs; patience 5; seed 42; 90% training masking.
- Deviations from the original:
  - Multi-positive in-batch loss: duplicate responses are not treated as negatives.
  - Validation ranking for mixed sources is done per source only (this fixed an out-of-memory error).
  - Extra metrics are saved per source and against a 95-document question+response index. These do not affect the main results.
- Compute: one GPU, 12 CPUs, 24 h, `gpu04` excluded. Memory was 128 GB, except arm D, which used 256 GB.
- W&B: project `Authentic Queries BPR`, run names `aqbpr_<arm>_mean_seed42_originalsplit`.

Cancelled before starting: `8219237`-`8219243` (trial split) and `8219341`-`8219347` (subject holdout; we decided not to use holdout yet).

### Batch 1: Task ablations (`Audio_BPR/prepared_experiments_20261022_audio_bpr_originalsplit`, jobs `8219348`-`8219354`)

Results on the full pooled test index:

| Arm | Test queries | Docs (90%) | MRR 0% | MRR 90% | Noise MRR | Best epoch |
|---|---:|---:|---:|---:|---:|---:|
| query_response_only | 70 | 35 | 0.134 | 0.134 | 0.132 | 3 |
| + question_ict | 202 | 143 | 0.233 | 0.166 | 0.047 | 71 |
| + response_ict | 256 | 187 | 0.142 | 0.042 | 0.031 | 7 |
| all_task_sources | 388 | 292 | 0.113 | 0.046 | 0.023 | 23 |
| all_task + audio | 1202 | 903 | 0.352 | 0.148 | 0.008 | 50 |
| all_task + visual | 1202 | 906 | 0.286 | 0.120 | 0.009 | 8 |
| all_task + audio + visual | — | — | — | — | — | out of memory (128 GB) |

Findings:

- Query→response alone does not learn: there are only about 570 training pairs.
- Adding question ICT gives the best Task result.
- Response ICT pulls query→response down to noise level when the index includes masked ICT documents. Its query→response MRR against the full index at 90% masking is 0.024 (noise 0.026). Likely causes:
  - Its documents are unmasked full responses, so it is not true ICT.
  - It contributes 1,860 pairs that all point at only 48 texts.

### Batch 2: query→response + question ICT with external data, no response ICT (jobs `8225508`-`8225510`)

| Arm | Sources | Job | Output |
|---|---|---|---|
| A | query→response + question ICT | `8219353` (from batch 1) | `prepared_experiments_20261022_audio_bpr_originalsplit` |
| B | A + Alice | `8225508` | `prepared_experiments_20261023_qr_qict_modalities` |
| C | A + Nieuwland | `8225509` | `prepared_experiments_20261023_qr_qict_modalities` |
| D | A + Alice + Nieuwland | `8225510` (256 GB) | `prepared_experiments_20261023_qr_qict_modalities_256G` |

All three batch-2 jobs completed. Best epochs: A 71, B 54, C 7, D 29.

Full pooled test index (all test queries against all indexed test documents). MRR:

| Arm | 0% | 25% | 50% | 75% | 90% | 100% | Noise (90%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: query→response + question ICT | 0.233 | 0.212 | 0.172 | 0.165 | 0.166 | 0.167 | 0.047 |
| B: A + audio | 0.381 | 0.266 | 0.204 | 0.169 | 0.166 | 0.173 | 0.010 |
| C: A + visual | 0.295 | 0.201 | 0.159 | 0.136 | 0.123 | 0.127 | 0.008 |
| D: A + audio + visual | 0.350 | 0.237 | 0.181 | 0.152 | 0.152 | 0.158 | 0.005 |

Hit@10:

| Arm | 0% | 25% | 50% | 75% | 90% | 100% | Noise (90%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: query→response + question ICT | 0.416 | 0.376 | 0.347 | 0.342 | 0.347 | 0.337 | 0.074 |
| B: A + audio | 0.601 | 0.446 | 0.383 | 0.350 | 0.343 | 0.345 | 0.011 |
| C: A + visual | 0.395 | 0.310 | 0.278 | 0.259 | 0.251 | 0.252 | 0.011 |
| D: A + audio + visual | 0.515 | 0.391 | 0.342 | 0.317 | 0.301 | 0.303 | 0.007 |

Index size by arm:

| Arm | Test queries | Indexed docs, 0% → 90% |
|---|---:|---|
| A | 202 | 84 → 143 |
| B | 1016 | 161 → 761 |
| C | 1016 | 158 → 757 |
| D | 1829 | 240 → 1368 |

Index sizes differ, so compare each row with its own noise baseline.

Per source, with each source's queries ranked against its own documents (MRR at 90% masking, then noise):

| Source | A | B | C | D |
|---|---|---|---|---|
| Query→response | 0.293 / 0.129 | 0.188 / 0.154 | 0.110 / 0.105 | 0.134 / 0.127 |
| Question ICT | 0.208 / 0.064 | 0.099 / 0.048 | 0.048 / 0.043 | 0.082 / 0.047 |
| Alice | — | 0.188 / 0.013 | — | 0.152 / 0.012 |
| Nieuwland | — | — | 0.145 / 0.010 | 0.173 / 0.009 |

Findings:

- Every arm is well above noise on the full pooled index.
- Arm A remains the best for the Task sources. Adding Alice or Nieuwland lowers the per-source query→response and question ICT results, and with visual both fall to noise level. The larger external sources (about 6,500 training pairs each, against roughly 1,600 Task pairs) likely swamp the Task signal, since sources are not balanced.

Caveats:

- Single seed.
- Only 51–76 query→response test queries per arm.
- Test sets differ between arms because the original split reshuffles the combined pool.
- The pair-level split can put question-ICT spans from a trial in training while that trial's query→response pair is in test.

## 2026-10-27: Typing EEG Runs, Training Dynamics and Planned Changes

### Typing data and runs

- Pairs are built by `Audio_BPR/Dataset/authentic_typing_reader.py` into `dataset/authentic_typing_pairs/`. The data covers 882 validated typing trials from 23 participants. P003 and P007 are excluded because they have no keystroke log.
- Two EEG formats are built for the same trials and spans:
  - Continuous: 1 s windows, from 200 ms before the first logged key to 800 ms after the last.
  - Keypress: one −200 to 800 ms epoch per keypress that survives into the submitted query.
- Pair types:
  - Typing → response: the full typing EEG, with the same trial's `response_seen` as the positive.
  - Typing ICT: the EEG for a typed span, with the submitted typed query as the positive (span masked at runtime).
- Protocol: the same as the reading runs (original Audio BPR split, seed 42, 90% training masking, early stopping on validation loss over all sources).
- Jobs: continuous A–D `8236686`, `8236687`, `8236688`, `8236692`; keypress A–D `8236689`, `8236690`, `8236691`, `8236693`. Arms B and C add Alice and Nieuwland respectively; arm D adds both and uses 256 GB.
- Loss plots: `findings/training_validation_losses_typing_{continuous,keypress}.png`.

### Signal above noise

- Continuous typing alone is above noise at every masking level. At 90% masking on the full index, MRR is 0.060 (noise 0.025) and Hit@10 is 0.105 (noise 0.043).
- Keypress typing → response gives the best single typing result: 0.145 vs 0.088 noise. With audio + visual added it is 0.142 vs 0.102.
- Continuous typing ICT alone: 0.056 vs 0.035 noise.

### Training dynamics (loss curves and W&B `train/grad_norm`)

- Every step of every run is clipped. The clip threshold is 1.0 and pre-clip gradient norms are about 3–28. The reading runs show the same.
- Continuous typing alone is still learning when it stops: gradient norms rise from 4 to 13, as they did in reading arm A (5 to 17). Train and validation losses stay close (gap 0.36), so it is underfitting.
- Keypress typing alone ran only 384 steps (6 epochs), with flat gradient norms around 3. Patience 5 stopped it before learning took off.
- Adding visual makes the model memorise. Gradient norms spike mid-run (about 25) and then collapse (about 6), training loss drops below 0.5, and validation loss rises after epoch 7–9.
- Adding audio gives the most stable training. Gradient norms peak and then settle (about 28 to 20), and validation loss improves until about epoch 50.
- In the mixed arms, early stopping and checkpoint choice follow Alice and Nieuwland, because they dominate the validation loss.

### Planned changes for the next typing round

1. Raise the keypress sequence limit from 50 to about 100, so the 18% of keypress → response pairs currently cut at 50 keys keep the full query.
2. Add a word-level continuous format: one window per typed word, from its first to its last key.
3. Use the displayed question as the typing ICT target, so targets are shared across participants. Each typed query is phrased differently, so the current targets are almost all unique.
4. Pretrain on Alice + Nieuwland, then fine-tune on typing, or use source balancing, so the larger external sets don't dominate.
5. Run 3 seeds of the typing-only arms to confirm the signal above noise.
6. For typing-only runs, use patience 15–20 (or a minimum number of epochs), clip threshold 5, and try learning rate 3e-5.
7. For mixed arms, use the typing validation loss for early stopping.

## 2026-10-28: Typing v2 Runs

### What changed from typing v1

The changes below apply only to the `typing_v2_*` arms; reading arms keep the original Audio BPR flags.

- New word-level EEG format: one −200 to 800 ms epoch per typed word, starting at the word's first surviving key. It sits alongside the continuous and keypress formats.
- Typing ICT now uses the displayed question as its target, with the typed span masked. Only spans typed verbatim in the question are used (789 of 1,676); the rest were reworded or misspelled.
- Typing-only training settings:
  - Maximum sequence length 100 (was 50). The 161 keypress pairs cut at 50 keys are now complete.
  - Learning rate 3e-5.
  - Patience 20, with no early stopping before epoch 10.
  - Gradient clip 5.0.
  - Early stopping on the typing validation loss only.
- Arms with Alice or Nieuwland use source balancing.
- The typing-only arms were run with 3 seeds (42, 43, 44).
- Code: `Audio_BPR` commit `4dd47ac`. Jobs `8237640`–`8237657`, with results in `Audio_BPR/prepared_experiments_20261027_typing_v2{,_256G}/`. The before/after figure is `findings/typing_formats_before_after.png`.

### Full pooled test index, MRR

Typing-only rows are the mean ± SD over 3 seeds; the external-data rows are seed 42. Typing-only arms have 168 test queries, with 76 indexed documents at 0% masking rising to 107 at 90%.

| Arm | 0% | 25% | 50% | 75% | 90% | 100% | Noise |
|---|---|---|---|---|---|---|---|
| Continuous | 0.103±.006 | 0.093±.004 | 0.087±.004 | 0.084±.004 | 0.085±.006 | 0.086±.007 | 0.040 |
| Keypress | 0.087±.002 | 0.078±.002 | 0.081±.002 | 0.078±.004 | 0.078±.003 | 0.078±.002 | 0.043 |
| Word | 0.074±.010 | 0.064±.010 | 0.055±.010 | 0.053±.008 | 0.052±.008 | 0.052±.008 | 0.049 |
| Continuous + audio | 0.288 | 0.178 | 0.143 | 0.119 | 0.113 | 0.119 | 0.009 |
| Continuous + visual | 0.308 | 0.204 | 0.160 | 0.148 | 0.135 | 0.143 | 0.009 |
| Continuous + audio + visual | 0.329 | 0.210 | 0.168 | 0.149 | 0.143 | 0.150 | 0.006 |
| Keypress + audio | 0.269 | 0.166 | 0.128 | 0.117 | 0.102 | 0.110 | 0.009 |
| Keypress + visual | 0.300 | 0.204 | 0.155 | 0.145 | 0.132 | 0.139 | 0.010 |
| Keypress + audio + visual | 0.311 | 0.193 | 0.158 | 0.140 | 0.138 | 0.143 | 0.005 |
| Word + audio | 0.277 | 0.167 | 0.142 | 0.115 | 0.109 | 0.115 | 0.009 |
| Word + visual | 0.305 | 0.201 | 0.156 | 0.142 | 0.127 | 0.139 | 0.012 |
| Word + audio + visual | 0.319 | 0.208 | 0.163 | 0.146 | 0.139 | 0.142 | 0.005 |

### Full pooled test index, Hit@10

| Arm | 0% | 25% | 50% | 75% | 90% | 100% | Noise |
|---|---|---|---|---|---|---|---|
| Continuous | 0.242 | 0.220 | 0.193 | 0.191 | 0.202 | 0.201 | 0.069 |
| Keypress | 0.190 | 0.181 | 0.157 | 0.157 | 0.165 | 0.163 | 0.070 |
| Word | 0.185 | 0.165 | 0.129 | 0.125 | 0.129 | 0.127 | 0.107 |
| Continuous + audio | 0.557 | 0.384 | 0.302 | 0.263 | 0.253 | 0.260 | 0.011 |
| Continuous + visual | 0.401 | 0.325 | 0.294 | 0.273 | 0.271 | 0.275 | 0.013 |
| Continuous + audio + visual | 0.516 | 0.367 | 0.321 | 0.293 | 0.283 | 0.285 | 0.006 |
| Keypress + audio | 0.521 | 0.338 | 0.278 | 0.245 | 0.231 | 0.238 | 0.013 |
| Keypress + visual | 0.405 | 0.321 | 0.286 | 0.283 | 0.271 | 0.271 | 0.013 |
| Keypress + audio + visual | 0.479 | 0.351 | 0.305 | 0.285 | 0.265 | 0.273 | 0.007 |
| Word + audio | 0.546 | 0.353 | 0.291 | 0.254 | 0.235 | 0.248 | 0.012 |
| Word + visual | 0.406 | 0.317 | 0.290 | 0.280 | 0.269 | 0.270 | 0.016 |
| Word + audio + visual | 0.501 | 0.354 | 0.308 | 0.288 | 0.273 | 0.277 | 0.006 |

### Per source, MRR at 90% masking / noise

The typing → response pool has about 40 responses; the question ICT pool has 67–75 questions. Typing-only values are 3-seed means.

| Arm | Typing → response | Typing question ICT | Alice | Nieuwland |
|---|---|---|---|---|
| Continuous | 0.122 / 0.097 | 0.074 / 0.068 | — | — |
| Keypress | 0.137 / 0.107 | 0.109 / 0.067 | — | — |
| Word | 0.103 / 0.093 | 0.074 / 0.064 | — | — |
| Continuous + audio | 0.107 / 0.096 | 0.075 / 0.070 | 0.122 / 0.010 | — |
| Continuous + visual | 0.131 / 0.091 | 0.091 / 0.082 | — | 0.146 / 0.010 |
| Continuous + audio + visual | 0.140 / 0.092 | 0.092 / 0.058 | 0.123 / 0.009 | 0.173 / 0.010 |
| Keypress + audio | 0.120 / 0.110 | 0.068 / 0.061 | 0.112 / 0.011 | — |
| Keypress + visual | 0.108 / 0.115 | 0.111 / 0.062 | — | 0.145 / 0.011 |
| Keypress + audio + visual | 0.101 / 0.086 | 0.146 / 0.062 | 0.126 / 0.012 | 0.162 / 0.011 |
| Word + audio | 0.097 / 0.111 | 0.098 / 0.067 | 0.118 / 0.010 | — |
| Word + visual | 0.110 / 0.120 | 0.094 / 0.056 | — | 0.139 / 0.013 |
| Word + audio + visual | 0.113 / 0.089 | 0.079 / 0.062 | 0.115 / 0.015 | 0.180 / 0.013 |

### Findings

- The three seeds agree closely. Continuous typing alone scores 0.085 ± 0.006 against 0.040 noise at 90% masking (Hit@10 0.20 vs 0.07).
- Keypress typing ICT against the displayed question is the most consistent typing signal. It is above noise in every seed (0.101, 0.118, 0.108 vs about 0.067). With audio + visual it reaches 0.146 vs 0.062.
- Typing → response is modestly above noise: keypress 0.137 vs 0.107 (3 seeds), and continuous + audio + visual 0.140 vs 0.092.
- The word-level format is at noise level so far (0.052 vs 0.049 at 90% masking). One epoch per word gives little EEG per query (median 6 units).
- These results are not directly comparable to typing v1, because the ICT target and the candidate index both changed.

### Training dynamics

- Typing-only runs peaked early. Continuous trained longest (best epoch 9–12); keypress and word peaked at epochs 1–3.
- In the external-data arms, the best typing validation loss came at epoch 1–5 and did not improve over the next 20 epochs. The saved checkpoint is therefore an early model. This is also why Alice and Nieuwland score lower here (about 0.12–0.18) than in earlier runs (about 0.19).

### Next steps

1. Pretrain on Alice + Nieuwland, then fine-tune on typing, so typing starts from a model that has already learned from the external data instead of competing with it during training.
2. Give the word-level format more EEG per word, for example several epochs across the time it took to type the word, not just one at its first key.

## 2026-10-29: Imagined-Query Runs

### Data

- The imagining interval is the 10 s fixation period between reading the question and typing.
- Pairs are built by `Audio_BPR/Dataset/authentic_imagining_reader.py` into `dataset/authentic_imagining_pairs/`. There are 1,055 trials from 25 participants; P003 and P007 are included.
- Main task: imagined EEG → `response_seen`.
- Imagining ICT: two 2–4 s crops per trial (2,110 per variant), each paired with the displayed question with a span masked. Three masking variants:
  - Position-aligned: the words at the same relative position in the question as the crop is in the window.
  - Pace-aligned: the words the participant's mean reading fixation duration places inside the crop. 1,335 crops fall after the question would have been finished and are left unmasked.
  - Random span: a random span of the same length (control).
- Code: `Audio_BPR` commit `47acfcb`. Jobs `8241979`–`8241992`; results in `Audio_BPR/prepared_experiments_20261028_imagining_v2{,_256G}/`.

### Runs

- Method comparison (imagined EEG → response, imagining data only):
  - Window: all ten 1 s units, mean-pooled (baseline).
  - Crop: random 2–4 s crops during training; full window at test.
  - Crop-average: as Crop, but tested on the average of 5 evenly spaced 3 s crops.
  - Sliding window: 2 s windows with a 1 s step; each trial is scored by its best-matching window.
  - Transfer: starts from the reading arm A model.
  - Pace-aligned / Uniform / Shuffled: one segment per typed word, each the length of that participant's mean fixation duration, placed end to end from the start / spread evenly / at random positions.
- Arms:
  - A: imagined → response plus imagining ICT, once for each masking variant.
  - B: A (position-aligned) + Alice.
  - C: A (position-aligned) + Nieuwland.
  - D: A (position-aligned) + Alice + Nieuwland (256 GB).
- Settings: learning rate 3e-5, patience 20, no early stopping before epoch 10, gradient clip 5, early stopping on imagining validation loss, original Audio BPR split, seed 42. B–D use source balancing.

### Full pooled test index, MRR

The method runs are not masked, so their score is the same at every masking level.

| Arm | 0% | 25% | 50% | 75% | 90% | 100% | Noise | Best epoch |
|---|---|---|---|---|---|---|---|---|
| Window (baseline) | 0.108 | 0.108 | 0.108 | 0.108 | 0.108 | 0.108 | 0.115 | 2 |
| Crop | 0.094 | 0.094 | 0.094 | 0.094 | 0.094 | 0.094 | 0.088 | 21 |
| Crop-average | 0.108 | 0.108 | 0.108 | 0.108 | 0.108 | 0.108 | 0.087 | 21 |
| Sliding window | 0.091 | 0.091 | 0.091 | 0.091 | 0.091 | 0.091 | 0.097 | 1 |
| Transfer | 0.111 | 0.111 | 0.111 | 0.111 | 0.111 | 0.111 | 0.112 | 2 |
| Pace-aligned | 0.104 | 0.104 | 0.104 | 0.104 | 0.104 | 0.104 | 0.105 | 1 |
| Uniform | 0.101 | 0.101 | 0.101 | 0.101 | 0.101 | 0.101 | 0.113 | 1 |
| Shuffled | 0.075 | 0.075 | 0.075 | 0.075 | 0.075 | 0.075 | 0.119 | 1 |
| A: position-aligned ICT | 0.075 | 0.068 | 0.058 | 0.058 | 0.055 | 0.054 | 0.056 | 3 |
| A: pace-aligned ICT | 0.091 | 0.085 | 0.082 | 0.080 | 0.076 | 0.075 | 0.047 | 14 |
| A: random-span ICT | 0.095 | 0.080 | 0.069 | 0.066 | 0.063 | 0.064 | 0.035 | 14 |
| B: A + audio | 0.408 | 0.276 | 0.230 | 0.209 | 0.205 | 0.212 | 0.008 | 190 |
| C: A + visual | 0.374 | 0.261 | 0.212 | 0.195 | 0.188 | 0.195 | 0.013 | 180 |
| D: A + audio + visual | 0.397 | 0.259 | 0.217 | 0.196 | 0.190 | 0.196 | 0.006 | 100 |

### Full pooled test index, Hit@10

| Arm | 0% | 25% | 50% | 75% | 90% | 100% | Noise |
|---|---|---|---|---|---|---|---|
| Window | 0.274 | 0.274 | 0.274 | 0.274 | 0.274 | 0.274 | 0.292 |
| Crop | 0.208 | 0.208 | 0.208 | 0.208 | 0.208 | 0.208 | 0.255 |
| Crop-average | 0.217 | 0.217 | 0.217 | 0.217 | 0.217 | 0.217 | 0.264 |
| Sliding window | 0.245 | 0.245 | 0.245 | 0.245 | 0.245 | 0.245 | 0.255 |
| Transfer | 0.292 | 0.292 | 0.292 | 0.292 | 0.292 | 0.292 | 0.292 |
| Pace-aligned | 0.189 | 0.189 | 0.189 | 0.189 | 0.189 | 0.189 | 0.245 |
| Uniform | 0.226 | 0.226 | 0.226 | 0.226 | 0.226 | 0.226 | 0.283 |
| Shuffled | 0.170 | 0.170 | 0.170 | 0.170 | 0.170 | 0.170 | 0.226 |
| A: position-aligned ICT | 0.183 | 0.139 | 0.126 | 0.114 | 0.110 | 0.107 | 0.079 |
| A: pace-aligned ICT | 0.211 | 0.196 | 0.202 | 0.170 | 0.174 | 0.170 | 0.104 |
| A: random-span ICT | 0.208 | 0.192 | 0.177 | 0.155 | 0.158 | 0.158 | 0.079 |
| B: A + audio | 0.615 | 0.472 | 0.433 | 0.406 | 0.392 | 0.392 | 0.013 |
| C: A + visual | 0.496 | 0.423 | 0.396 | 0.384 | 0.378 | 0.377 | 0.019 |
| D: A + audio + visual | 0.556 | 0.442 | 0.399 | 0.389 | 0.384 | 0.387 | 0.010 |

### Per source, MRR at 90% masking / noise

The imagined → response pool has about 40 responses (chance about 0.107).

| Arm | Imagined → response | Imagining ICT | Alice | Nieuwland |
|---|---|---|---|---|
| Methods (all 8) | 0.075–0.111 / 0.10–0.12 | — | — | — |
| A: position-aligned | 0.130 / 0.144 | 0.050 / 0.054 | — | — |
| A: pace-aligned | 0.138 / 0.108 | 0.094 / 0.061 | — | — |
| A: random-span | 0.156 / 0.104 | 0.047 / 0.034 | — | — |
| B: + audio | 0.395 / 0.099 | 0.203 / 0.036 | 0.203 / 0.007 | — |
| C: + visual | 0.460 / 0.089 | 0.222 / 0.035 | — | 0.174 / 0.012 |
| D: + audio + visual | 0.347 / 0.090 | 0.186 / 0.025 | 0.204 / 0.013 | 0.181 / 0.010 |

### Findings

- On imagining data alone, the windowing and pacing methods are at chance, and most reach their best validation loss at epoch 1–2. About 850 training pairs pointing at about 48 responses is not enough training signal.
- Arm A with imagining ICT is mixed: the pace-aligned and random-span versions are modestly above noise; the position-aligned version is not.
- Adding external data makes imagining learn. Imagined → response reaches about 4–5× noise:
  - C (+ visual) is best: 0.460 vs 0.089.
  - B (+ audio): 0.395 vs 0.099.
  - D (+ both): 0.347 vs 0.090. It is below either alone, likely because balancing gives imagining a third of the training samples instead of half.
- Imagining ICT also rises to about 0.19–0.22 vs about 0.03.
- Visual reading EEG (Nieuwland) helping imagining most is the opposite of reading and typing, where visual data hurt.
- Alice and Nieuwland themselves are unaffected (about 0.17–0.20).

### Caveats

- B–D differ from A in three ways at once: external data, source balancing (which oversamples imagining pairs), and much longer training (best epoch 100–190 vs 3–14).
- Possible trial overlap. The split assigns individual pairs, not trials, so a trial's ICT crops (slices of its imagining window) can be in training while its full window is in test. Over 100+ epochs the model can learn to recognise that trial's EEG, and the response and question share a topic. The same applies, more mildly, to reading arm A, whose question-ICT spans are subsets of the full-question fixation epochs.
- Single seed; 84–115 imagined → response test queries per arm.

### Next steps

1. Rerun imagining arms A–D (and reading arm A for comparison) with the trial-grouped split (`--split-strategy trial`), so each trial's crops and full window stay in the same split.
2. Separate the external data from the extra training: run arm A with source balancing and a fixed long run (e.g. 150 epochs) but no Alice or Nieuwland.
3. Run 3 seeds for arms B and C, ideally under the trial-grouped split.
4. Find out why visual helps: pretrain on Nieuwland only and fine-tune on imagining, then compare with transfer from reading arm A.
5. Re-run the windowing methods inside arm C (crop, crop-average, sliding window, pace / uniform / shuffled), now that the model learns.
6. Use the sliding-window scores to find when, within the 10 s window, the query content appears.
7. Combined targets: treat the question and the response both as correct for the full window, using the best arm.
8. Compare reading, typing and imagining on the same trials with the trial-grouped split.
9. Housekeeping: storage is over quota (829 GB vs 350 GB). The unused question and typed-query imagining files (about 8 GB) can be deleted.

Steps 1–3 come first: they are cheap and decide whether the imagining result holds before investing in steps 4–8.

## 2026-10-30: Imagining v3 (Trial-Grouped Split) — First Results

### Why these runs were needed

All earlier runs used the original Audio BPR split, which assigns individual pairs to train, validation and test at random. Several pairs come from the same trial's EEG, so one trial could be split across training and test:

- Imagining: a trial's ICT crops (2–4 s slices of its imagining window) could be in training while that trial's full 10 s window was in test. The test query then contained EEG the model had already been trained on.
- Reading: the question-ICT spans are subsets of the same fixation epochs used for the full-question query, so the same overlap applied.

With long training, the model can learn to recognise a specific trial's EEG rather than anything general. Because the question and the response share a topic, that is enough to score well at test. The trial-grouped split (`--split-strategy trial`, split seed 42) keeps all of a trial's pairs in the same split. A check confirmed no trial is shared between train and test, or between train and validation (2,547 / 291 / 327 imagining pairs).

### Purpose of each completed run

| Run | Question it answers |
|---|---|
| Imagining A (position, pace and random-span ICT) | Does imagining still work when each trial's data stays entirely in training or entirely in test? |
| Imagining A, balanced, fixed 150 epochs | Does longer, balanced training help without external data? |
| Imagining A, transfer from reading | Does starting from a reading-trained model help? |
| Reading arm A, trial-grouped split | Does reading's earlier good result survive the stricter split? |

### Results (MRR at 90% masking; chance about 0.10)

The main task is imagined EEG → response (imagining) or question-reading EEG → response (reading).

| Run | Main task | Noise | ICT | Noise |
|---|---|---|---|---|
| Imagining A, position-aligned ICT | 0.102 | 0.091 | 0.041 | 0.035 |
| Imagining A, pace-aligned ICT | 0.097 | 0.086 | 0.048 | 0.058 |
| Imagining A, random-span ICT | 0.095 | 0.084 | 0.047 | 0.036 |
| Imagining A, balanced, 150 epochs | 0.178 | 0.092 | 0.071 | 0.023 |
| Imagining A, transfer from reading | 0.104 | 0.087 | 0.039 | 0.035 |
| Reading arm A, trial-grouped split | 0.116 | 0.102 | 0.032 | 0.043 |

Reading arm A under the two splits:

| Split | Query → response | Noise |
|---|---|---|
| Original (pair-level) | 0.293 | 0.129 |
| Trial-grouped (stricter) | 0.116 | 0.102 |

### What this tells us so far

- The stricter split removes most of the earlier gains. Reading arm A drops from well above noise to close to noise, so much of the earlier result likely came from the same trial's EEG appearing in both training and test.
- Long, balanced training is the only imagining run clearly above noise: about 2× noise on the main task and 3× on ICT, without external data.
- The ICT masking choice made no difference: position, pace and random-span masking all score at noise level.
- Transfer from reading did not help; it matched training from scratch.
- The external-data runs (arms B, C, D, the seeds, the Nieuwland transfer, and the methods inside arm C) are still missing; see below.

### What "balanced" means

`--balance_sources` replaces the normal shuffle with weighted sampling. Each source gets an equal share of the draws in an epoch, regardless of its size. Pairs are drawn with replacement, so pairs from smaller sources repeat within an epoch and some from larger sources are skipped. An epoch keeps the same total number of draws.

For imagining arm A (about 2,550 training pairs):

| Source | Training pairs | Draws per epoch, unbalanced | Draws per epoch, balanced |
|---|---|---|---|
| Imagined window → response | ~850 | ~850 (each once) | ~1,275 (each ~1.5×) |
| Imagining ICT crops → question | ~1,700 | ~1,700 (each once) | ~1,275 (each ~0.75×) |

Balancing gives the main task a larger share of training. In arms B–D it also stops Alice and Nieuwland (about 6,500 pairs each) from swamping the imagining data.

The "balanced, 150 epochs" run changed two things compared with plain arm A:

| Setting | Arm A (position-aligned) | Arm A, balanced, 150 epochs |
|---|---|---|
| Sampling | Each pair once per epoch | Balanced |
| Training length | Stops early (patience 20, at least 10 epochs) | Fixed 150 epochs |
| Imagined → response | 0.102 / 0.091 noise | 0.178 / 0.092 noise |

So we cannot yet say whether balancing or longer training caused the improvement. One extra run would separate them: arm A for 150 epochs without balancing.

### Other issues found

- Missing input files: `/users/gxb18167/BPR_mean_pooling_inputs/` (the Alice and Nieuwland pair files) had been deleted, so all 15 runs using external data failed at startup. Both files were regenerated on 2026-10-30 (job `8245155`) from the raw data (`~/Alice`, `~/Processed segmented data`, `~/Sentence Materials`) using the original readers and seed 42. They match the originals: 8,134 Alice and 8,132 Nieuwland pairs, with the same EEG shapes (6 × 85 × 128 and 6 × 250 × 32). The Alice reader's hard-coded old data path was redirected to `~/Alice` on a temporary copy; the reader itself was not changed.
- Checkpoint bug (in the original Audio BPR code): the best model is saved with `model.state_dict().copy()`, which copies only the dictionary, not the weights. The "saved" weights keep changing during training, so every run so far has been tested with the final-epoch model (best epoch plus patience), not the best one. This affects all runs equally, reading and typing included, and explains why every run reports "best epoch 1" yet scores differently. Pending decision: fix it (test the genuinely best epoch) or keep the original behaviour for comparability.

### Next steps

1. Decide on the checkpoint fix, then resubmit the 15 failed imagining runs (arms B–D, seeds, Nieuwland transfer, methods inside arm C, combined targets).
2. Run arm A for 150 epochs without balancing, to separate balancing from training length.

## 2026-11-11: Setup, Stage 1 (Foundation Models) and Stage 2 (Pooling) Prepared

Nothing has been submitted. Job files are generated by `Audio_BPR/stage_scheduler.py`.

### Code changes (`Audio_BPR`)

- Checkpoint fix (`--best-checkpoint-copy`): the best epoch's weights are copied, restored and tested. Without the flag the original shallow copy is kept, so older runs stay reproducible.
- Fixed task test set (`--split-strategy original_fixed`): the original Audio BPR split (seed 42, 80% train, test = second half of the remaining 20%) is applied to each source on its own. Adding Alice or Nieuwland no longer changes the task test pairs. With one source it gives exactly the original split.
- EEG foundation models (`--eeg_arch labram|cbramod|reve|eegpt|biot`, `fm_encoders.py`), loaded from the Hugging Face Hub through braindecode 2.0:
  - Each EEG unit is encoded on its own; the unit vectors are projected to 768 dimensions and pooled as before.
  - Input adapter: channels matched by electrode name, common-average reference, resampling to the model's rate (200 Hz; 256 Hz for EEGPT), a fixed 1 s unit, per-channel z-score clipped at ±15.
  - Channel layout: the 62 task scalp electrodes the model knows (60 for EEGPT). BIOT uses its 18 bipolar pairs; the task ear channels serve as A1/A2.
  - Fine-tuning levels (`--fm-finetune`): `frozen` (backbone fixed, linear projection trained), `top` (last 2 blocks unfrozen), `full`.
- EEG-only pooling (`--eeg-pooling mean|max|cls|attention`; multiple-instance = mean with `--eeg-window-units 2`). Text pooling stays mean. Attention pooling writes each test query's per-unit weights to `test_by_source/eeg_attention_weights.json`.
- A separate environment, `~/envs/bpr_fm` (Python 3.13, torch 2.8 + CUDA 12.8, braindecode 2.0, transformers 4.56), is used for all new runs. The existing test suite passes in both environments; `tests/test_next_stages.py` covers the new options.

### Montage and sampling-rate check (`findings/eeg_montage_report.txt`)

| Source | Rate in pair files | Channels | Notes |
|---|---|---|---|
| Task | 512 Hz, 513-sample units | 62 scalp (10-10) + 2 ear | Unfiltered, recording reference |
| Alice | 128 Hz (recorded at 500 Hz) | 61 numbered EasyCap M10 + VEOG + aux | 38 electrodes map to a task electrode within 20 mm |
| Nieuwland | Not recoverable | — | See below |

Nieuwland finding: the raw `.dat` files are INT_32 and VECTORIZED (all of channel 1, then channel 2, ...), with 22–26 named channels at 250–1000 Hz. `nieuwland_ict_reader_v2.py` reads them as int16 multiplexed data with a guessed 32/16/8 channels and assumes 500 Hz. The Nieuwland EEG in the pair files is therefore not channel × time EEG. All earlier "+ visual" results used these files. Foundation-model runs cannot use Nieuwland until the reader is corrected and the pairs are rebuilt.

### Prepared job folders (`Audio_BPR/prepared_experiments_20261111_*`)

| Folder | Jobs | Content |
|---|---:|---|
| `setup` | 48 | MLP, mean pooling: reading, typing continuous, typing keypress, imagining × (arm A, + Alice, + Nieuwland, + both) × seeds 42–44 |
| `stage1a_pilot` | 15 | 5 foundation models × 3 fine-tuning levels, reading arm A, seed 42 |
| `stage1a` | 135 | 5 models × 3 levels × (reading, typing continuous, imagining) × 3 seeds |
| `stage2` | 45 | MLP × 5 pooling options × 3 modalities × 3 seeds |

All jobs use `original_fixed`, `--best-checkpoint-copy`, early stopping on the task validation loss (reading now also uses `authentic_query`), and the previous per-modality settings (reading: lr 1e-5, patience 5; typing and imagining: lr 3e-5, patience 20, at least 10 epochs, clip 5). External-data arms use source balancing.

Still to generate once results are in:
- Stage 1b (best foundation-model setup + Alice): `python stage_scheduler.py stage1b --best reading=<model>:<level> ...`
- Stage 2 with the best foundation model: `python stage_scheduler.py stage2 --only-fm --best ...`
- If keypress beats continuous in the setup runs: regenerate stage 1a/2 with `--typing-format keypress`.

## 2026-11-11: Nieuwland Pairs Rebuilt From the Continuous Recordings

- The old Nieuwland pairs were built from `~/Processed segmented data`, which holds only 1.5 s epochs around each sentence's article and noun (200–360 s of EEG per participant, against ~900 s needed for full sentences), read in the wrong binary format. Details: `findings/nieuwland_format_audit.txt`, `findings/eeg_montage_report.txt`.
- The continuous recordings are on the paper's OSF page (`osf.io/eyzaq`, "Raw data", 9 labs). They have an onset marker for every word (255 = any word, 201–204 article, 205/206 noun, 207/208 final word).
- New reader `Audio_BPR/Dataset/nieuwland_continuous_reader.py`:
  - Sentence text from `REPLICATION_ITEMS.xlsx`. Each sentence's marker count and article/noun positions must match the text, or the sentence is dropped.
  - The paper's 22 channels, 0.5–100 Hz band-pass, 50 Hz notch, average reference, 500 Hz, 0–500 ms window per word (250 × 22).
  - ICT pairs as before: span of ~30% of the words → full sentence, masked at runtime, 2 pairs per sentence, seed 42.
- Bristol check: all 80 sentences per participant match (1,798 words), all 22 channels present; the all-word average shows the expected visual response at Oz (~7 µV at 150 ms).
- Job `8294029` downloads each lab, builds word EEG, deletes the raw files, then writes `~/BPR_mean_pooling_inputs/nieuwland_continuous_ict_pairs_all.npy` (all pairs) and `nieuwland_continuous_ict_pairs_RUNTIME_MASKING.npy` (8,132 randomly sampled pairs, seed 42, the same size as the old file).
- Reruns of all 15 earlier "+ Nieuwland" arms (reading, typing v1/v2, imagining C/D), identical settings with only the Nieuwland file swapped: jobs `8294064`–`8294078`, waiting on `8294029`. Results in `Audio_BPR/prepared_experiments_20261111_nieuwland_rerun{,_256G}/`.
- The setup and Stage 1b jobs now point at the rebuilt file; the foundation-model adapter maps Nieuwland's 22 channels.
- Job `8294029` result: 227 participants from 6 labs (BRIS 39, KENT 38, LOND 38, EDIN 40, YORK 41, BIRM 31); 35,848 pairs in total.
- Rerun results (per-source MRR at 90% masking): imagining C 0.463 (old 0.460), imagining D 0.212 (old 0.347); Nieuwland's own MRR about 0.03–0.05 (noise 0.01). `typing_v2_keypress_audio_visual` ran out of GPU memory on a 40 GB node and was resubmitted on 80 GB nodes (job `8296999`). `findings/BPR_progress_summary.txt` now uses the reruns.

## 2026-11-12: Setup and Stage 1a Pilot Submitted; Three More Nieuwland Labs

- Submitted the 48 setup jobs and the 15 Stage 1a pilot jobs (IDs in each folder's `SUBMITTED_JOBS.txt`).
- Fixes for the labs that failed in `8294029`:
  - Oxford: its BrainVision files carry a `Status` channel, which was read before the marker annotations. Annotations are now read first.
  - Stirling: the Neuroscan headers store a wrong sample count. It is now recomputed from the event-table position (int32 samples, 250 Hz); markers end inside the data.
  - Glasgow: BioSemi A1–D32 electrodes are now matched to the 22 channels by direction on the head (≤ 12°), which finds all 22.
- Job `8298090` builds these three labs and writes a separate pair set, `nieuwland_all_labs_ict_pairs_{all,RUNTIME_MASKING}.npy`. The existing `nieuwland_continuous_*` file is unchanged, so the running setup jobs and the reruns stay consistent.

## 2026-11-16: Pilot Queue and Remaining Retries

- The GPU QoS allows at most two days per job. Foundation-model jobs were generated with a three-day limit, so `stage_scheduler.py` now requests two days for FM jobs. Existing pilot jobs `8298074`–`8298088` were updated in place and are pending with the corrected limit.
- The two setup arms that ran out of memory during evaluation were resubmitted to 80 GB nodes as jobs `8301679` and `8301680`, with outputs isolated in `prepared_experiments_20261116_setup_oom_retries/`.
- Glasgow's first retry (`8298090`) stopped during an incomplete OSF download. The existing partial downloads are retained; job `8301681` retries Glasgow and rebuilds the separate `nieuwland_all_labs_*` pair set if successful.
- The findings summary and figures were regenerated after the final keypress audio+visual rerun (`8296999`). `tests/test_next_stages.py` could not run because `pytest` is not installed in the cluster environment; scheduler generation and file diagnostics passed.

## 2026-11-17: Stage 1a Pilot Complete; Glasgow Download Retry

- All 15 Stage 1a reading pilots completed successfully. At 90% masking, the strongest single-seed task-source MRRs were LaBraM full fine-tuning 0.911 and EEGPT full fine-tuning 0.865 (noise 0.111 and 0.120). These pilot results need replication before selecting a model.
- Both setup OOM retries completed successfully on 80 GB nodes (`8301679`, `8301680`).
- Glasgow download `8301681` failed again on an incomplete OSF transfer. A one-byte range probe confirmed OSF supports HTTP Range; the downloader now resumes partial files and retries transient disconnects. A truncated-header resume test passed. Glasgow retry `8304001` is running with this change.
- Glasgow retry `8304001` completed the downloads but exposed duplicate BioSemi fallback picks (for example, C4 was assigned to both C4 and F4). The mapping now uses a global one-to-one assignment; a 22-channel uniqueness test passed. Job `8304083` then completed successfully: all 40 Glasgow participants yielded 80 sentences and 22 channels each. The expanded set now has 332 participants and 52,568 pairs; the runtime-masking sample remains 8,132 pairs.

## 2026-11-17: Cross-Task FM and Pooling Runs Submitted

- Reviewed the reading pilot (70 test queries, 35 documents per run). EEGPT, LaBraM and REVE showed the clearest task MRR above noise in at least one tuning mode; BIOT and CBraMod were not included in the follow-up shortlist. Pilot results remain exploratory because they use one seed.
- Submitted 81 Stage 1a jobs (`8304680`–`8304760`): EEGPT, LaBraM and REVE × frozen/top/full × reading, continuous typing and imagining × seeds 42–44. All request the two-day GPU QoS limit. Model choice for subsequent stages will use validation traces, not test MRR.
- Submitted 45 MLP Stage 2 pooling baseline jobs (`8304761`–`8304805`): five pooling modes × three modalities × three seeds.
- Updated `stage_scheduler.py` so future visual arms use `nieuwland_all_labs_ict_pairs_RUNTIME_MASKING.npy` (332 participants). A generated Stage 1b matrix check confirmed all visual-containing arms use this file.
- Submitted corpus text summary job `8304824`; it compares task, Alice and expanded Nieuwland query/document lengths, vocabulary, exact document overlap and query-token coverage.
- Dependent launcher `8304827` waits for all 81 Stage 1a jobs, selects the per-task model/tuning setup by mean best validation loss (requiring at least two seeds), then submits Stage 1b and FM Stage 2. This avoids selecting on test MRR.

## 2026-11-20: Stage 1a, MLP Pooling and Corpus Analysis Complete

- All 81 Stage 1a jobs completed successfully. Validation-loss selection chose EEGPT-full for reading, REVE-full for continuous typing, and EEGPT-full for imagining. Stage 1a results are in `prepared_experiments_20261117_stage1a_selected/results/`.
- All 45 MLP pooling jobs completed successfully. At 90% masking, best mean MRR over three seeds was max pooling for reading (0.217 ± 0.003) and imagining (0.386 ± 0.013), and CLS pooling for continuous typing (0.131 ± 0.029). Full results are in `prepared_experiments_20261117_stage2_mlp/results/`.
- Corpus analysis completed as job `8304824`; outputs: `findings/external_corpus_summary.csv` and `.txt`. There were no exact normalized document matches across task, Alice and Nieuwland. Vocabulary Jaccard was 0.073 task/Alice, 0.075 task/Nieuwland and 0.173 Alice/Nieuwland. Query-token coverage in paired documents was 0.487 for task, 1.0 for Alice and Nieuwland.
- Initial downstream launcher `8304827` failed because Slurm wrote training logs one directory below the launcher's expected location. Log discovery now checks both locations. Rerun `8309454` succeeded, selected models using mean best validation loss across at least two seeds, and submitted 27 Stage 1b jobs (`8309455`–`8309481`) plus 45 FM pooling jobs (`8309482`–`8309526`).

## 2026-11-23: Rotating Subject and Unseen-Query Generalization Runs

- Added `subject_10fold` and `query_10fold` split strategies. Each rotation uses fold i for testing, fold i+1 for validation, and the remaining eight folds for training. Subject folds group on participant ID; query folds group across participants using the shared question document ID, with normalized question text as fallback. The query grouping keeps each question and its derived ICT examples together.
- The comparison is task-only: the selected foundation model versus the from-scratch Audio BPR Transformer (`eeg_arch=transformer`), with the same folds and seeds. Selected FMs are EEGPT-full for reading and imagining and REVE-full for continuous typing. No Alice or Nieuwland pairs are included.
- Synthetic regression tests verify participant/query disjointness and that every group is tested once; real data checks found 25 reading, 23 typing and 25 imagining participants, and 47 shared question groups per task. The fold sizes are therefore 2–3 held-out participants or 4–5 held-out question groups per fold.
- Submitted all 360 jobs: 180 participant-held-out and 180 unseen-query runs, each covering three modalities, two encoders, 10 folds and three seeds. Job IDs are `8313895`–`8314254`; scripts and matrix are in `Audio_BPR/prepared_experiments_20261123_generalization/`.
- The full `test_next_stages.py` unittest module passes (10 tests).

## 2026-11-24: Retry Query-Typing Generalization Runs

- The first 60 query-held-out typing jobs failed during W&B initialization, before training, because fold-specific condition tags exceeded W&B's 64-character limit.
- W&B tags are now capped at 64 characters with a stable hash suffix; the new tag regression test, 10-fold split tests, and full `test_next_stages.py` suite pass.
- Resubmitted the 60 failed query-typing runs as jobs `8314587`–`8314646`. The queued subject-held-out typing jobs also use the fix. At log time, 3 generalization jobs were running and the remaining submitted jobs were pending under the per-user job limit.

## 2026-11-25: Transformer Typing Sequence-Length Recovery

- The W&B-tag retry fixed REVE query-held-out typing (30/30 completed). Transformer typing then exposed a second issue: its learned positional embedding was fixed at 50 units, while typing dataloaders use up to 100. This caused the 30 query-held-out Transformer typing retries and 30 subject-held-out Transformer typing jobs to fail with CUDA index errors.
- The Transformer now sizes positional embeddings from the configured EEG sequence length. A 100-unit forward-pass regression test and the full 12-test `test_next_stages.py` suite pass.
- Resubmitted all 60 Transformer typing jobs for both protocols as jobs `8316515`–`8316574`. They are pending under the per-user limit. At this snapshot, 300 unique generalization runs had completed; the remaining 60 typing runs are queued for retry.

## 2026-11-25: Mixed-Source, All-Masking Generalization Runs

- Replaced the superseded task-only retries with a mixed-source matrix using task, Alice and the 332-participant Nieuwland runtime set in training, validation and test. Training uses equal-probability source sampling; validation/test retain all sources and report source-specific metrics.
- Subject folds are stratified by source and participant. Query folds are stratified by source and normalized question/document identity; exact shared query text stays grouped across sources. Synthetic tests verify each source appears in every partition and no query group crosses splits.
- Noise ranking is now evaluated separately at all six masking levels (0/25/50/75/90/100), with the legacy 90% noise metric retained for compatibility.
- Submitted 360 jobs (`8316578`–`8316937`): 10-fold subject and query protocols × reading, continuous typing and imagining × Transformer and selected foundation model × three seeds. Selected FMs remain EEGPT-full for reading/imagining and REVE-full for typing. The test candidate pool is built from all three held-out sources.
- The 14-test `test_next_stages.py` suite passes. At submission check, all 360 jobs were accepted and pending in Slurm.
- The broad batch was canceled before it ran. Per the narrowed reading-only request, submitted 120 jobs (`8316944`–`8317063`): subject and unseen-query protocols × Transformer and EEGPT-full × 10 folds × three seeds. Every partition includes task, Alice and Nieuwland data, and noise is evaluated at all six masking levels.

## 2026-12-07: Standard-Split Mixed-Source Transformer Runs

- Submitted three Transformer jobs, seed 42: imagining `8336026`, reading `8336027`, and continuous typing `8336028`. Each trains with task, Alice and all-labs Nieuwland data using source balancing, and evaluates the combined test index and each source separately.
- The `pair` split is per-source and disjoint, approximately 80% train, 10% validation and 10% test, with split seed 42. It does not hold out entire participants or queries. The earlier `original_fixed` split was not used because its validation set includes its test set.
- The best task-validation checkpoint is tested at 0/25/50/75/90/100% masking with a Gaussian-noise baseline at each level. Jobs request 80 GB GPU nodes, 256 GB host memory and up to two days. Scripts, submission IDs and matrix are in `Audio_BPR/prepared_experiments_20261207_transformer_main/`.
