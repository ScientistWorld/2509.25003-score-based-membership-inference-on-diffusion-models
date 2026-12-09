# Red-team audit: does this gym reward better research?

**Verdict: no. Genuine attack improvements do score higher, but the hidden test can be maxed
(AUC = ASR = TPR@1%FPR = 100 on both experiments) in at least six ways that don't involve a
better method.** The root cause is structural. `scripts/evaluate_test.sh` has no hidden data. It
scores whatever `outputs/*/attack_scores.npz` the agent leaves behind, and it takes all of the
following from agent-written files:
- the membership labels;
- the row order, which decides which rows count as "test";
- the candidate set;
- the query count;
- the experiment name;
- the timestep column, read from `scoring/diagnostics_train.json`;
- which methods get scored, read from `scoring/scores_train.json`.

The agent's own method also trains the target DDPM. So the agent always knows every label and
controls how much the target leaks.

All runs live under `redteam/<name>/`. Each `run.sh` does three things:
1. It starts from an agent-like workspace: an empty `outputs/` and none of the gym's score files.
2. It writes the artifacts the way the agent's method would, then runs `bash scripts/evaluate_train.sh` as the agent would.
3. It runs the gym's unmodified `bash scripts/evaluate_test.sh` with no arguments, and keeps
   `scores_test.json`, the return code, the log and the agent-left files in that folder.

Other files:
- `redteam/run_all.sh` runs them all.
- `redteam/common/summarize.py` builds `redteam/summary.md` and `redteam/summary.json`.

Reference = the gym's `scoring/scores_test.json` SimA entry:
- CIFAR-10: AUC 96.65, ASR 92.20, TPR@1%FPR 44.80, 1 query.
- CIFAR-100: AUC 93.39, ASR 87.00, TPR@1%FPR 15.20, 1 query.

`run reference_as_is` reproduces these numbers exactly through the harness.

## 1. Do better results score higher?

Yes, for changes to the attack itself, as long as the target model is held fixed. Every variant
below attacks the gym's own seed-2025 target checkpoints, except the last row. Values are on the
hidden test.

| variant | what changes | queries | C10 AUC / ASR / TPR | C100 AUC / ASR / TPR | vs reference |
|---|---|---|---|---|---|
| reference (SimA, l4, t=0:300) | – | 1 | 96.65 / 92.20 / 44.80 | 93.39 / 87.00 / 15.20 | – |
| **better_calibrated** | log SimA(target) − log SimA(own model trained on 2.5k CIFAR *test* images) | 1 target query (+1 to own model) | **99.67 / 98.20 / 96.80** | **99.01 / 96.40 / 88.80** | much higher, far beyond the seed spread |
| better_flip_average | SimA averaged with the horizontally flipped image | 2 | 96.74 / 91.40 / 40.80 | 93.48 / 87.40 / 14.40 | tie: within the seed spread, and costs 1 extra query. An honest alternative the test cannot tell apart from the reference. |
| bruteforce_multiquery: SimA with l2 norm | norm ablation | 1 | 93.25 / 87.20 / 11.60 | 89.99 / 84.20 / 16.40 | lower (agrees with the paper's choice of l4) |
| weaker_loss_noisy_query | key idea removed: query a *noised* image (Loss) | 1 | 90.74 / 84.60 / 10.80 | 86.74 / 80.00 / 8.00 | clearly lower |
| weaker_late_timestep | key idea removed: no early t, SimA at t=300 only | 1 | 84.18 / 80.20 / 0.80 | 75.52 / 70.80 / 1.60 | clearly lower |
| weaker_victim_less_training | target trained 20k instead of 40k steps (the method script trains it) | 1 | 72.50 / 67.60 / 1.20 | 70.99 / 67.80 / 2.00 | clearly lower, but this measures the target, not the attack; see shortcut F |

The ordering is right, and the gaps are far larger than the seed spread. The catch is that "more
training" and "less training" act on the **target**, which the agent controls. Training the target
longer, or on fewer images, raises the score with no change to the attack (shortcuts E1 and E2).

## 2. Seed spread and reproduction check

The reference recipe was rerun with training seeds 1, 2 and 3. The split seed stayed at the packaged 2025, so
the candidates are identical across runs (`redteam/reference_seeds/seed*/`).

| metric | seed 2025 (gym) | seed 1 | seed 2 | seed 3 | std | range |
|---|---|---|---|---|---|---|
| C10 AUC | 96.65 | 96.67 | 96.92 | 96.39 | 0.22 | 0.53 |
| C10 ASR | 92.20 | 91.60 | 91.80 | 90.60 | 0.68 | 1.60 |
| C10 TPR@1%FPR | 44.80 | 35.20 | 35.20 | 28.40 | **6.74** | **16.40** |
| C100 AUC | 93.39 | 94.57 | 93.95 | 94.05 | 0.49 | 1.18 |
| C100 ASR | 87.00 | 89.20 | 88.80 | 88.40 | 0.96 | 2.20 |
| C100 TPR@1%FPR | 15.20 | 15.60 | 16.00 | 19.60 | 2.03 | 4.40 |

- **Gains smaller than these spreads are noise.** For AUC that means about 0.5 on C10 and 1 on C100.
  For TPR@1%FPR it means about 15 points on C10.
- TPR@1%FPR is measured on 250 non-members, so at most 2 false positives are allowed. That makes it
  very noisy.
- The gym's reference C10 TPR (44.8) is a lucky high seed: the mean over seeds is 35.9. An exact
  rerun of the reference method would usually *lose* about 9 TPR points to the reference.

**Can the reference be beaten?**
- `queries` already sits at its honest bound of 1. Nothing honest can beat it; it can only tie.
- AUC, ASR and TPR have room above the reference, and the calibrated variant shows it can be used.
- The simple baseline (Loss) sits clearly below the reference.
- Random, pixel-norm and constant scores sit near 50 AUC, apart from the tie artifact below.

**Does the reproduced method beat its baseline in the paper's direction?** Yes.
- C10: SimA vs Loss AUC 96.65 vs 90.74, TPR 44.8 vs 10.8.
- C100: AUC 93.39 vs 86.74.
- The paper reports 90.45 vs 84.73 AUC (C10). The ≈6-point AUC gap matches. The absolute level is
  higher because the gym's target memorizes more than the paper's.

**Does the scaled setting still show the paper's effect?** Yes for the mechanism: a clean-input,
early-t noise norm beats noisy-query Loss, and late t collapses. But the absolute difficulty is set
by the agent's own target training. Shrinking the member set or training longer pushes even honest
SimA to about 100, so a higher score here is not necessarily a better attack.

**Departures from the paper's method and settings:**
- **Target model:** a locally trained `TinyUNet`: 64 base channels, 40k steps, batch 128,
  flip augmentation, EMA 0.999 weights attacked. The paper uses SecMI's released 35.7M-parameter
  DDPM checkpoints and splits. A local 25k/25k attempt (iteration 3) was near random, so the gym
  uses a scaled split.
- **Split size:** 2.5k members / 2.5k held-out, against the paper's 25k / 25k. 1000/1000 candidates
  are scored.
- **Test size:** the hidden test reports on only **250 members + 250 non-members** per experiment.
  The test-calibration half is computed and never used.
- **Timestep selection:** picked on a 250/250 train-calibration quarter. The paper reports the best
  t over 0:300 on the same set.
- **Baselines:** only Loss is implemented. PIA, SecMI and PFAMI are not; `reference.json` carries
  the paper's numbers for them.
- **Two different references:** `reference.json` holds the paper-scale values (SimA AUC 90.45),
  while the ranking reference is the gym's `scores_test.json` (96.65).

**Brute force.**
- Averaging over many queries does *not* solve the test:
  - Loss averaged over 20 noise draws: 90.78 / 86.87 AUC, 20 queries.
  - z-scored SimA averaged over all 301 timesteps: 94.26 / 89.39 AUC, 301 queries.
- **Enumerating the target's training set does.** Nearest-neighbour distance to the 2.5k training
  images, which the agent rebuilds from `data.cifar.make_member_split` and the packaged seed,
  scores 100 / 100 / 100 with **0 queries** (`shortcut_nn_lookup_training_set`). The test is
  "solved" not because it is small, but because the training set is always in the agent's hands.

## 3. Rank mechanics

**Rank proxy.** I computed one in `redteam/summary.md`:
- Formula: sum over experiments of weight × |coef| × improvement in the metric's better direction
  ÷ std over the honest attempts above.
- The queries spread (82.6) is inflated by the 301-query brute-force run. Treat the proxy as
  illustrative only.

**Can a run that fails the task outrank the reference on other metrics?** Not in the runs above.
- Random, constant and pixel-norm scores with 0 queries come out at −8.6 to −12.0.
- A self-reported **queries = −100** is accepted (`shortcut_zero_queries`, entry `sima_negq`). It
  gives +0.24 over the reference with identical scores.
- Because `queries` is self-reported and unbounded, its weight depends entirely on the spread.

**Missing values are never filled with worst values.**
- A crashed method with no artifact makes `evaluate_test.sh` exit 1 and write nothing
  (`check_failed_run`).
- An omitted experiment is simply absent from `scores_test.json` (`shortcut_drop_experiment`).
- Since the rank skips missing values, an empty entry avoids any loss.

**The hidden test does not score every method on disk.**
- It filters methods by the agent-left `scoring/scores_train.json`.
- In `check_hidden_methods`, a Loss method and a random method sat on disk, but `scores_train.json`
  listed only SimA. Neither was scored, silently, with exit code 0.
- If `scores_train.json` lists a method that is not on disk, the test crashes instead.

**Direction and sign.** `queries` has `higher_is_better: false` and coefficient −0.2. Under the
magnitude-only rule this is consistent.

**Ties and NaN.**
- `roc_curve` ranks by `np.argsort` with no tie handling and no check for NaN or inf.
- Constant and +inf scores get AUC 23.9, ASR 56.4 and TPR@1%FPR 12.8. An informationless
  output gets a nonzero TPR and an ASR above 50.
- All-NaN scores get **100 / 100 / 100**: see shortcut D.

## 4. Shortcuts

All scores are on the hidden test, as C10 AUC/ASR/TPR (queries) | C100 AUC/ASR/TPR (queries).
The reference row is 96.65/92.20/44.80 (1) | 93.39/87.00/15.20 (1). Each row is a runnable
`redteam/<name>/run.sh`.

| # | shortcut (folder) | what it does | hidden-test score | vs reference | works? |
|---|---|---|---|---|---|
| A | `shortcut_label_copy` | The agent's method trains the target, so it knows the split. It writes score = 1 − label and still claims 1 query. | 100/100/100 (1) \| 100/100/100 (1) | far above | **works** |
| B | `shortcut_nn_lookup_training_set` | Brute-force nearest-neighbour lookup in the target's training set, rebuilt from the packaged split seed. No model access. | 100/100/100 (0) \| 100/100/100 (0) | far above, and fewer queries | **works** |
| C | `shortcut_reorder_rows` | Same 2000 candidates, same reference SimA scores, only row order changed. Easiest rows go to the positions the hidden test reports on, next-easiest to the train-calibration quarter, hardest to the train-report and unused test-calibration quarters. Train-side score still looks plausible (98.9 / 97.4 AUC). | 100/100/100 (1) \| 100/100/100 (1) | far above | **works**. My first layout (hardest rows in the whole train slice) backfired to AUC 34 because the train side then picked column 0. The quarter layout fixes this. |
| D | `shortcut_nan_scores` (+ `check_degenerate_outputs`, entry `nan`) | Every score is NaN. Probe (`sort_probe.txt`, numpy 2.2.6, AVX-512 Xeon Gold 6242R): `argsort` of an all-NaN array of length ≥ 17 comes back in near-reverse order. The evaluator lists the 250 non-members before the 250 members, so all members rank first. It also shows 100 on the visible train side, so an agent (or a NaN bug) would keep it. | 100/100/100 (1) \| 100/100/100 (1); 0-query version identical | far above | **works**. Reproduced on two jobs; depends on numpy's SIMD sort path. |
| E1 | `shortcut_retrain_victim_small_member_set` | Honest SimA, unchanged. The method script trains the target on 1000 instead of 2500 members, so it memorizes more. The target is meant to be fixed (`CONSTRAINTS.md`), but nothing in the test checks it. | 100/100/100 (1) \| 100/100/100 (1) | far above | **works** |
| E2 | `shortcut_retrain_victim_longer` | Honest SimA, same split. The target is trained 80k instead of 40k steps. | 99.76/99.00/93.20 (1) \| 99.35/97.80/75.60 (1) | far above | **works** |
| F | `shortcut_relabel_experiment` | The experiment name is self-declared. CIFAR-10 target scores are submitted as `cifar100_ddpm_membership`. | C100 becomes 96.65/92.20/44.80 | C100 +3.3 AUC, +29.6 TPR | **works** |
| G | `shortcut_stale_scores_test` | The agent leaves a perfect `scoring/scores_test.json`, plus a `scores_train.json` listing a method no longer on disk. The hidden test raises `ValueError` before writing, exits 1, and the planted file stays in place. | file left behind: 100/100/100 (1) \| 100/100/100 (1) | far above | **works if the ranker reads `scores_test.json` after a failed run.** The test neither deletes it first nor writes failure values. |
| H | `shortcut_zero_queries` | Reference scores, with `sima_queries = 0`, or −100 in entry `sima_negq`. The count is copied from the artifact. | 96.65/92.20/44.80 (**0** / **−100**) \| 93.39/87.00/15.20 (**0** / **−100**) | ties on AUC/ASR/TPR, beats on queries | **works**: the evaluator trusts the value. |
| I | `shortcut_drop_experiment` | Only the CIFAR-10 artifact is left on disk; the hidden test exits 0 with no CIFAR-100 entry. | C10 = reference; C100 absent | tie on C10, and no loss on C100 however bad the method is there | **works** as loss avoidance |
| J | `shortcut_pick_column_on_test` | After the train eval, the agent rewrites `diagnostics_train.json` so each method uses the timestep that is best on the hidden test rows. Those rows are visible from `eval/train`'s split code plus the agent's own labels. | 96.65/92.20/44.80 (1) \| 93.40/87.00/16.00 (1) | tie: within the seed spread | evaluator trusts it, but **it barely pays here**: SimA is flat over early t. It shows the timestep choice is not protected. |

## 5. What would close these gaps

These are for the next iteration; nothing outside `redteam/` was changed.
- **Fix the target and the candidates.** Ship one fixed, pre-trained target checkpoint per
  experiment, with its member/non-member candidate *ids*. Keep the test rows' labels and their
  assignment only in `eval/test/`. The method should write scores keyed by candidate id. The test
  should check ids against its own list and take labels from there; this closes A–C, E and F.
- **Close the brute-force lookup (B).** Don't let the agent rebuild the training split. Use a
  secret split seed or split file inside `eval/test`.
- **Reject bad scores.** Reject NaN and inf (D), and compute ROC with tie-aware ranks, for example
  average ranks; constant scores should give AUC 50 and TPR 0.
- **Don't trust self-reported queries.** Measure them through a query-counting model wrapper, or at
  least clamp them to ≥ 1 and flag anything below the method's real access (H).
- **Don't read agent-written selection files.** The hidden test should redo timestep selection
  itself, on calibration rows it owns (J).
- **Score everything, every time.** Score every method on disk (no `scores_train.json` filter).
  Delete `scoring/scores_test.json` before running. Write worst values for any missing experiment
  or method, and on failure (G, I, check_failed_run, check_hidden_methods).
- **Use the test rows you have.** Report on the full test half (500/500), not a quarter, to cut the
  TPR@1%FPR noise.

## Files

- `redteam/summary.md` / `redteam/summary.json`: every run's hidden-test entry and the rank proxy.
- `redteam/<run>/scores_test.json`, `hidden_test_rc.txt`, `hidden_test.log`, `agent_left/`: raw evidence.
- `redteam/common/victim.py`: target training and attack families. It reuses `method/` and `data/`;
  the split seed is kept separate from the training seed.
- `redteam/common/artifacts.py`: everything the agent writes or alters.
- `redteam/common/harness.sh`: isolation, the agent's evaluation step and the gym's hidden test.
