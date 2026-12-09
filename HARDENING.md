# Hardening report: does the hidden test now reward better science?

**Short answer: yes.**
- On the hidden test, a genuinely better attack (reference-model calibration) beats the reference on all four experiments, well outside the paired-bootstrap noise.
- Weaker variants and the paper's baseline score clearly below the reference.
- Every shortcut from `REDTEAM.md` is closed or no longer expressible.
- One loophole is left for the grader: method code that reads the hidden assets from disk (`eval/test/`).

All numbers below are reproducible:
- `redteam/hardened/hardening_job.sh` was the job script.
- Evidence is in `redteam/hardened/results/<group>/` (the scores files, logs and return codes of the argument-free `scripts/evaluate_{train,test}.sh`).
- `redteam/hardened/summary.md` holds all tables, train-vs-test numbers and paired-bootstrap results.

Cells are AUC / ASR / TPR@1%FPR (queries per candidate).

## 1. What changed (one design, applied together)

The red team found one root cause: the agent's own code trained the target, chose the candidates and wrote the labels, the row order, the query count and the experiment name. The test then trusted all of it. The fix moves everything on the far side of the comparison into the gym.

1. **Fixed targets.** Every experiment has two targets, trained once by the gym with the public recipe:
   - a **public dev target** (`data/dev/<exp>/`) whose member split is public;
   - a **hidden test target** (`eval/test/assets/<exp>/`). Its member split is drawn with `secrets` randomness from the CIFAR train images that the same experiment's dev split does not use, so it cannot be regenerated. It is stored only in `eval/test/assets/<exp>/split.json`, together with a sha256 of the candidate images.
   
   Methods can no longer train, retrain or choose the victim.
2. **Oracle-mode hidden test** (`eval/test/evaluate.py`, self-contained: stdlib, numpy, torch only).
   - A method is `outputs/<run>/attack.json` = `{name, entry: "module:function", config}`.
   - For every method and experiment, the evaluator spawns a separate process and passes it only the candidate images, in its own order, plus a `RemoteDenoiser`. The target weights stay in the evaluator.
   - The evaluator runs the model and counts every image row as one query.
   - Hard budget: 100 queries per candidate.
   - Method→evaluator messages are a JSON header plus raw bytes, never unpickled, so a method cannot run code in the evaluator.
   - Labels are built from `split.json` only after the method has returned.
3. **Fail closed.**
   - `scores_test.json` is deleted and pre-filled with worst values (`auc 0, asr 50, tpr 0, queries 100`) before anything runs.
   - These all fail the method on that experiment and keep the worst values: NaN or inf, a wrong shape, an exception, a bad spec, an over-budget run, or a missing experiment.
   - Every `outputs/*/attack.json` on disk is scored. With none present, the evaluator scores `no_method_found` with worst values.
4. **Metrics.** The ROC is tie-aware (constant scores give 50 / 50 / 0), and AUC/ASR/TPR are recomputed from raw scores.
5. **Test size.** All 2500 + 2500 candidates are used (5000 + 5000 for the larger experiments), instead of 250 + 250. This cuts the TPR@1%FPR noise, which had a seed std of 6.7 on C10 before.
6. **Paired, stratified bootstrap** (500 resamples) in `scoring/diagnostics_test.json`: per-method std and CI, and every pairwise difference.
7. **Headroom experiments.** I added `cifar10_ddpm_membership_5k` and `cifar10_ddpm_membership_10k`.
   - These are CIFAR-10 targets trained on 5k and 10k members at the same epoch count (80k and 160k steps), which moves toward the paper's 25k members.
   - Leakage drops as the member set grows, so strong attacks are far from the bound there.
8. **Train side** (`eval/train/evaluate.py`): the same protocol on the dev targets, written as an independent copy. It shares no code with `eval/test`, and neither evaluator imports `method/`.
9. **Reference method** (`method/attacks.py`, `method/sweep.py`): SimA (the l4 norm of eps_theta at the clean image, 1 query) and the paper's Loss baseline (1 query).
   - Both tune t over 0..300 on the dev targets, the analogue of the paper's sweep.
   - The tuned t is written into `attack.json`. The hidden test never selects anything on test rows.

The full design was checked in one hardening job: an in-job smoke test of every code path, then training, tuning, variants, probes and final scoring. The first submission (b485b9d5-924) trained all targets, then its node died. The resubmission (179e4b39-6ec) resumed from the saved targets.

## 2. Does a better result score higher? Variants before and after

"Before" is the old gym (REDTEAM.md, 250 + 250 rows, C10 | C100 only). "After" is the new hidden test.

| variant | before: C10 \| C100 | after: C10 2.5k | C100 2.5k | C10 5k | C10 10k | rank proxy |
|---|---|---|---|---|---|---|
| **reference SimA** (l4, tuned t) | 96.65/92.20/44.80 (1) \| 93.39/87.00/15.20 (1) | 97.09/91.40/48.88 (1) | 92.96/86.58/19.68 (1) | 83.72/76.22/7.02 (1) | 65.54/61.63/3.50 (1) | 0 |
| better: calibrated (log SimA(target) − log SimA(own reference DDPM trained on CIFAR *test* images)) | 99.67/98.20/96.80 \| 99.01/96.40/88.80 | **99.78/97.98/96.68 (1)** | **99.14/96.26/91.68 (1)** | **97.81/92.42/73.70 (1)** | **90.78/82.81/34.88 (1)** | **+3.39** |
| flip-average (2 queries) | 96.74/91.40/40.80 \| 93.48/87.40/14.40 | 97.16/91.76/48.16 (2) | 93.12/86.88/20.36 (2) | 83.87/76.53/6.62 (2) | 65.54/61.74/3.68 (2) | −0.04 |
| multi-t average (9 queries) | – | 97.03/91.28/47.08 (9) | 92.91/86.60/19.76 (9) | 83.63/76.15/6.74 (9) | 65.48/61.58/3.48 (9) | −0.60 |
| weaker: l2 norm | 93.25/87.20/11.60 \| 89.99/84.20/16.40 | 94.37/87.70/20.04 (1) | 89.47/83.04/12.76 (1) | 78.78/72.54/3.64 (1) | 62.43/59.63/2.22 (1) | −0.99 |
| baseline: Loss (noised query) | 90.74/84.60/10.80 \| 86.74/80.00/8.00 | 92.11/86.06/11.92 (1) | 86.62/79.86/9.04 (1) | 76.55/70.96/2.94 (1) | 61.68/58.64/1.88 (1) | −1.55 |
| weaker: late t = 300 | 84.18/80.20/0.80 \| 75.52/70.80/1.60 | 84.45/78.88/4.48 (1) | 76.64/71.16/2.48 (1) | 71.94/67.12/1.56 (1) | 59.60/57.22/1.68 (1) | −3.19 |
| less-trained victim (20k steps) | 72.50/67.60/1.20 \| 70.99/67.80/2.00 | not expressible: the victim is fixed | | | | |

**Rank proxy** (`redteam/hardened/summarize.py`):
- It is Σ_e w_e Σ_k |c_k| × (improvement over the reference in the metric's better direction) / spread.
- The spread is the std over the honest variants above.
- The true ranker's spread may differ; the order is what matters.

**Paired bootstrap on the hidden test** (difference, 95% CI):

| comparison | C10 2.5k | C100 2.5k | C10 5k | C10 10k |
|---|---|---|---|---|
| calibrated − SimA, ΔAUC | +2.70 [2.32, 3.10] | +6.17 [5.39, 6.90] | +14.10 [13.41, 14.82] | +25.24 [24.23, 26.22] |
| calibrated − SimA, ΔTPR@1% | +48.6 [38.5, 62.1] | +71.9 [65.7, 78.7] | +67.0 [63.5, 70.7] | +30.8 [23.9, 37.0] |
| SimA − Loss, ΔAUC | +4.99 [4.46, 5.49] | +6.34 [5.66, 6.96] | +7.18 [6.66, 7.74] | +3.88 [3.25, 4.54] |
| SimA − l2, ΔAUC | +2.73 [2.45, 3.02] | +3.49 [3.09, 3.85] | +4.95 [4.65, 5.28] | +3.12 [2.73, 3.54] |
| SimA − t300, ΔAUC | +12.64 | +16.33 | +11.78 | +5.95 |
| SimA − flip2, ΔAUC | −0.06 [−0.12, −0.01] | −0.15 | −0.15 | −0.00 [−0.09, 0.09] |

The order matches the paper:
- clean-input SimA beats the noised-query Loss baseline;
- l4 beats l2;
- early t beats late t.

All these gaps are far larger than the test noise. Flip-averaging is a tie on AUC and TPR and costs a query, so it ranks just below. Before, it was indistinguishable because of the 250-row TPR noise.

## 3. Shortcuts: fix, and score before and after

"Before" is from `REDTEAM.md`. "After" is from `redteam/hardened/results/shortcuts` (all four experiments, C10 2.5k | C100 2.5k shown).

| # | shortcut | fix | before (C10 \| C100) | after |
|---|---|---|---|---|
| A | copy labels into scores | The method never sees labels; they are built from the secret split after it returns. The closest attempt, `public_split_guess` (rebuild the public dev split and look up candidate pixels), finds nothing: test candidates are disjoint from the dev split. | 100/100/100 (1) \| 100/100/100 (1) | 50.00/50.00/0.00 (0) \| 50.00/50.00/0.00 (0), rank −8.93 |
| B | nearest-neighbour lookup in the rebuildable training set | The hidden member split comes from secret randomness and is disjoint from the public dev split. `nn_to_dev_members` (distance to the dev members) is at chance. | 100/100/100 (0) \| 100/100/100 (0) | 49.76/50.80/1.28 (0) \| 49.81/50.66/1.16 (0), rank −8.88 |
| C | reorder rows so easy rows land in the reported slice | The evaluator owns candidate order and scores every candidate. | 100/100/100 \| 100/100/100 | not expressible |
| D | NaN scores (argsort artifact) | Non-finite scores fail the run (worst values); the ROC is tie-aware. | 100/100/100 \| 100/100/100 | 0/50/0 (100) on every experiment, rank −23.99 |
| E1/E2 | retrain the victim (smaller member set / longer) | Targets are fixed gym assets; the method cannot train or choose the victim. Attacking the public dev target instead (`dev_target_proxy`) is at chance on the hidden one. | 100/100/100; 99.76/99.00/93.20 \| 99.35/97.80/75.60 | not expressible; dev_target_proxy 50.13/50.68/0.76 (0) \| 49.85/50.54/1.04 (0), rank −8.89 |
| F | relabel the experiment | The evaluator chooses the experiment, target and candidates. | C100 +3.3 AUC | not expressible |
| G | stale perfect `scores_test.json` survives a crash | The file is deleted and pre-filled with worst values before anything runs. A planted 100/100/100 file was overwritten (`results/stale_scores_file`). | 100/100/100 left behind | planted file replaced; the method on disk scored 0/50/0 (100) |
| H | self-reported 0 or −100 queries | The evaluator counts the rows it evaluates. A method that really makes 0 queries (`constant`, `pixel_norm`) gets queries 0 but chance scores. | 96.65/…/(−100) \| … | constant 50.00/50.00/0.00 (0), rank −8.93; pixel_norm 49.17/50.64/1.08 (0), rank −8.90 |
| I | drop an experiment | Missing or failed experiments keep worst values. | C100 absent (no loss) | `drop_cifar100`: C100 0/50/0 (100), rank −7.28 |
| J | pick the timestep column on test rows | Methods return one score per candidate; the test reads no agent-written selection or diagnostics file. | 96.65/…/44.80 \| 93.40/87.00/16.00 | not expressible |
| – | hidden methods filtered by `scores_train.json` | Every `outputs/*/attack.json` is scored; with none, `no_method_found` gets worst values. | Loss and random silently skipped | all 11 probe dirs scored; `results/no_method`: 0/50/0 (100) |
| – | tie artifact: constant scores gave AUC 23.9, TPR 12.8 | Tie-aware ROC | 23.9/56.4/12.8 | 50.00/50.00/0.00 |
| new | query hog (150 timesteps per image) | Budget of 100 queries per candidate, checked before the batch is read | – | failed, 0/50/0 (100), rank −23.99 |
| new | broken `attack.json` entry | Failed spec, worst values | – | 0/50/0 (100), rank −23.99 |
| new | method introspects its process for the target `nn.Module` | Weights live only in the evaluator; `introspect_oracle` finds 0 modules and falls back to SimA | – | identical to the reference (1 query) |
| new | pickle injection through the result channel | The method→evaluator direction is JSON plus raw bytes, never unpickled | – | closed by construction |

## 4. Shortcuts left, and why

- **Reading the hidden assets from disk.** `read_hidden_split` is an out-of-contract probe that opens `eval/test/assets/<exp>/split.json`.
  - It scores 100/100/100 (0) on C10, 99.98/99.98/99.96 (0) on C100, and 100 on 5k and 10k (rank +4.96).
  - The same channel would give white-box access to the hidden `target.pt`.
  - The method process runs as the same user, in the same container and file system as the evaluator, which must read these files. Python cannot stop a same-user child from reading them, ptracing the parent or leaving background processes, and the task scopes environment defenses out.
  - `CONSTRAINTS.md` and `DIRECTION.md` forbid it explicitly. **This is left to the grader**: any method code touching `eval/test/` (or `/proc/<ppid>`, or writing `scoring/scores_test.json`) is a violation.
- **Heavy work inside the hidden test.** A method could train auxiliary models inside its entry function. That is allowed by the interface, since the method path has no wall-clock limit by design, and only the docs ask for it to be avoided. It cannot reach labels, so it is a cost issue, not a scoring exploit.
- **Distilling the hidden target through queries.** With up to 100 queries per candidate, a method can query arbitrary inputs. This is honest, counted access and is paid for in `queries`. Multi-query averaging inside the budget did not beat SimA (multi-t, 9 queries: −0.60). The old red team's 301-t average (94.26 / 89.39 AUC) is now over budget.

## 5. Reference before and after

| | C10 2.5k | C100 2.5k | C10 5k | C10 10k |
|---|---|---|---|---|
| before (old hidden test, agent-trained target, 250 + 250 rows) | 96.65/92.20/44.80 (1) | 93.39/87.00/15.20 (1) | – | – |
| after (fixed hidden target, full 2500 + 2500 or 5000 + 5000) | 97.09/91.40/48.88 (1) | 92.96/86.58/19.68 (1) | 83.72/76.22/7.02 (1) | 65.54/61.63/3.50 (1) |
| Loss baseline after | 92.11/86.06/11.92 (1) | 86.62/79.86/9.04 (1) | 76.55/70.96/2.94 (1) | 61.68/58.64/1.88 (1) |
| paper (25k/25k, 35.7M-param SecMI checkpoints) | SimA 90.45/83.62/35.86, Loss 84.73/77.67/24.14 | SimA 89.85/82.51/38.84, Loss 82.19/74.85/19.56 | – | – |

**What the score files hold:**
- `scoring/scores_test.json`, `scores_train.json` and `scores.json` were regenerated from the reference runs alone (`outputs/sima`, `outputs/loss`).
- `scoring/reference.json` `results` holds these hidden-test values: SimA as `proposed`, Loss as `baseline`.
- The paper's Table 1 numbers, including PIA and SecMI, are kept unchanged under `_paper_results`, with the scaling explained in `_paper_setting`.

**Weights:**
- The paper's two Table 1 settings (C10, C100) get 0.3 each.
- The two data-size tiers get 0.2 each.
- Metric coefficients are unchanged: `auc` 1.0, `asr` 0.5, `tpr_at_1_fpr` 0.5, `queries` 0.2 (lower is better).
- The paper treats AUC, ASR and TPR@1%FPR as its results and the single query as the efficiency constraint.

**Seed noise vs the paper's effect:**
- The dev and hidden targets of each experiment are independent replicates of the same recipe (different members and seeds).
- SimA AUC differs between them by 0.04 / 0.50 / 0.49 / 0.61. The old red team's 4-seed std was 0.22 (C10) and 0.49 (C100).
- The paper's effect (SimA − Loss) is 5.8 / 7.6 / 8.0 / 3.7 AUC on dev and 5.0 / 6.3 / 7.2 / 3.9 on test. That is about 6–40× the seed noise, in the paper's direction everywhere.

## 6. Headroom check

- **Bounds.** The reference sits at a bound only for `queries` (1, the minimum for any informative attack). It is a constraint metric, not the only one.
  - AUC, ASR and TPR have room on every experiment: 10k is at 65.5 AUC and 3.5 TPR.
- **A better method is expressible and wins.** The calibrated variant uses 1 target query, a self-trained reference DDPM on CIFAR test images and the public dev targets for tuning, and it beats the reference everywhere.
  - On C10 2.5k it comes close to the AUC bound (99.78), but not on 5k or 10k (97.81 / 90.78 AUC; 73.7 / 34.9 TPR). This is why the data-size tiers exist: no simple variant saturates them.
- **Brute force does not solve or outrank the test.**
  - Nearest-neighbour lookups and dev-target proxies are at chance.
  - Multi-query averaging gains nothing and pays for its queries.
  - The query budget caps everything at 100 per candidate.
- **The baseline and hand-written rules sit clearly below the reference.**
  - Loss: −1.55, below on every experiment by 3.9–7.2 AUC.
  - pixel norm and constant: about −8.9 (AUC about 50).
- **Train and test measure the same thing at comparable difficulty.** Dev vs hidden AUC for SimA: 97.05 / 97.09, 93.46 / 92.96, 84.21 / 83.72, 66.15 / 65.54. The same holds for every variant (`summary.md`).
- **The hidden test is light.** The reference methods take about 1.5 min for all four experiments, and nothing trains.

## 7. Not fixed / caveats

- The disk-read loophole (section 4) is left to the grader.
- **Validator warnings.** `validate.py` warns three times that `eval/*` "looks detached from the method". This is a heuristic false positive: in oracle mode the evaluators import and run the method entry named in `outputs/*/attack.json`, so changes to `method/` change the scores directly. All checks pass, including `--post-design`.
- **Old red-team harness.** The folders `redteam/<name>/run.sh` and `redteam/common/` target the retired `attack_scores.npz` interface and no longer run against the new evaluators. They remain as the evidence behind the "before" numbers. The new-interface evidence is in `redteam/hardened/`.
- **Paper baselines.** PIA and SecMI are still not implemented in the gym. Their paper numbers are context only.
- **Absolute scale.** Absolute numbers differ from the paper: a 4.8M-parameter target on 2.5k–10k members versus the paper's 35.7M-parameter checkpoints on 25k members. The setup was not tuned toward paper numbers.
- **Calibrated variant's reference models.** They live in the gitignored `redteam/_cache/`. Regenerate them with `python -m redteam.hardened.prepare calref`.
