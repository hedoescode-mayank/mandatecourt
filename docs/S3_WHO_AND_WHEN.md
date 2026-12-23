# S3: Real-Data Evaluation on `Who&When`

**Status:** **Completed on real public data** (184 multi-agent failure logs). Results in [s3_who_and_when.json](../results/s3_who_and_when.json).

## Dataset provenance
- Source: [`Kevin355/Who_and_When`](https://huggingface.co/datasets/Kevin355/Who_and_When) on Hugging Face (Zhang et al., 2025, `arXiv:2505.00212`), raw JSON files downloaded locally into `data/who_and_when/raw/` (excluded via `.gitignore` so third-party data is not redistributed).
- To reproduce the download locally (`pip install huggingface_hub`):

```powershell
python -c "from pathlib import Path; import shutil; from huggingface_hub import snapshot_download; src = Path(snapshot_download('Kevin355/Who_and_When', repo_type='dataset', allow_patterns=['Who&When/**/*.json', 'README.md'])); dst = Path('data/who_and_when/raw'); shutil.rmtree(dst, ignore_errors=True); shutil.copytree(src / 'Who&When', dst)"
```

- Splits: **58** `Hand-Crafted` tasks (57 with ≥ 2 candidate agents) and **126** `Algorithm-Generated` tasks (121 with ≥ 2 candidate agents).
- Data cleaning note: normalized speaker suffixes such as `(thought)` / `(-> WebSurfer)` and casing (`WebSurfer` vs `Websurfer`). All 184 ground-truth `mistake_agent` labels matched a speaker present in `history` (0 missing, 0 terminal/human blames).

## Protocol (no label leakage)
- Script: [s3_who_and_when.py](../experiments/s3_who_and_when.py)
- Strictly **history-only** features: 12 binary sensors (`exec_error`, `repeat_loop`, `refusal_or_stuck`, `early_final`, `stall_or_replan`, `unverified_code`, `high_turn_share`, `first_error_agent`, `last_active_agent`, `is_verifier_role`, `is_surfer_role`, `is_orchestrator_role`). Never reads `mistake_agent`, `mistake_step`, `mistake_reason`, or ground truth during extraction.
- **Leave-One-Out CV** across tasks in each split.
- `mandatecourt_shapley` fits Beta(1,1)-smoothed Bernoulli likelihoods (same idea as `evidence.learn`), conditions on failure having occurred, and applies the exact Mobius/zeta Shapley transform (`fault._bit_transform`) over a cascading upstream-weighted OR mechanism.

## Results (accuracy over ALL tasks / non-trivial ≥ 2 agents)

| Method | Hand-Crafted (58 / 57) | Algorithm-Generated (126 / 121) |
| --- | --- | --- |
| Random uniform | 42.5% / 41.5% | 39.4% / 36.9% |
| First agent | 31.0% / 29.8% | 49.2% / 47.1% |
| Last agent | 60.3% / 59.7% | 44.4% / 42.2% |
| Most turns | 31.0% / 29.8% | 54.0% / 52.1% |
| Most common role | 58.6% / 57.9% | 38.1% / 35.5% |
| Count red flags | 39.7% / 38.6% | **56.4% / 54.6%** |
| Bayes, independent | 62.1% / 61.4% | 51.6% / 49.6% |
| **MandateCourt Shapley** | 62.1% / 61.4% | 51.6% / 49.6% |
| Logistic regression | **65.5% / 64.9%** | 52.4% / 50.4% |
| Gradient boosting | 63.8% / 63.2% | 46.0% / 43.8% |

## Key honest findings (including failures)
1. **Regex sensors do not beat simple baselines cleanly.** On `Hand-Crafted`, `logistic_regression` (65.5%) and `gradient_boosting` (63.8%) beat `mandatecourt_shapley` (62.1%). On `Algorithm-Generated`, `count_red_flags` (56.4%) and `most_turns` (54.0%) beat `mandatecourt_shapley` (51.6%).
2. **Shapley added +0.0 pts over independent Bayes without live replay.** That confirms the project's own distinction: *observational* Bayes sees correlations; causal credit needs actual counterfactual replay.
3. **Overconfidence on real logs matches Decision D5.** Mean confidence exceeded actual accuracy by **+11.0 pts** (`73.1%` vs `62.1%`) on `Hand-Crafted` and **+16.1 pts** (`67.7%` vs `51.6%`) on `Algorithm-Generated`.
4. **Chow abstention (`cost_review=1, cost_error=5`, threshold `0.80`) still cut cost sharply:**
   - `Hand-Crafted`: `1.90` → **`1.16`** (**-39.1%**), abstaining on `55.2%` of cases (73.1% accurate when deciding).
   - `Algorithm-Generated`: `2.42` → **`1.10`** (**-54.4%**), abstaining on `70.6%` of cases (73.0% accurate when deciding).
5. **Why failures happen:** Inspection of real errors (`12.json`, `100.json`, `102.json`) shows agents often commit *silent factual hallucinations* (wrong movie list, missing item) that leave zero regex/traceback trace. Semantic LLM readers or executable verifiers are required to detect those.
