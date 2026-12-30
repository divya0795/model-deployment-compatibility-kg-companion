# Companion archive: The Missing Version Constraint: Inferring Which Releases Can Load a Model File

**Deposit.** Permanently archived on Zenodo under the concept DOI [10.5281/zenodo.25680040](https://doi.org/10.5281/zenodo.25680040) (always resolves to the latest version; v1.0.0: [10.5281/zenodo.25680041](https://doi.org/10.5281/zenodo.25680041)). Source mirror: <https://github.com/divya0795/model-deployment-compatibility-kg-companion>.

**Version 1.0.3** (29 December 2026) goes with the manuscript named above. It adds the two-sided contract of llama.cpp with its interpreter, the second reader `transformers`, the
TensorFlow Lite study, the census, the loading tests with their predictions, and the analyses of version tables. Versions 1.0.0 to 1.0.2 belong to an earlier manuscript,
"Will It Run? A Compatibility Knowledge Graph for Deploying Open-Weight Language Models"; its execution study is kept here. Two e-mail addresses of third parties were removed from an unused field of the configuration files.

Everything needed to infer the version constraint of a GGUF, `transformers` or TensorFlow Lite file, rebuild the contract histories and the Hub census, rerun the
loading tests and the earlier execution study, and recompute every number in the paper.

```text
python kg/resolve.py unsloth/Qwen3-4B-GGUF Qwen3-4B-Q4_K_M.gguf     # llama.cpp >= b5092, and the first release of four applications
```

**Contract study** (the paper): design in `design/contract_study_design.md`, committed before its data were collected, with dated deviations.
**Earlier execution study** (the paper uses only its loads, in Section 5.2): its design, fixed before any outcome was collected, is
`design/study_design.md`, whose change log dates every later change. `design/study_design_history.txt` is
the dated revision history of that file, exported from the authors' private repository; the design was not
lodged with a public registry. "External review" in these files means a review of our own drafts before
submission, not a journal's peer review.

## Contract study
| Path | What it is |
|---|---|
| `kg/contract_history.py` | what every llama.cpp release from b1046 to b13719 accepts → `data/contract_history.json` |
| `kg/tensor_history.py` | the sixth kind: tensors that every release creates for each architecture → `data/tensor_history.json` (26 s once the file contents are local) |
| `kg/tensor_names.py` | tensor names of every census file and every GGUF file of the execution study → `data/tensor_names.jsonl`, `data/tensor_name_sets.json` |
| `kg/loader_source.py` | the loading code (hyperparameters, vocabulary, tensor creation, helpers) of every release, cut from the source history → `data/loader_source.json.gz` |
| `kg/loader_interp.py` | the interpreter: runs that code on a file's header; a value is known or unknown, and a release refuses only if every path ends in an error |
| `kg/full_headers.py`, `kg/demands.py` | complete headers of the 3,566 files → `data/headers.jsonl.gz`; the demands of every release on every file → `data/demands.json.gz` (14 minutes with ten processes) |
| `kg/contract.py`, `kg/resolve.py` | both sides of the contract, intervals and floor; the command-line resolver |
| `analysis/interpreter_coverage.py`, `analysis/two_sided_development.py` | share of sizes the interpreter determines; the contract against all loads made before its second side existed |
| `analysis/losses.py`, `analysis/demand_floors.py` | RQ1: releases that stop loading census files, and when they load them again; floors set by a demand → `results/losses.json`, `results/demand_floors.json` |
| `exec/two_sided.py`, `exec/later_releases.py`, `kg/recent_sample.py`, `analysis/two_sided_summary.py` | RQ2, tests W, X, D and P: predictions `data/two_sided_*_plan.jsonl`, `data/later_releases_plan.jsonl` (committed before the loads), loads `results/two_sided_*.jsonl`, `results/later_releases.jsonl`, summary `results/two_sided_summary.json`; `results/tokenizer_repair.json`: the 16 files of autumn 2023 on b1309 and b1311 |
| `analysis/contract_evolution.py` | RQ1 → `results/contract_evolution.json` |
| `exec/boundary_regress.py`, `analysis/regressions.py` | RQ1: tensors an architecture lost and got back; loads on both sides of the loss and the repair → `results/boundary_regress.jsonl`, `results/regressions.json` |
| `analysis/contract_executions.py`, `analysis/simple_rules.py` | RQ2: executed loads with six kinds and both sides (`--five`, `--six`: needs only); comparison with simpler rules |
| `exec/boundary_six.py`, `analysis/boundary_six_summary.py` | the earlier boundary test with six kinds of need (paper, Section 4.6): one census file per start and end of support, loaded with the releases on both sides until all tensors are created → `results/boundary_six.jsonl`, `results/boundary_six_summary.json` |
| `kg/field_logs.py`, `analysis/field_test.py`, `analysis/field_test_b.py` | RQ2: log reader and the two field tests; the observations are `data/field_logs_*.jsonl` (link to the issue and the values read, no issue text), the hand reading `results/field_test_b_adjudication.json` |
| `kg/readme_history.py` | llama.cpp's list of supported models over time → `data/readme_models.json` |
| `exec/boundary_llama.py` | earlier boundary test with five kinds (design log): one census file per floor, loaded with the published programs on both sides of it (header only, weights are a hole; programs listed in `data/llama_programs.jsonl`) → `results/boundary_llama.jsonl`, `boundary_llama_full.jsonl`; summary by `analysis/boundary_summary.py` |
| `exec/boundary_build.py` | the same earlier test for the floors without a usable published program, with both releases built from source → `results/boundary_build.jsonl` |
| `results/field_test_b_agreement_check.json` | RQ2: 40 agreements of the second field test read against the issue text |
| `kg/tflite_contract.py`, `analysis/tflite_table.py` | RQ3: contract of 34 TensorFlow Lite releases (`data/tflite_contract.json`) against the hand-kept table → `results/tflite_table.json`; origin of two wrong entries in `results/tflite_table_causes.json` |
| `exec/tflite_probe.py`, `analysis/tflite_boundary.py` | RQ3: 7,938 loads in 18 released interpreters (`data/tflite_probe.json`) → `results/tflite_boundary.json` |
| `kg/tflite_files.py`, `analysis/tflite_files.py`, `exec/tflite_load_files.py` | RQ3: 500 public `.tflite` files (`data/tflite_files.jsonl`), declared minimum against inferred floor → `results/tflite_files.json`; loads of the files that declare too early a release → `results/tflite_declared_too_low.json` |
| `kg/census_sample.py`, `kg/census_headers.py`, `kg/census_types.py`, `kg/census_file_dates.py`, `analysis/census.py` | RQ4: sample, headers, complete tensor tables (`data/census_types.jsonl`), floors (`data/census_floors.csv`) → `results/census.json` |
| `exec/census_check.py` | RQ4: 200 random and 100 popular recent files loaded with the release six months older than the upload and with the newest → `results/census_check.jsonl`, `results/census_check.json` |
| `kg/census_rope_freqs.py` | the check that led to the sixth kind (design log, 2026-12-29) → `results/rope_freqs.json` |
| `analysis/stated_minimums.py`, `data/card_statements.csv` | RQ2: releases named in model cards (build, commit, pull request, version, date), coded by hand → `results/stated_minimums.json` |
| `kg/app_pins.py`, `analysis/embedding_apps.py` | RQ5: engine commit in each application release (`data/app_pins.jsonl`) → `results/embedding_apps.json` |
| `analysis/replay.py` | RQ1 and RQ3: both histories replayed with only the files that existed at each release → `results/replay.json` |
| `analysis/review_r4.py` | needs alone on the file test, new and repeated boundaries, intervals that resample floors → `results/review_r4.json` (its count of 15 of 96 Mistral-Nemo files asks for *every* `llama.*` value of the header; the 95 of the paper, from `table_ladder.py`, for the sizes of embedding and attention only) |
| `second/frame.py`, `second/configs.py` | RQ3, `transformers`: frame, the two samples (`data/transformers_sample.jsonl`), their configuration files (`data/transformers_configs.jsonl.gz`) |
| `second/history.py`, `second/shadow.py`, `second/pack.py` | every release from 4.0.0 to 5.27.1 reads every file with its own code, from the source history → `data/transformers_history.json.gz`; with the `huggingface_hub` of each release day (`--hubs`) → `data/transformers_history_day.json.gz` |
| `second/analyse.py` | floors, demands, losses and stamps → `results/transformers.json`, `results/transformers_day.json` |
| `second/installs.py`, `second/installs_summary.py` | the same files in real installations from PyPI: predictions `data/transformers_plan.jsonl` (Y1, Y2 and Y3, each committed before its loads), loads `results/transformers_installs.jsonl`, summary `results/transformers_installs_summary.json` |
| `analysis/table_ladder.py` | RQ3: which part of the constraint a table of names, tensor names and single facts can hold, against the whole contract and the loads → `results/table_ladder.json` |
| `analysis/table_in_advance.py` | RQ3: would a table written before a file appeared have been right for it? Table of the day, and tables frozen on four dates → `results/table_in_advance.json` |
| `analysis/review_r7.py` | the whole contract frozen on the same days as the tables; the first files of a kind matched with the loads; the headline share with owners or floors resampled; the tables without the largest account → `results/review_r7.json` |
| `analysis/extra_counts.py` | what the constraint would have told reporters; release ages |
| `analysis/equal_facts_lookup.py` | execution study: lookups with the same facts; results without the eight mislabelled references |

The issue dumps the log readers were run on are not included: they are other people's text, and each observation links to its source.
Known defect: `kg/select_artifacts.py` chose quantized MLX files as "16-bit" references for eight base models (paper, Data availability). The error touches that study's figures on quality, not its loads.

## Execution study
| Path | What it is |
|---|---|
| `kg/releases.py` | resolves the 12 + 12 sampled engine releases → `data/releases.csv` |
| `kg/collect_engines.py` | static source-tree facts per release (llama.cpp git tags; mlx-lm / mlx wheels) → `data/engine_facts.jsonl` |
| `kg/select_artifacts.py` | Hub-metadata artifact sample (45 base models, 305 artifacts) → `data/artifacts.jsonl` |
| `kg/collect_artifacts.py` | GGUF headers by HTTP range request, MLX config/safetensors headers → `data/artifact_facts.jsonl` |
| `kg/collect_issues.py` | GitHub issues of llama.cpp, mlx-lm, mlx-examples before 2026-01-01 → `data/issues.jsonl.gz` |
| `llm/extract_issues.py`, `kg/validate_issues.py` | LLM issue-fact extraction (two local models) and mechanical validation → `data/issue_facts.jsonl` |
| `kg/datalog.py`, `kg/rules.dl` | stratified Datalog evaluator with provenance; the 23 compatibility rules |
| `kg/build_kg.py` | builds the graph and derives a verdict + derivation for every query |
| `kg/calibrate.py`, `kg/params.json`, `kg/FROZEN` | fitting on development outcomes only; the freeze commit |
| `exec/setup_engines.py`, `exec/run_all.py`, `exec/run_mlx.py` | Mac Studio execution of every (artifact, release, backend) cell |
| `exec/label.py`, `analysis/make_labels.py` | log → verdict + cause; labels per device class |
| `baselines/` | documented support, lookup + calculator, DECIDE-style, learned, LLM direct / RAG inputs |
| `analysis/evaluate.py` | macro-F1, strata, cluster bootstrap, McNemar, explanation correctness |
| `exec/studio_pipeline.sh` | the unattended Studio run (waits for other jobs, then phases 1–4) |
| `analysis/rq3_seeds.py`, `analysis/llm_truncation.py` | RQ3 over 10 hash seeds; exploratory rescoring of truncated LLM answers |
| `analysis/ablate_arch.py`, `analysis/supplementary.py`, `analysis/issue_kappa.py` | architecture ablation (frozen evaluator, patched inputs); per-class F1, newest releases, load-order RQ3, label sensitivity (δ, f ± 10%); extractor κ |
| `analysis/load_level.py` | exploratory: does the file load at all? Error per method and engine with intervals, paired differences, confusion matrices (standard library only, about 5 s) |
| `analysis/review_r3.py`, `analysis/learned_facts.py` | external review: paired cluster-bootstrap differences, reference-perplexity table and sensitivity, vision-language sensitivity, run counts; learned classifier given the graph's facts (needs scikit-learn 1.10.0) |
| `exec/ref_check_transformers.py`, `analysis/fp32_refcheck.py`, `results/refcheck/` | fp32 `transformers` check of three reference perplexities (run on the Studio) and its evaluation against the 2% criterion with the relabel sensitivity → `results/fp32_refcheck.json`; `results/refcheck/revisions.json` records the upstream commits used |
| `data/releases_post_freeze.csv` → `results/rq4_post_freeze_engine_facts.jsonl` | RQ4 extractor breakage: frozen `kg/collect_engines.py` on six releases after the study |
| `exec/ref_check_transformers.py`, `exec/refcheck_studio.sh` | transformers fp32 check of the reference perplexities (Studio) |
| `results/runs.tar.gz` | the 6,670 execution records with full stdout/stderr (`tar -xzf` to `results/runs/`) |
| `data/releases_table.csv` | the 24 sampled releases with their extracted fact counts |

## Rerun
Light steps (any Mac or Linux box, Python 3.12, `pip install huggingface_hub pyarrow numpy scipy scikit-learn rank_bm25`):
```text
python kg/releases.py --llama-repo LLAMA_CLONE --out data/releases.csv
python kg/select_artifacts.py --out-dir data
python kg/collect_artifacts.py --artifacts data/artifacts.jsonl --out data/artifact_facts.jsonl
python kg/collect_engines.py --releases data/releases.csv --llama-repo LLAMA_CLONE --cache WHEEL_DIR --out data/engine_facts.jsonl
python kg/build_kg.py --data data --params kg/params.json --out PRED_DIR/kg.jsonl
```
`LLAMA_CLONE` is a clone of https://github.com/ggml-org/llama.cpp with tags; `WHEEL_DIR` caches
the mlx / mlx-lm wheels the extractor downloads. Hub and GitHub snapshots drift, so the committed
`data/` files are the inputs the paper used.
Execution (Apple silicon, ≥ 36 GB): `exec/studio_pipeline.sh`. Then, on the result files,
`analysis/make_labels.py`, `kg/calibrate.py`, `kg/freeze.py freeze`, the baselines and
`analysis/evaluate.py` (exact package versions: `analysis/requirements-analysis.txt`).
Set `PYTHONHASHSEED=0` before `kg/build_kg.py` to reproduce the archived `preds/` byte for byte:
verdicts do not depend on the seed, but when several rules derive Fails for one query the
explanation the graph reports does (see the 2026-12-25 entries of the study design change log).
Predictions and test labels are stored gzipped (`preds/*.jsonl.gz`, `labels/labels_test.jsonl.gz`);
`gunzip -k` them before running `analysis/evaluate.py`.
Sensitivity labels: `analysis/make_labels.py ... --delta 0.05` (or `0.25`, or `--wss-scale 0.9|1.1`)
into a scratch directory, then `analysis/supplementary.py --sens NAME=DIR ...`.

## Execution notes (moved from the paper for length)
- MLX runs on the GPU only: a trial of mlx-lm on the CPU device scored about 20 tokens/s on a
  135M model, too slow for the 900 s timeout.
- `exec/run_mlx.py` feeds each 2,048-token chunk in 512-token blocks through the KV cache (as
  llama-perplexity's `-b 512`); on a test model this gives 24.302 against 24.309 for a full forward
  pass, at less than half the peak memory.
- Peak memory: llama.cpp's reported buffer sizes plus `/usr/bin/time -l` max RSS; MLX's peak
  allocator counter. A memory gate runs cells side by side only while their reserved sizes fit in
  30 GB.

## Data sources and licences
- Evaluation text `data/eval_text.txt`: an excerpt of the WikiText-2 raw test split (Merity et al.,
  2016), CC BY-SA 3.0; sha256 de8a729b1791798dca4e99b89daf79fbac44b52181e04dbd6348314a346a27ab.
- Model files are not redistributed; `data/artifacts.jsonl` pins each by Hugging Face repo, file
  and commit, under each model's own licence.
- `data/loader_source.json.gz` contains source code of llama.cpp, Copyright (c) 2023-2026 The ggml authors, MIT licence
  (text: https://github.com/ggml-org/llama.cpp/blob/master/LICENSE, reproduced in `LICENSE`).
- `data/transformers_configs.jsonl.gz` holds public `config.json` files of model repositories (settings of a network, no weights), each named by its repository and under its licence.
- Engine facts are derived from llama.cpp (MIT) and mlx / mlx-lm (MIT) source and wheels,
  and TensorFlow (Apache-2.0) source.
- GitHub issue text is © its authors and is included only as the minimum needed to reproduce the
  extraction (title, labels, dates, first 6,000 characters of the body).
  One access token that a reporter pasted into llama.cpp issue #5236 is replaced by
  `hf_[REDACTED]` (2026-12-26, before deposit); no extracted fact depends on it.
- Code: MIT; data we produced: CC BY 4.0 (see `LICENSE`).
