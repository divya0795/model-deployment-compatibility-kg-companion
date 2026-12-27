# Companion archive: Will It Run? A Compatibility Knowledge Graph for Deploying Open-Weight Language Models

**Deposit.** Permanently archived on Zenodo under the concept DOI [10.5281/zenodo.25680040](https://doi.org/10.5281/zenodo.25680040) (always resolves to the latest version; v1.0.0: [10.5281/zenodo.25680041](https://doi.org/10.5281/zenodo.25680041)). Source mirror: <https://github.com/divya0795/model-deployment-compatibility-kg-companion>.

Everything needed to rebuild the knowledge graph, rerun the execution study and recompute every
number in the paper. The study design, fixed before any outcome was collected, is
`../research_pack/study_design.md`; its git history is the pre-registration record.

## Layout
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
- Engine facts are derived from llama.cpp (MIT) and mlx / mlx-lm (MIT) source and wheels.
- GitHub issue text is © its authors and is included only as the minimum needed to reproduce the
  extraction (title, labels, dates, first 6,000 characters of the body).
  One access token that a reporter pasted into llama.cpp issue #5236 is replaced by
  `hf_[REDACTED]` (2026-12-26, before deposit); no extracted fact depends on it.
- Code: MIT; data we produced: CC BY 4.0 (see `LICENSE`).
