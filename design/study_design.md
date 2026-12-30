# Idea 4102 — study design (fixed before any outcome data is collected)

Written 2026-12-24, before any execution run. Changes after this point are logged at the end
with a date and a reason. The git history of this file is the pre-registration record.

## Unit of prediction
A **query** q = (artifact a, engine release e, backend b, device class d), with a fixed
deployment context of 2,048 tokens. Verdict v(q) ∈ {RUNS, FAILS, OOM, DEGRADED}.

- **artifact**: one weight file (GGUF) or one weight repository snapshot (MLX safetensors),
  identified by Hub repo + file + commit sha.
- **engine release**: a llama.cpp build tag, or an mlx-lm PyPI version paired with the newest
  mlx core release on or before the sample date (what `pip install mlx-lm` gave a user that day).
- **backend**: Apple-silicon GPU (llama.cpp Metal build, `-ngl 99`; MLX default GPU device) or
  Apple-silicon CPU (llama.cpp build with `-DGGML_METAL=OFF`). MLX runs on the GPU only (see the
  change log).
- **device class**: unified memory 8, 16, 24 or 36 GB. Only the 36 GB class is a real machine
  (the Mac Studio, M5 Max). The others are memory budgets applied to the footprint measured on
  the Studio (see OOM below). x86 hardware is not available; the brief's x86 backend is dropped.

## Engines and release sample
- **llama.cpp** (GGUF) and **mlx-lm** (MLX). Twelve releases each, the first llama.cpp tag on or
  after, and the newest mlx-lm version on or before, each of these dates:
  2024-07-01, 2024-10-01, 2025-01-01, 2025-03-15, 2025-06-01, 2025-08-15, 2025-11-01 (development)
  and 2026-01-15, 2026-04-01, 2026-06-15, 2026-09-01, 2026-12-01 (test).
- A release that does not build or install on the Studio (macOS 26, current Xcode) is replaced by
  the nearest later release that does, and the replacement is reported.

## Time split
- Cut-off **T = 2026-01-01**.
- **Development triples**: artifact created before T and release dated before T.
- **Test triples**: artifact created on/after T, or release dated on/after T.
- Issue-derived facts use only issues opened before T and fix information merged before T.
- Rules, rule parameters, the extractor code and the learned baseline are fitted on development
  outcomes only, then **frozen in a commit before any test outcome is read**. The analysis script
  refuses to load test labels unless `companion/kg/FROZEN` names a commit that is an ancestor of
  HEAD and contains the rules.
- Static facts about any entity (an artifact's metadata, a release's source tree) are available
  at query time, because a practitioner has them before running anything.

## Artifact sample
- Base models: open-weight decoder LMs, ≤ 14B parameters, chosen by Hub downloads with
  architecture diversity, about 20 created before T and about 25 created on/after T.
- Per base model: up to 5 GGUF files (BF16 or F16 reference, Q8_0, Q4_K_M, one of Q2_K/IQ2_M,
  one exotic type where offered: IQ4_NL, IQ1_S, MXFP4, TQ, Q4_0), preferring the uploaders
  bartowski, unsloth, lmstudio-community, ggml-org and the model's own organisation; and up to 4
  MLX repos from mlx-community (bf16 reference, 8bit, 4bit, one of 3bit/mxfp4/DWQ/other).
- Artifacts over 20 GB are excluded so that every run fits the Studio safely.
- Selection is by script from Hub metadata (`companion/kg/select_artifacts.py`), with the seed and
  the snapshot date recorded; no artifact is added or dropped after outcomes are seen.

## Execution protocol (Mac Studio only)
- llama.cpp: `llama-perplexity -m <file> -f <text> -c 2048 --chunks 3 -b 512` (+`-ngl 99` on the
  Metal build). mlx-lm: our `run_mlx.py` loads with `mlx_lm.load` and scores the same text in the
  same 2,048-token chunks with the second half of each chunk scored, as llama-perplexity does.
- Text: a fixed excerpt of the WikiText-2 raw test split (first chunks, recorded by sha256).
- Per run we keep: exit status, full stderr/stdout, wall time, perplexity, peak memory
  (llama.cpp: sum of reported buffer sizes per device + `/usr/bin/time -l` max RSS; MLX:
  `mx.get_peak_memory` or its older `mx.metal` equivalent + max RSS), and a timeout of 900 s.
- Reference perplexity per (base model, engine family): the artifact of that base model with the
  most bits per weight (BF16/F16 where it is ≤ 20 GB, otherwise Q8_0 or the 8-bit MLX repo) on the
  newest release, CPU backend for llama.cpp and GPU for MLX. Checked against a Hugging Face transformers fp32 computation for at least
  three ≤3B models.

## Labels (from logs, by `companion/exec/label.py`; precedence FAILS > OOM > DEGRADED > RUNS)
- **FAILS**: non-zero exit, crash, timeout, or no perplexity produced. The cause is parsed from
  the log into one of: unknown architecture, unsupported tensor/quant type, unknown
  pre-tokenizer, missing or invalid metadata key, file-format version, backend op unsupported,
  crash/assert, timeout, other.
- **OOM**: measured peak footprint > budget B(d, b). GPU: B = f × RAM(d), where f is the ratio of
  Metal's `recommendedMaxWorkingSetSize` to physical RAM read on the Studio; CPU: B = RAM(d) − 3 GB.
  Sensitivity: f ± 10%.
- **DEGRADED**: ran, and PPL / PPL_ref > 1 + δ with **δ = 0.10**; sensitivity at δ = 0.05 and 0.25.
  Non-finite perplexity is DEGRADED.
- **RUNS**: otherwise.

## Methods compared
1. **KG** (ours): graph over Model, Artifact, EngineRelease, Backend, Device; stratified
   Datalog-style rules; verdict + derivation path.
2. **KG − issues** (ablation): no issue-derived facts. Further ablations drop the source-tree
   facts per kind (architectures, quant types per backend, pre-tokenizers, keys).
3. **Documented support**: the engine's own README model list (llama.cpp "Supported models",
   mlx-lm's documented/model files at that release): RUNS if listed, else FAILS.
4. **LLM direct**: a local open model released before T, asked for a verdict from the query
   description (artifact metadata summary, release id and date, backend, device class).
   Models: Qwen3-14B (4-bit MLX, thinking off) and gpt-oss-20b (low reasoning effort).
5. **LLM + RAG**: the same models with BM25 retrieval over the same document set the KG draws
   on (model cards, engine README and release notes up to that release, issues before T), top 8.
6. **Learned**: gradient-boosted trees on features available at query time without the graph
   (engine, backend, device RAM, file size, bits per weight, parameter count, months between
   artifact and release dates, architecture seen in development set), trained on development
   triples.
7. **DECIDE-style issue graph** (after Zhao et al., FSE 2023): pairwise (architecture or quant
   type, engine-release range) → symptom facts from the same validated pre-T issue facts,
   weighted by report count; FAILS/DEGRADED if a matching fact's weight ≥ 1, else RUNS. No
   source-tree facts, no rule composition.
8. **Lookup + calculator**: the source-tree facts joined on exact keys without rules
   (architecture built? every tensor type known? backend kernel present?) plus a memory
   calculator (file size + KV cache at 2,048 tokens vs budget). This isolates what rule
   composition adds over a table lookup.
- LLM baselines run on a stratified random sample of 1,500 test queries (seed 4102); all other
  methods run on every query and are also reported on that sample.

## Measures and statistics
- RQ1: macro-F1 over the four verdicts, per-class recall, accuracy; on the hard subset (queries
  where the documented-support baseline is wrong).
- RQ2: ablation deltas.
- Every RQ1/RQ2 table is also reported on four strata: architecture seen in the development
  period or novel × release before or after T.
- RQ3: explanation correctness: the cause named by the derivation path equals the log-parsed
  cause (FAILS, OOM) or names the quantization/bug fact responsible (DEGRADED).
- RQ4: cost: extraction time per release, facts per release, extractor breakage on releases
  after the freeze, LLM extraction tokens.
- 95% CIs by cluster bootstrap over base models (2,000 resamples); paired comparisons of
  correctness by McNemar's exact test on the shared sample.

## Issue facts
- Source: GitHub issues of ggml-org/llama.cpp and ml-explore/mlx-lm (and ml-explore/mlx-examples
  for mlx-lm's earlier home) opened before T, filtered by keyword and label.
- Extraction: gpt-oss-20b (local, Studio) fills a fixed JSON schema (architecture, quant type,
  backend, symptom ∈ {fails, degraded}, first affected release if stated).
- Mechanical validation: a fact is kept only if the issue was closed by a merged commit or PR
  (`closes #N`, `fixes #N`, or GitHub's closing reference) dated before T, and its named
  architecture/quant type/backend exists in the graph vocabulary. The affected range ends at the
  first sampled release containing the fix commit; an issue still open at T gives an open range.
- Reliability: a second extractor (Qwen3-14B) runs on the same issues; we report field-level
  agreement between the two models (model–model agreement, not human agreement).

## Label stability
- A 5% random sample of runs (seed 4102) is repeated three times; we report the share whose label
  is identical across repeats.
- Secondary label **UNEXPECTED**: a DEGRADED run whose PPL ratio exceeds 1.10 × the ratio of the
  same artifact on the newest release of the same engine and backend (a release-specific
  regression rather than the expected cost of the quantization).

## KG rules and calibration (development outcomes only)
- The rule set is `companion/kg/rules.dl`, evaluated by `companion/kg/datalog.py` (stratified
  negation, no recursion). **Hard rules** are always on: unknown architecture (GGUF builder /
  MLX model file), unknown pre-tokenizer, unknown tensor type, GGUF version above the release's
  maximum or v1 on a release that rejects it, unknown MLX quantization mode, missing MLX GPU kernel
  for (mode, group size, bits), MLX weight files the release's loader glob does not match, and
  memory estimate > budget.
- **Candidate rules** are switched on by calibration: missing Metal kernel for a tensor type,
  missing CPU kernel, issue-derived FAILS, issue-derived DEGRADED, and "GPT-2-style tokenizer with
  no pre-tokenizer key on a release that warns about it" → DEGRADED. A candidate is enabled iff, on
  development queries where it fires, the labelled verdict equals the rule's verdict in ≥ 80% of
  cases and it fires on ≥ 5 development queries. The enabled set goes to `companion/kg/params.json`.
- **Memory estimate**: mem = w₁·file size + w₂·KV cache (2 × layers × KV heads × head dim × 2,048 ×
  2 bytes) + w₃·vocabulary × 512 × 4 bytes + c₀, fitted per backend by non-negative least squares
  to the measured peak footprint of development runs that ran.
- **Expected quantization cost**: log(PPL/PPL_ref − 1) = b₀ + b₁·bits per weight + b₂·log₁₀ params
  + b₃·[MLX], fitted by least squares on development runs that ran (excluding reference artifacts
  and ratios ≤ 1); the DEGRADED rule fires when the predicted ratio exceeds 1 + δ.
- **Issue affected range**: from the first affected release the issue states, else from 60 days
  before the issue was opened, to the first sampled release containing the fixing commit. Issues
  still open at T fail the mechanical validation and are not used (this replaces the "open range"
  clause in Issue facts).
- Nothing else is tuned. LLM prompts, the BM25 index settings and the learned baseline's
  hyperparameters (sklearn defaults, 300 trees) are fixed in the same freeze commit.

## Change log
- 2026-12-24 (before any run): mlx core is paired by sample date, not by the mlx-lm release
  date. Reason: no mlx-lm release appeared between 2026-04-22 and 2026-10-01, so the release-date
  rule gave two identical stacks; `pip install` on the sample date resolves the newest mlx core.
- 2026-12-24 (before any run), after the literature pack: added baselines 7 (DECIDE-style) and
  8 (lookup + calculator), the four strata, the issue-fact protocol (mechanical validation;
  extractor agreement instead of a person check, which the brief had proposed), the label
  stability repeats and the secondary UNEXPECTED label. Reason: reviewer gaps G1, G2, G4, G6,
  G7, G10 in gap_analysis.md.
- 2026-12-24 (before any run): **MLX CPU backend dropped.** A plumbing check on the laptop
  (mlx 0.33, SmolLM2-135M 4-bit, `mx.cpu`) ran one core at 99% and had not finished 6,144 tokens
  after 313 s (≈20 tokens/s); an 8B model would need hours per cell and the 900 s timeout would
  turn slowness into false FAILS labels. MLX is GPU-first and its CPU device is not a deployment
  target its documentation recommends. llama.cpp keeps both backends.
- 2026-12-24 (before any run): the selection script had a 9.5B parameter cap where this design
  says 14B; fixed to 14B and the selection rerun. References for bases whose BF16 file exceeds the
  20 GB cap are the highest-bits-per-weight artifact (reference rule above). Fine-tunes whose
  model cards declare no base model pass the "original release" filter; they are kept as the
  procedure selected them and reported as a sampling limitation.
- 2026-12-24 (before any run): llama.cpp releases from b6xxx on log buffer sizes only at
  `-lv 4`; setup passes it where `--help` lists a verbosity flag. Recent releases also auto-fit
  offload to free memory (`--fit`, on by default), so on them OOM means "does not fit fully on
  the GPU" rather than a crash; the auto-fit capability is recorded per release.
- 2026-12-24 (before any run): OOM budgets for the GPU use the Metal working-set limit read with
  `mx.metal.device_info()` on the Studio, not a log line.
- 2026-12-24 (before any run): added the section "KG rules and calibration" (candidate-rule
  enabling at ≥ 80% development precision and ≥ 5 firings; memory and quantization-cost model
  forms; issue affected-range rule). Reason: these choices were implicit in the brief and must be
  fixed before development outcomes exist.
- 2026-12-24 (before any run): a plumbing test of the analysis chain on **synthetic** run records
  (scratch only; no engine was run and nothing from it is reported) exposed two source-tree
  extractor bugs, fixed in extractor version 4: the Metal-kernel pattern missed the K-quant kernels
  (`kernel_mul_mm_q4_K_f32`, upper-case K), and the CPU type-traits pattern swallowed the F32 entry
  into the array declaration. Both would have made candidate kernel rules fire on almost every
  query. Also fixed before any run: device classes are GiB (2^30 bytes); llama.cpp warns about a
  missing pre-tokenizer in every sampled release (now an extracted fact, not a default).
- 2026-12-24 (before any run): issue extraction is run only on issues that pass validation rule 1
  (closed by a fix merged before T): 577 of 2,801 collected so far. The other rules are applied
  after extraction, so the valid set is the same and the LLM cost is lower; model–model agreement
  is reported on this subset.
- 2026-12-24 (before any run): fixed details of three methods. Documented support for llama.cpp:
  a README entry matches when its first word (lower-case letters and digits, ≥ 3 characters)
  occurs in the base model's repo name or in the GGUF architecture; a release whose README has no
  model list predicts FAILS for every model. Lookup + calculator: FAILS if the architecture is not
  built, a tensor type is unknown or the backend has no kernel for it; else OOM if file size + fp16
  KV cache at 2,048 tokens exceeds the budget; else RUNS. RQ3 cause mapping: a FAILS derivation is
  correct when its cause equals the log-parsed cause; OOM when the label is OOM; a DEGRADED
  derivation from the quantization model when the run is not UNEXPECTED, from an issue fact when
  it is UNEXPECTED. Issue-derived FAILS have no log cause to compare and are reported separately.
- 2026-12-24 (before any run): the runner admits parallel cells through a memory gate (30 GB pool,
  1.25 × file size + 2 GB per cell) so that concurrent cells cannot cause real out-of-memory
  failures; a cell larger than the pool runs alone.
- 2026-12-24 (before any run): llama.cpp removed its supported-model list from README.md on
  2026-07-30 ("readme : refresh (#26280)"); `docs/models.md` has no list either. For the two
  sampled builds after that date the documented-support baseline uses the last published list
  (b9642) rather than predicting FAILS for every model. The removal itself is reported.
- 2026-12-24 (setup, before any cell ran): b3269 built but failed its smoke test on every candidate
  tag because the setup script passed `-lv 4`, which that build does not accept (its help lists an
  older `--verbosity N`). Detection now requires the `-lv` short flag; setup was rerun with the
  builds cached, so b3269 is the sampled release, not a substitute.
- 2026-12-25 (**after the freeze and after test labels were read**): **deviation — two ablations
  fixed.** The design defines an ablation as the graph *without* a fact kind. Three ablations
  (types, weight files, MLX kernels) were implemented that way: the dropped kind is replaced by
  "every value is supported", so its rules can no longer fire. Two were not: `--drop pre` and
  `--drop kernels` (llama.cpp part) removed the facts without the replacement, so the negated
  premises `not pre_known(E, P)` and `not metal_kernel(E, T)` held for every query and the
  ablated graph predicted Fails almost everywhere (test macro-F1 0.423 and 0.647). The first test
  evaluation exposed this. `build_kg.py` now replaces the dropped kind as the other ablations do
  (for pre-tokenizers: every value any release or artifact header names). Verdicts of the full
  graph, the other five ablations and all four baselines are unchanged by the fix (checked query by
  query); only the two ablations changed. The freeze was re-made on the fixed commit, and the paper
  reports the deviation and both sets of numbers.
- 2026-12-25 (after the freeze, found with the fix above): **the reported explanation is not
  deterministic.** When several Fails rules fire for one query (for example an unknown architecture
  *and* an unknown pre-tokenizer), the evaluator keeps the first derivation it records, and that
  order follows Python's per-process string hashing. Verdicts are identical under every hash seed
  tried (10 seeds), but the single cause reported for a correct Fails changes, so the
  pre-registered RQ3 measure varies with the seed (0.675-0.798 over seeds 0-9). We report RQ3 as
  the mean and range over those 10 seeds, add (labelled exploratory) whether the logged cause is
  among *all* derived causes, and regenerate every archived prediction with `PYTHONHASHSEED=0` so
  the files reproduce exactly. Choosing the reported cause by the engine's load order would remove
  the arbitrariness; that is a design change after seeing results, so it is discussed, not applied.
- 2026-12-25 (after test labels were read; prompted by internal review round 1): **pre-registered
  analyses run late, and exploratory ones added.**
  - *Architecture ablation* (listed above among the source-tree ablations, missing from the first
    evaluation): `analysis/ablate_arch.py` runs the frozen `build_kg.py` with each release's
    architecture facts replaced by every architecture any release or artifact names; the frozen
    files are not changed. Test macro-F1 0.717 (Δ −0.125).
  - *Memory-budget sensitivity f ± 10%* and *δ = 0.05 / 0.25*: re-labelled with
    `make_labels.py --wss-scale 0.9|1.1` and `--delta 0.05|0.25`, scored by
    `analysis/supplementary.py` (point estimates; `results/supplementary.json`).
  - *Per-stratum tables* (pre-registered for every RQ1/RQ2 table) and per-class F1: from
    `results/eval_test.json` and `results/supplementary.json`.
  - *transformers fp32 reference check* (Labels section, at least three ≤3B models): written as
    `exec/ref_check_transformers.py` and queued on the Studio (`exec/refcheck_studio.sh`) for
    Qwen3-1.7B, SmolLM3-3B and LFM2.5-1.2B-Instruct. **Pass criterion, fixed before the result is
    read:** for each model and engine family, |engine reference − fp32| / fp32 ≤ 2%, comparing the
    llama.cpp reference with the llama-perplexity tokenisation and the MLX reference with the
    run_mlx tokenisation (the script reports both). A model that misses it is reported as such,
    and its base model's test labels are recomputed with the fp32 value as the reference, as a
    sensitivity (headline labels unchanged). Known before the result: for LFM2.5-1.2B the two
    engine references already differ (16.56 llama.cpp, 30.16 mlx-lm).
  - The LLM output limit of 1,024 tokens (`llm/llm_baseline.py`, fixed before the run) was not
    stated in this file; recorded here.
  - The time split is implemented as: base model first quantized before T, artifact commit dated
    before T, release dated before T (`make_labels.py`); "artifact created before T" above means
    that.
  - The design's ablation of configuration-key facts was not run: no rule reads key facts. The
    memory- and quantization-model ablations were added beyond the design.
  - Exploratory, labelled as such in the paper: the load-order choice among derived Fails causes
    (98.6% of correct Fails), model–model Cohen's κ for the issue extractors
    (`analysis/issue_kappa.py`), results on the two newest releases alone (fixed the same day: the first run matched only the
    llama.cpp release id, see review round 2, N1).
  - The 6,670 execution records are archived in `companion/results/runs.tar.gz`.

### 2026-12-25 (later) — changes after the external review (reviews/external_independent_R1.md)
All after the test labels were read; no frozen file (rules, parameters, graph builder, baselines)
changed, and `kg/freeze.py check` passes for every script below.
- **Paired comparisons.** The design's McNemar test on the shared sample treats queries as
  independent; they cluster in 45 base models, and a Fails cell repeats across the four device
  classes. The main comparison is now a paired cluster bootstrap of the macro-F1 difference
  (same resampled bases for both methods, 2,000 resamples, seed 4102), on all test queries and on
  the sample (`analysis/review_r3.py` → `results/review_r3.json`). McNemar stays in
  `results/eval_test.json` as the pre-registered secondary result.
- **RQ4 extractor breakage** (pre-registered, not measured before): the frozen v4
  `kg/collect_engines.py`, unchanged, on five llama.cpp builds after the last sampled date
  (b12974, b13119, b13360, b13646, b13719; 3–25 Dec 2026) and on mlx 0.33.0 with mlx-lm 0.32.2
  (no later mlx-lm exists) → `data/releases_post_freeze.csv`, `results/rq4_post_freeze_engine_facts.jsonl`.
  Result: no fact kind missing beyond `doc_model` (README list removed 2026-07-30).
- **Implementation details recorded:** an issue fact's range ends at the fix's merge date
  (`kg/validate_issues.py`), where this file says "the first sampled release containing the fixing
  commit"; the stability sample is chosen by a hash of the cell id (`exec/run_all.py`), where this
  file says "random (seed 4102)".
- **Exploratory, labelled as such:** reference perplexities per (base, engine) with the cross-engine
  ratio (`results/references.csv`) and a sensitivity without bases whose reference is above 50 or
  whose engines differ by more than 5%; a sensitivity without the 13 bases the Hub tags
  image-text-to-text (`data/base_pipeline_tags.json`); the learned classifier with the graph's facts
  as features (`analysis/learned_facts.py` → `results/learned_facts.json`,
  `results/learned_facts_preds.jsonl.gz`).
- (after external review R2) `analysis/learned_facts.py` gains the variant `learned_facts_noage`
  (age feature held constant), chosen after the results were known; it replaces the earlier
  "extrapolation" reading of the equal-facts comparison, which the reviewer showed to be wrong.
- (2026-12-26) **fp32 reference check** (pre-registered in Labels, run late): `exec/ref_check_transformers.py`
  on the Studio CPU for Qwen3-1.7B, SmolLM3-3B and LFM2.5-1.2B (`results/refcheck/`), scored with
  `analysis/fp32_refcheck.py` → `results/fp32_refcheck.json` against the 2% tolerance fixed before
  the result was read. Five of six pass; LFM2.5-1.2B's llama.cpp reference is 10.8% low, and
  relabelling its 480 test queries with the fp32 value changes no label.
- (2026-12-26, after external review R3) The fp32 runs passed no `--revision`. The commits they used
  are recorded in `results/refcheck/revisions.json`; for LFM2.5-1.2B the weights, config and tokenizer
  are identical to the 2026-01-06 upload that the GGUF reference was converted from. The no-age
  variant's predictions are now archived in `results/learned_facts_preds.jsonl.gz`.
- (2026-12-28, after the results were known; **exploratory**) `analysis/load_level.py` →
  `results/load_level.json`: the four verdicts collapsed to FAILS against the rest, with the error
  rate per method and engine, cluster-bootstrap intervals and paired differences from the graph
  (2,000 resamples, seed 4102), the confusion matrices, the share of problem queries flagged and
  the precision of RUNS. It reads archived predictions and labels only; no rule, model, label or
  prediction changed. The paper now says "pre-specified", because this file was committed to a
  private repository and not to a public registry.
