# Contract study: inferring the version constraint that a model file does not declare

Written 2026-12-28, committed before any data below was collected. It extends `study_design.md`
(the execution study, whose results were known when this was written). It needs no model runs.
Not lodged with a public registry: "pre-specified", not "pre-registered".

## Question
A GGUF file does not say which llama.cpp releases can load it. Can the missing constraint
("needs llama.cpp >= bNNNN") be inferred from the engine's own source history, is it right for real
users, and what does it show about the ecosystem?

## Definitions
- A file f needs N(f): architecture, tokenizer model, pre-tokenizer (only where the loader reads it:
  vocabularies the release treats as BPE), tensor types, GGUF version. All are read from the header.
- A release e accepts A(e): the same five kinds, extracted from its source tree. Where a release has
  no check for a kind (pre-tokenizer names before the check was introduced), any value is accepted.
- e is compatible with f iff N(f) is a subset of A(e). The compatible set over all releases is a union
  of intervals. The **floor** of f is the first release of the interval that reaches the newest release;
  a file with no such interval is either *never supported* or *dropped*.
- The contract is a necessary condition. Files can satisfy it and still fail to load (missing keys,
  tensor shapes, memory). Studies B1 and B2 measure how often.

## What was known before writing
Execution-study results; the growth figure at 12 dates; that three GGUF tensor types were removed in
2024; the number of archived issues whose body contains the strings `general.architecture` (663), a
build number (622), both (511), `unknown model architecture` (19), `unknown pre-tokenizer` (8); repository
sizes; which apps have a llama.cpp pin; the layout of one issue log. No floor, lag, share or accuracy.

## A. Contract history
Every `b*` tag of ggml-org/llama.cpp from the first (b1046, 2023-08-24) to b13719 (2026-12-25). Extractor: that of the
execution study (same patterns) plus tokenizer models and pre-2024 file locations. Measures: additions
and removals per fact kind and month; share of releases that change the contract; whether the accepted
set is monotone; days between additions. The extractor must agree with the frozen facts at the 12 sampled builds
and 5 later ones (architectures, pre-tokenizers, types, GGUF version); any difference is reported.

## B. Is the inferred constraint right?
- **B1, executions (re-analysis, not confirmatory).** 203 GGUF files x 12 builds, both backends: does the
  floor fall between the last sampled build that fails to load the file and the first that loads it?
- **B2, field logs (confirmatory).** Issues of ggml-org/llama.cpp whose body holds a loader metadata dump and a
  build number. Input: the dump. Outcome: *contract failure* (unknown architecture / tokenizer /
  pre-tokenizer, invalid tensor type, unsupported GGUF version), *other load failure* (any other
  "error loading model" or failed-to-load message), *loaded* (a line only printed after
  loading: context construction, timings, server listening, or system info after load), else undetermined and
  excluded. The parser is written and debugged only on the 3,225 issues archived for the
  execution study; all other issues are the test set, scored once. One observation per issue: the first
  dump. A build number is used only if it is an upstream tag; if a commit hash is printed it must match the tag's
  commit, otherwise the issue is excluded as a fork or local build (counted).
  Primary measure: agreement of the predicted with the observed contract outcome (contract failure
  against not), with sensitivity, specificity and balanced accuracy, 95% cluster bootstrap over
  architectures (2,000 resamples, seed 4102). Success criterion: balanced accuracy >= 0.95 with a lower
  bound >= 0.90. Secondary: share of compatible predictions that hit another load failure (what the
  contract misses); results per backend named in the log. Every disagreement is read by hand and listed.
  Baselines: always loads; the README's supported-model list of that build.
  Caveat stated in advance: the log's error comes from the check that the extractor reads, so B2 tests
  extraction, build mapping and generality across hardware, not an independent notion of compatibility.
- **B3, publisher statements.** Census model cards (C) that name a minimum llama.cpp build: is the stated build
  below, at or above the inferred floor?

## C. Census of the Hub
Frame: every public model repository with the Hub's `gguf` tag on the collection day. Samples (seed 4102):
3,000 repositories by simple random sampling, and the 500 most downloaded (30 days). One file per repository, chosen by
hash among its .gguf files after dropping projectors (mmproj), importance matrices, adapters and shards other than the first.
The first bytes of the file give all metadata needed; tensor types come from the tensor table where it is
reached and otherwise from `general.file_type`.
Measures: share of files whose needs upstream has ever accepted; distribution of floors; share uploaded before
any upstream release could load them, and the lag; for files uploaded in the last 12 months, the share that a
release k months older than the upload cannot load (k = 0, 1, 3, 6, 12); share that declare a minimum
version in the header or the model card. 95% Wilson intervals; the two samples are never pooled.

## D. Applications that embed the engine
Candidates: llama-cpp-python, Ollama, LocalAI, LLamaSharp, node-llama-cpp, llamafile, GPT4All, llama.rn. Included if
the pinned upstream commit of each tagged release can be read from the repository and is an upstream commit.
Excluded ones are listed with the reason. Measures per application: age of the embedded engine at release and at the end of the
study; for every architecture added upstream in the application's window, days until the application's first release that includes
it (Kaplan-Meier, right-censored); share of the census's files from the last 12 months that its newest release accepts. Architectures
an application implements itself (Ollama's own engine) are counted as accepted where its source registers them.

## Deviations
Recorded here with date and reason.

- 2026-12-28, after reading development-set disagreements and before any held-out log was parsed or scored (B2).
  (1) The build is taken from the line that the loading program itself prints nearest before the dump, then from the reporter's
  stated version, because the two can differ (issue 8195 states b3262; its log shows build 2964). (2) A printed commit hash is
  resolved to any upstream commit, not only a tagged one; without a hash the number must be an upstream release. (3) Dumps of
  projector or adapter files are skipped, and logs pasted without line breaks are split.
- 2026-12-28 (D). An application is included if at least 95% of its releases since 2024-07 have a readable upstream pin:
  llama-cpp-python, Ollama, LocalAI and LLamaSharp. Excluded: node-llama-cpp (its repository says "latest"; the build is chosen
  at packaging), GPT4All (pins its own fork), llama.rn and llamafile (vendor modified copies in many releases).
- 2026-12-28 (C). The Hub listing was read once with file names; 242,776 repositories.

### 2026-12-28: B2 did not meet its criterion; B2b added before its data were opened
B2 was scored once (`results/field_test.json`): 175 usable logs, accuracy 0.983, but only 3 contract failures, so balanced accuracy is
0.83 with a lower bound of 0.49 against the criterion of 0.95 and 0.90. **The criterion is not met.** The parser and result stay as they are.
Recent llama.cpp builds print no metadata dump by default, and the issues with failures had mostly gone to the development set.

**B2b (second field test, designed after B2 was seen, on data not yet parsed).** Issues of ollama/ollama and abetlen/llama-cpp-python,
where the user states the application's version and the embedded engine is the pinned commit (D). This tests the contract through
a second layer, on other hardware and other users.
- Development: issues whose number mod 5 is 0. Test: the rest, scored once after the parser is committed.
- An observation is an issue with a resolvable application version and either (a) a contract error line that names the
  rejected value (architecture, pre-tokenizer or tokenizer), or (b) a load log: a metadata dump or the loader's printed architecture, with a
  loaded or other-failure outcome as in B2. The version must be a tagged release with an upstream pin; a log with several contract errors
  counts by its first.
- Prediction: the value or needs against the pinned state. For Ollama an architecture registered by its own engine, or
  added by its patches to llama.cpp if its source shows them, also counts as accepted.
- Measures as in B2 (sensitivity, specificity, balanced accuracy, bootstrap over architectures), per application and pooled, same criterion
  (0.95, lower bound 0.90). Architectures upstream never supported are reported separately, since rejecting them is
  easier: the *dated* subset holds only values that upstream accepts in some release, where the prediction depends on the version.
- The stated version may be wrong or the user may have several installed; errors are read by hand and kept as errors.
- (Same day, still before any B2b test data were parsed.) Two further sources of observations of kind (a), to have enough failures:
  held-out llama.cpp issues without a metadata dump (which B2 skipped unread), and issue bodies in any other GitHub repository
  found by searching for the loader's error strings, when they print an upstream llama.cpp build with its commit hash. They measure sensitivity;
  specificity comes from the load logs of (b). Ollama's own patches are read from its source at each tag: architectures they add
  count as accepted, and where they replace the unknown-pre-tokenizer error by a default, pre-tokenizers count as unchecked.
- (Same day, from the B2b development fifth, before the test part was scored.) (1) A log line printed by the llama.cpp embedded in Ollama is judged
  against that llama.cpp and Ollama's patches, not against the architectures of Ollama's own engine. (2) Outside the application trackers a build is
  resolved by hash; failing that, by the only release name in the text, ignoring links and lines that name a fixing build, and not newer
  than the issue. These "number only" observations are kept in the pooled result and also reported without them. (3) Development result: 77
  observations, 17 contract failures, sensitivity 0.88, specificity 1.00.
- 2026-12-28 (C), before the census was complete. In most files `general.file_type` follows the vocabulary and is not reached by the first
  512 KB. Where neither it nor the tensor table was read, the type named in the file name is used; where the name gives none, the type is
  left unknown and the floor is a lower bound. Checked on the 203 files of the execution study, whose tensor tables were read in full.
- 2026-12-28 (C). A file's upload date is the repository's creation date; for files whose floor is later than that, the date of the file's
  last commit is used instead.

### 2026-12-29: study E added, before any TensorFlow Lite source file or model file was opened
The second external review of our draft pointed out that TensorFlow Lite computes a `min_runtime_version` for each model from a table
kept by hand (operator, operator version → first release). That is a precedent for the idea and also an independent answer to test against:
GGUF has no declared minimum, TensorFlow Lite has one.
**Question.** Does the same inference (needs from the file, accepted values from every release's source, floor) reproduce the constraint that
another project maintains by hand?
- Contract: the (operator, version) pairs that `kernels/register.cc` registers for the built-in resolver in every final TensorFlow release
  from the first with TensorFlow Lite to the newest that still holds the file. Nothing is read from the hand-kept table.
- **E1, table.** For every (operator, version) pair in the newest `runtime_version.cc`: mined first uninterrupted release against the listed one.
  Pairs listed as pending are left out and counted; releases are compared by major.minor.
- **E2, files.** Public Hub repositories with a `.tflite` file: 500 by simple random sampling (seed 4102), one file each by hash. Needs are the file's operator codes, read
  by range request; the declared value is the file's `min_runtime_version` metadata. Files without a declared value, or
  declaring one but using only custom operators, are counted and left out.
- Criterion for each: exact agreement in at least 95% of comparable cases. Every kind of disagreement is examined, and we report who is wrong where the source decides it.
- Known before writing: that the table and metadata exist, and the names of these files. No value of either.

### 2026-12-29: corrections after the second external review
- **Container version.** The rule accepted GGUF version 2 and 3 files on b1046 to b1086, whose reader knows only version 1 (32-bit counts). Now rejected; all results regenerated.
- **Ollama's own engine.** The design counts architectures registered by it as accepted; the first draft reported lag without it and did not say so. Both are now reported.
- **Release before the first.** For uploads in early 2024 a release 6 or 12 months older may not exist; an index of -1 was read as the newest release. Such files are now left out and counted.
- **What the constraint would have told users.** Redone with newer releases only and with Ollama's own engine; the unexplained case is left out.
- **Stated minimums.** Cards are now also searched for minimums given as a commit, pull request, version or date.

### 2026-12-29: E1 did not meet its criterion; two boundary tests added before any of their loads
E1 (`results/tflite_table.json`): of 441 pairs in the hand-kept table, 351 (79.6%) have the mined release, 52 a later one, 37 an earlier one, 1 was never registered. **The 95%
criterion is not met.** Reading the source for three of the 37 shows the registration arriving after the listed release, so the table may be the side that is wrong.
Two tests with released programs decide such questions. Neither downloads weights or runs a model, and both run on a laptop.

- **E3, TensorFlow Lite boundary.** The 18 releases 2.5 to 2.22 (macOS arm64 wheels). For every (operator, version) pair that is in the table or was ever registered, the smallest model file with that one operator is
  given to the interpreter of each release. Outcome: the resolver's "Didn't find op" error, or anything else. Primary measure: agreement with the mined contract, criterion 0.99. For each pair where table and mined floor differ and the
  boundary lies in 2.5 to 2.22, the released interpreter decides which is right.
- **F, llama.cpp boundary.** For every distinct floor of the census (both samples) with a published macOS arm64 program at the floor, one file, chosen by hash among those with that floor, is
  loaded on the floor release and on the nearest earlier published release with a different contract state. The file holds the true header and tensor table; the weights are a hole in a sparse file (zeros). First a vocabulary-only load, which exercises the
  container, type, architecture-name and tokenizer checks; where it disagrees with the prediction, a full load. Outcome: contract failure as in B2, or not. Prediction: accepted at the floor, rejected
  before it. Measure: share of boundaries where both hold, criterion 0.95. Floors without a published program are counted. This replaces the reviewer's suggested runs on the study machine.
- Known before writing: which releases have published files for seven llama.cpp tags and which TensorFlow versions have arm64 wheels. No load.

### 2026-12-29: E2 did not meet its criterion; a load of the real files added
E2 (`results/tflite_files.json`): of 353 files with a declared minimum and an inferred floor, 229 (64.9%) agree, 87 declare a later release and 37 a release that by our contract cannot load the file. **The 95% criterion is not met.**
The declared value equals the maximum over the hand-kept table for 342 of the 353, so the table's errors reach published files. Added after seeing this (exploratory): every file that declares too low a release in the
tested range (2.5 or newer) and is smaller than 350 MB is loaded, unchanged, in the interpreter of the release it declares and in that of its inferred floor.

### 2026-12-29: changes to B, C and F, and an extension of F
- **Tensor types (C).** The census took one main type per file. After the external review it reads the whole tensor table of every file (`kg/census_types.py`); floors, shares and figures were regenerated. The main type alone gives another floor or status for 1.8% (random) and 1.5% (popular) of the files.
- **F, first run and corrections.** The first run used main types only. Of 121 boundaries 111 were exact. The other ten had three causes, all on the side of the test or of the needs: tensor types that the name of the file does not show (three files), split files, whose loader looks for the other
  parts first (five), and two builds between b2979 and b3295 whose vocabulary-only load does not reach the architecture check. The needs now come from the full table, the key `split.count` is renamed so that one part is loaded alone, and the last two were decided by the full load, as the design says.
  A message "unknown argument" for an option newer than the program led to a repeat without that option.
- **F, result.** 150 floors, 124 with a published program, 3 of which do not start because their archive lacks `libllama.dylib`. **121 of 121 boundaries exact; the 95% criterion is met.**
- **F, extension, written before any of its builds or loads.** For the other 29 floors (26 without a published program, 3 whose program does not start) we build the floor release and the release directly before it from the project's source, CPU only, and load the chosen file in the same way. Same prediction and
  criterion, reported separately, because we built these programs. Releases without a `tokenize` program use `main`, stopped as soon as it begins to load tensors, which is after all five checks. b1086, the release before b1087, has no message for a newer container: for a floor set by the container, any failure
  before that point counts as a contract failure. A release that does not compile with the present toolchain is counted and left out.
- **F, extension, changes after its first pass.** (1) `main` is now stopped after the tensors are loaded, not when loading begins, because the check that an architecture is implemented comes between the two. (2) As in F, a vocabulary-only load that disagrees with the prediction is followed by a full load with `main`: b1709 is one such
  case, since b1708 lists the name `gpt2` without a network for it. (3) Several builds of early 2024 crash without a message on an unknown architecture. The crash report shows a null name passed to `strlen` in the constructor of the model loader. Such a crash counts as a contract failure only if the same program loads a control file whose
  architecture it knows (`0xdecentparadox/sidekick`, `llama`); the outcome of the control is stored. (4) b4416 to b4514 refuse `make` unless `LLAMA_MAKEFILE` is set, and now it is. The floors concerned were run again.
- **F, extension, result (five kinds).** 29 floors: 21 exact, so the 95% criterion is **not met** for the programs we built. In six cases the new need is a tensor type and the older release (before b2420, March 2024) does not refuse it: integer types then had the next free numbers, so the release reads the tensors as 8-bit integers and aborts
  while loading (2) or at the first token (4), and the floor release works. In two cases (b2015, b2172) neither release loads the file, because it carries `rope_freqs.weight`.
- **Sixth kind added to the contract, 2026-12-29, after these results.** A check of the census showed that 373 files carry `rope_freqs.weight` with a floor before b3472, the first release that creates it, so 13.5% of the floors of the random sample were too early. The contract now has a sixth kind, the tensors a release creates for an architecture
  (`kg/tensor_history.py`, one general extraction, no special case for this tensor); a file needs the names in its tensor table that end in `.weight` or `.bias` (`kg/tensor_names.py`). Results on the executed loads are reported with five kinds, as pre-specified, and with six. The census, the lag and the boundary test are redone with six. User logs do not
  list tensor names, so the field tests keep five.
- **F, repeated with six kinds, written before the loads.** For every distinct floor of the new census, the published programs (or, without one, our builds) load the file up to the point where the loader has created all tensors, which is after all six checks, on the floor release and on the release before it with a published program and another state. Prediction and 95% criterion as before. In addition, every census file that five kinds
  accept on the newest release and six do not is loaded on the newest release with a published program: prediction, refusal.
  (Same day, after the 19 loads on the newest release and before any boundary load.) All 19 are refused, but only one with "wrong number of tensors": when a file names a tensor differently, the loader first misses the one it wants ("tensor ... not found"), or an earlier check stops a file of another converter. A contract failure of the sixth kind is
  therefore either message, and where a tensor is the predicted cause any load error counts if the release on the other side creates all tensors. The boundaries tested are the ends of support as well as the floors.
- **Tensors as a sixth need, wording.** The first draft called it "tensor names". b3269 lists the name `rope_freqs` for the architecture `llama` and does not create the tensor, so the need is the set of tensors a release creates.
- **Extraction of the sixth kind refined, 2026-12-29, while the boundary loads were running.** The first version gave a tensor all spellings that any architecture uses for it, so each architecture that creates `output_norm` was also credited with LFM2's `token_embd_norm`. Names are now taken from the architecture's own map (until b7433) or, while it existed (b7434 to b8693),
  from the list of tensors the loader accepts per architecture. The first version could only accept too much. 17 census files get another floor or a gap; the boundaries this adds are loaded with the rest, and results for boundaries that no longer exist are dropped.
- **Message for a withdrawn type.** The first pass at b4282 refused the file with "TYPE_Q4_0_4_4 REMOVED", which the test did not know as a contract failure. The pattern was added and that boundary run again.
- **Split files.** One part of a split file is loaded alone, and it cannot hold all tensors. Where only split files have a boundary, "missing tensor" at the accepting release does not decide it, and the boundary is counted as not testable.
- **R, regressions (exploratory; written before its loads).** Comparing the contracts of consecutive releases gives every case in which an architecture stops creating a tensor and creates it again later: `mpt` (b2249 to b2458), `phimoe` (b4464 to b4510), `lfm2` (b7434 to b7437), `lfm2moe` (b7434 to b7446), `minicpm` (b8517 to b8579), `granitemoe` (b8517 to b8693). For each we take one file with the tensor, the first by hash
  among the census files that need it, or, if there is none, the most downloaded repository of the Hub search for the architecture whose file has it, and load it with four programs: the last release before the loss, the first and the last with it, and the first after it. Prediction: accepted, refused, refused, accepted. Published programs where they exist (nearest with the same state), otherwise our builds.
- **F, repeated with six kinds, build problems.** The builds of releases since late 2025 use `llama-completion`, since `llama-cli` now needs the server. Programs whose archive lacks a library are replaced by our builds.
- **V, validation of the census shares by loading (written before its loads).** RQ4 says from the contract alone which recent files a release six months older than the upload cannot load. We draw from the recent open files (`data/census_recent_needs.json`, uploaded in the last 12 months) 200 of the random sample and 100 of the popular files, in the order of the SHA-256 of "V:" and the repository name. Each is loaded as in F
  with the newest published program (prediction: all tensors are created) and with the newest release six months older than the upload, or the nearest published one with the same contract state (prediction by the contract). Split files are drawn like others, but a "missing tensor" or "wrong number of tensors" does not decide a file of which one part is loaded, and it is counted apart.
  Measures: agreement on the older release, criterion 0.95 in each sample; the share that fails to load on it, against the share the contract gives for the same files; and, for sufficiency, the share of files accepted by the contract that load on the newest release.
- **F with six kinds, result.** 191 boundaries (184 starts, 7 ends); 6 that only parts of split files have are not testable. Published programs: 144 of 153 exact (94.1%), **criterion of 95% not met**. Our builds: 25 of 32. Reasons for the 16 others: the accepting release requires a tensor the file lacks (5) or stops at a metadata key outside the contract (4); the refusing release has no check for the value and aborts (7).
  All 212 loads with a predicted refusal failed, among them the 21 files that five kinds accept on the newest release and six do not.
- **R, result.** Six architectures in four releases; a public file for five; 20 of 20 loads as predicted (7 programs built by us, the others published).
- **V, result.** Agreement on the older release 195 of 198 (random) and 96 of 98 (popular); **criterion met**. All five errors are files the contract accepts. Newest release: 188 of 192 and 86 of 90 accepted files load. Four downloads that were reset were repeated.

### 2026-12-29: the other direction of the contract, written before its extraction and before any of its loads
The third external review (`reviews/external_jss_R3.md`) found that at 9 of the 169 boundaries we counted as exact the release after the boundary does not load the file either: it creates every tensor the file has, but with another shape (4), or it asks for a metadata key or passes a check that the file does not satisfy (5).
At b3426 this concerns 95 files of the random sample. We confirmed it in `results/boundary_six.jsonl`. The six kinds describe what the file needs and the release must know. What the release demands of the file was outside.
- **Contract with two sides.** (1) Needs, as before: names, types and tensors of the file that the release must know (six kinds). (2) Demands: what the loading code of the release requires of the file, that is, metadata keys that must be present with the expected type, tensors that must be present, the shape of each tensor, and explicit checks
  (assertions and `throw`) on the metadata.
- **Extraction.** Demands depend on conditions (a tied output, experts, the layer number), so a list of names is not enough. We interpret the source of the functions that read the hyperparameters and vocabulary and create the tensors, for every release, on the header of the file (`kg/loader_source.py`, `kg/loader_interp.py`). Values
  are concrete where the header determines them and *unknown* otherwise; both branches of an unknown condition are followed, and a release refuses a file only if every path that the interpreter cannot exclude ends in an error. Code it does not understand gives unknown values. The interpretation may therefore accept too much, as with the six kinds. No architecture, tensor or release is treated specially.
- **Development data.** All loads done so far (4,872 executions, 191 boundaries, 20 regression loads, 300 files of study V) were seen before and serve for development only. They are reported as such.
- **W, floors weighted by files (new, confirmatory).** 300 open files of the random sample and 100 of the popular one, drawn in the order of the SHA-256 of "W:" and the repository name, without files loaded in F, R or V. Each is loaded, up to the creation of all tensors, on its floor release (or the nearest later published program with the same contract for the file) and on the last release before the floor that refuses it (or the nearest
  earlier published one that refuses it). The program and the predictions are committed before the first load. Measures, for each sample: share of files that load on the floor release, share refused by the release before, share with both; criterion 0.95 for both. Parts of split files as in V.
- **X, new boundaries.** Every distinct boundary that the demands add or move, one file by hash, as in F.
- **P, later releases.** The extractor and interpreter, unchanged after W has been started, run on the llama.cpp releases published after the last release of the study; reported: whether the extraction works, and the loads of a sample of the newest census files on the newest of them.
- **Corrections to the interpreter while it was judged on the development data (before the plans of W and X were written and before any of their loads).** All are general readings of C++, none names a file or an architecture: (1) variables of an inner scope end with it; (2) older loaders do not compare trailing dimensions, which is read from the source; (3) the
  overload of `get_key_or_arr` for one value; (4) loaders inherited from a parent class; (5) `break`, `continue` and `return` in a loop whose range is unknown; (6) default arguments that stand in the declaration; (7) flags the interpreter does not know relax the check of the shape; (8) helper functions of the loaders are extracted and followed; (9) the macro
  `LLAMA_LOAD_LOCALS`, which declares the sizes since b9019 and had been dropped as a statement without effect; (10) a function sees its own variables and not those of its caller; (11) `int(x)` is a conversion and does not change x; (12) methods defined inside the struct of the hyperparameters (before b4382); (13) `return a * b` is a product and not a declaration. Without 9 to 13 many sizes were unknown,
  so shapes were not compared. After them the expected value of 99.8% of the tensor dimensions is known (`analysis/interpreter_coverage.py`), and no load of the development data contradicts a refusal.
- **Applications that switch a check off.** Some Ollama releases do not enforce the pre-tokenizer check. For programs that refuse a file only for its pre-tokenizer, the demands are judged with the default pre-tokenizer, and the result is used only for those applications.
- **Two more corrections, same phase.** (14) The last argument of `get_key` is called `optional` in b1600 and `required` everywhere else, with the opposite meaning. The interpreter had read it as `required`, so it refused every `llama` file for b1600. We found this while reading the source behind each loss of support that a comparison of consecutive releases reports. (15) Two programs that
  differ only in such a flag were merged and are now kept apart.
- **Released programs that do not start** (an archive without a library) cannot decide a boundary and are not chosen. Where no published program can stand on a side of the boundary, both consecutive releases are built from source, as in F.
- **D, the newest release (confirmatory; written before its loads).** Every census file, other than parts of split files, that meets all six needs of the newest release but not its demands is loaded with the newest published program. Prediction: refused.
- **Measures of W, X, D and P, one rule for all loads.** A program accepts a file if it creates all its tensors, and refuses it if it ends with an error before that. A boundary is right only if the release predicted to accept accepts *and* the one predicted to refuse refuses. (In F a boundary also counted as exact when the accepting release failed on something outside the contract. The review objected to that, and it is no longer done.)
  It is reported apart whether the refusal is at the check that was predicted, judged by the text of the error. Programs that do not start and timeouts decide nothing, and parts of split files as in V (`analysis/two_sided_summary.py`).
- **P, exact definition (written before the extraction on the later history).** Extractors and interpreter as in the commit that adds the plans of W, X and D. History: the releases published after b13719 up to the day of the study. Files: (a) the repositories created from 2026-12-22 on that have the Hub's `gguf` tag, an open file and no place in the census sample, in the order of the SHA-256 of "P:" and the name, the first
  100 whose header can be read; one file of each as in the census (`kg/recent_sample.py`). Each is judged and loaded twice, with the newest published program and with the last one published before 2026-06-29, six months earlier. (b) Every census file whose verdict on the newest release differs from that on b13719. Criterion: 95% agreement of verdict and load on both releases for (a).
- **During W.** Published programs that turn out not to start (b4514 and its neighbour: the archive's program does not find its library) are replaced by our builds of the two releases at the boundary, as in F (`--replace-dead`). The predictions stay the same.
- **Results of W, X, D and P** (`results/two_sided_summary.json`). All 730 predicted refusals were refusals; with published programs the message is that of the predicted check in 603 of 614. W: 273 of 290 random files right (94.1%, **criterion not met**) and 81 of 85 popular ones (95.3%, met). 16 of the 17 errors in the random sample are one cause: from b1285 on the loader no longer asks for vocabulary scores, but its tokenizer cannot
  encode a line break for BPE vocabularies before b1311, five days later (checked afterwards: b1309 refuses and b1311 loads all 16, `results/tokenizer_repair.json`). X: 206 of 212 (97.2%); published programs 176 of 179. D: 35 of 35. P: 92 of 93 on b13792 and 100 of 100 on b9837, **criterion met**. The interpreter was not changed after W, X, D and P, and all numbers of the paper come from the version tested. Two weaknesses it showed are left as they are: a flag that is one of two values, both of which require a tensor, becomes
  unknown (b10212), and a lookup of tensor data by name in newer loaders is not followed.

## Second reader for the demand side: Hugging Face `transformers` (design fixed 2026-12-29, before any file was sampled)

**Why.** The fourth external review noted that the demand side, the new part of the contract, rests on one engine. `transformers` is a second reader with the same problem and a different
language: a model repository carries a `config.json`; the library reads it with a class it looks up by `model_type` (a need) and that class checks the values (demands). The file declares no minimum.
It carries a stamp, `transformers_version`, of the release that wrote it. The project states as a principle that an artefact once loadable stays loadable.

**Scope.** Only the first step of loading: `AutoConfig.from_pretrained` on the file. A release that refuses here cannot load the model; one that accepts may still fail later (weights are not read).

**Releases (T).** All final releases on PyPI from 4.0.0 (November 2020) to 5.27.1 that are not withdrawn and have a tag in the repository.

**Method.** The reader is Python, so its code needs no interpreter of ours: for each release we take `src/transformers` from the source history and run its own configuration code on the file, with the network off. The release is
not installed. All releases share four environments (Python packages the library depends on: `huggingface_hub` 0.25.2 for releases before 4.49, 0.x before 5.0, 1.x before 5.18, 2.x after), and the library's check of dependency versions is
switched off. A refusal is a *need* if a model type is looked up and not found (top level or nested), else a *demand*, identified by the line that raises. Import errors of the shared environment are neither and are reported.

**Files.** Frame: all repositories with the Hub tag `transformers`. Samples: 3,000 at random (seed 4102) and the 500 most downloaded. Left out, with counts: gated or deleted, no `config.json`, not valid JSON, no `model_type`, `auto_map` (the repository brings its own code).

**Measures.** (1) Floor of each file; share of floors set by a demand; what `model_type` alone would give. (2) Losses: releases that refuse files their predecessor accepted, whether and when repaired; and a *replay* that uses at each release only files of repositories
that existed on that day. The same replay is computed for llama.cpp. (3) Share of files that the newest release, and a release six and twelve months older than the repository, cannot load. (4) The stamp against the floor.

**Test with real installations (Y).** Predictions are committed first. Y1: 300 random eligible files, each on its floor release and on the release before it, installed from PyPI with the dependencies that were current on the day after the release (`--exclude-newer`). Y2: for each release that loses files, one file per distinct
raising line, on that release and the one before; the same for the repair. **Criterion:** 98% of Y1 files with both verdicts right. Files whose floor is 4.0.0 have only one load.

- **Results of the second reader** (`results/transformers.json`, `results/transformers_installs_summary.json`). 216 releases, 2,352 files (1,979 random, 373 popular). **Y1: 295 of 300 files right (98.3%), criterion 98% met**; 116 of the 300 have floor 4.0.0 and one load only, of the other 184, 179 are right. Y2: 26 of 27. All six errors are one cause: 5.4.0 refuses the file only together with
  `huggingface_hub` 1.9.0 or later, which appeared a week after it and no longer takes a truth value for an integer; our shared environment had the newest version, the installations that of the day. We therefore judged the 5.x releases a second time with the version of `huggingface_hub` that was current at each release (`history.py --hubs`, `results/transformers_day.json`, exploratory): all 532 distinct loads agree.
  The paper gives both. Deviations from the design: 17 releases before 4.17 were installed with a later `tokenizers`, because no wheel of the pinned version exists for this machine; 4.0.0 was run without torch. Neither concerns reading a configuration.
- **Y3** (added now, predictions committed before the loads): the files whose own stamp names a release that refuses them, on that release and on their floor. **Result:** all 38 (12 random, 26 popular) are refused by the stamped release, at the predicted line, and load on the floor. With these, the judgement with the dependencies of the day agrees with all 606 distinct loads.
- **After the fourth external review** also: the first side alone on test W, X split into repeated and new boundaries, intervals that resample floors, the replay with files that existed (`analysis/replay.py`, `analysis/review_r4.py`). X covers all boundaries and not only those the demands add or move, as announced: we widened it before the predictions were committed.

## The reach of a version table (exploratory, 2026-12-29, after the fifth external review)
The review showed that 99 of the 120 floors that we had put down to demands in `transformers` rest on one name, the type of position scaling (`llama3`), which the class compares with a list. By our own definition that is a need, and it is now treated as one.
We then asked for every refusal in both projects whether a table with one row per item could hold it. Classes: a name on a list, a tensor name, a single fact (the file lacks x, or one value has a form the release does not take), or a relation between values.
"Lacks x" is a relation if another census file of the same architecture lacks x too and the same release loads it (parts of split files left out); this condition was added after the first counts, which had taken every missing key or tensor for a single fact. `analysis/table_ladder.py` recomputes the floors with each class of rows added. The first run of the check on the 96 files of the Mistral-Nemo floor used headers with some keys missing and gave a wrong count; the script reads the full headers.
Result: `results/table_ladder.json`. Intervals for facts and relations resample floors, since both shares rest on a few families.

## A table written in advance (exploratory; asked for by the sixth external review; these rules are committed before the first count)
The reach of a table was judged with all files at hand. A table in use must answer for files uploaded after its rows were written. No load is made; the reference is the whole contract, so the counts say how far a table falls behind the analysis, not how often a program agrees.
- **Day of a file.** The creation of its repository (`createdAt`; the file may be younger).
- **T1, the table of the day.** For each file, only the releases published up to its day count. The answer is the floor among them, or "none" if the newest of them refuses the file. Three tables, each as favourable to the table as possible: (a) all names and types known to these releases; (b) with their tensor names, both taken from the source; (c) with every demand that some census file of an earlier day had
  already failed, identified by architecture, kind of check and key or tensor without the block number. Such a row is applied exactly to the files that fail the check, so it never misses and never hits wrongly. What (c) misses is a check that no earlier file had shown. Files before the first release are left out.
- **T2, a table that ages.** The table is written on 1 January 2025, 1 July 2025, 1 January 2026 and 1 July 2026 with rows (a), (b), (c) as known on that day, and answers for all files of later days. Reference: the floor among all releases of the study. A file with a name the table lacks gets no answer.
- **Sample size.** Row (c) learns only from the census, so a check may have been shown by a file we did not sample. (c) is therefore repeated with the earlier files thinned to a half and a quarter (20 draws); the trend shows how much a larger sample would teach.
- **Samples.** Random and popular apart; rows are learned from both together. Both readers; `transformers` with the dependencies of the day.
- **Reported whatever comes out**: shares for (a), (b), (c); the number of files that needed a check seen before by no file; the distinct checks and the days between a check's first and second file.
- **Result** (`analysis/table_in_advance.py` → `results/table_in_advance.json`). T1: random llama.cpp files 68.9% (a), 89.2% (b), 98.7% (c) of 2,857; popular 75.3, 94.6, 97.5% of 478; a demand decides for 309 and 26 files, 36 and 12 of them the first to show it. `transformers`: 99.4 and 99.6% of 1,979; popular 100% of 373. Thinned to a half and a quarter, 48 and 63 random files are first instead of 36.
  T2: a table of 1 January 2026 has the floor of 52.8% (random) and 9.3% (popular) of the later llama.cpp files, mostly because it lacks a name they use (46.7% and 89.7%). A second, naive implementation gave the same three counts for the random llama.cpp files. The outcome is more favourable to tables than the paper had claimed ("only the code can tell"), and the paper now says so.
- **Corrections after the sixth external review.** `table_ladder.py` separates the architecture (31.3%) from the container version (45.3%), counts the `transformers` files that were loaded on the floor used (295; five have another floor with the dependencies of the day), and tests one row with a condition (`llama`, key length times heads differs from the embedding length): it covers all 96 Mistral-Nemo files and takes the table to 99.2%.
- **Corrections after the seventh external review** (`analysis/review_r7.py` → `results/review_r7.json`). We had read T2 as "a table ages". The whole contract frozen on 1 January 2026 does no better (516 against 512 of 970 random files, 32 against 30 of 321 popular ones), and on the releases that existed both agree for 99.6% and 99.4%; the claim is withdrawn. Of the 48 files that are the first of their kind, 14 had been loaded on both sides of their floor (13 right), and of those without a floor the newest program had refused all 20 it was given.
  One account supplies 928 of the 2,857 random files. For the share that a release six months older cannot load (39.1%) resampling owners gives 34.9 to 45.9%, resampling floors 21.9 to 57.1%.
