# AI verification log

Format: CLAUDE.md § "AI log". The AI fills in only **AI output** and **Suggested check**.
The *Check / Result / Correction / Re-check / Impact* fields record **our** checks and are filled in by us.

AI tool used in the entries below unless stated otherwise: Claude Code, model `claude-opus-5-5`.

---

### 2026-12-21 — Label scoring method (how to read label log-probs from Qwen)
- **AI output:** Advice for `src/score.py::score_batch`: use one forward pass (`model(**inputs)`, not `generate`), take
  the logits at the last real position, apply `log_softmax` over the full vocabulary, then index the `positive` /
  `negative` token ids.
- **Suggested check:** For 1 prompt, compute the same two numbers by hand in a notebook (forward pass, then
  `log_softmax` on `logits[0, -1]`, then index) and compare them with `score_batch`. Also print
  `exp(logp_pos) + exp(logp_neg)` on ~20 clean prompts: if it is small, the model's first answer token is usually
  something else (e.g. `Positive`, a space, `The`) and the comparison happens in the tail of the distribution.
- **Check:** Tested model(**inputs) instead of generate
- **Result:** The code passed the tests it previously failed
- **Correction / Re-check / Impact:** /

### 2026-12-21 — Claim: left padding does not change scores (RoPE)
- **AI output:** Claim that with left padding, `logits[:, -1, :]` is the last real token for every row, and that the
  shift in positions caused by the pad tokens should not change the scores (apart from fp16 rounding) because Qwen
  uses rotary position embeddings, which depend only on relative positions, and pads are hidden by the attention mask.
  Not checked against the `transformers` source for the installed version.
- **Suggested check:** The invariant test "batched and unbatched scores agree within 1e-4", run on prompts of very
  different lengths, for both models. If it fails, check how `position_ids` are built when not passed in.
- **Check:** The tests failed again, but we later found out that it was just a fp16 precision issue and ran the tests on fp32
- **Result:** On fp32, the tests passed
- **Correction / Re-check / Impact:** /

### 2026-12-21 — Claim: `from_pretrained` returns the model in eval mode
- **AI output:** Claim that Hugging Face `from_pretrained` already calls `model.eval()`; advice to call it explicitly
  anyway, together with `torch.inference_mode()`.
- **Suggested check:** Print `model.training` right after loading (expect `False`). Score the same prompt twice and
  compare: the values should be identical.
- **Check:** Checked the Hugginf Face doc
- **Result:** The claim was correct
- **Correction / Re-check / Impact:** /

### 2026-12-21 — Review of `score.py`: label-token check and numerical precision
- **AI output:** Two review points on `src/score.py`.
  (1) `label_token_ids` assumes the tokens of `prompt + "positive"` start with the tokens of `prompt`. If BPE merges
  across the boundary, `p_ids[k:]` is wrong with no error. Suggested asserting the prefix matches.
  (2) Suggested slicing the last position, converting to float32, then `log_softmax` (instead of `log_softmax` on the
  full fp16 tensor), to save memory and reduce rounding.
- **Suggested check:** (1) For both models, check `encode(prompt + "positive")[:k] == encode(prompt)` and that
  `decode([p_id])`, `decode([n_id])` give exactly `positive` / `negative`. (2) Compare fp16 and float32 `log_softmax`
  results on a few prompts and note the size of the difference.
- **Check:** Ran the quick suggested checks in a notebook
- **Result:** The review points turned out to be irrelevant
- **Correction / Re-check / Impact:** /

### 2026-12-21 — Test plan for `tests/test_score.py`
- **AI output:** A list of tests for `score.py` (tokenizer-only tests, `predict` toy cases, GPU tests for batched vs
  unbatched, determinism, order invariance, obvious sentences, label-token mass). Given as a list; the tests themselves
  are written by Grégory.
- **Suggested check:** Compare the list with the CLAUDE.md invariants that concern `score.py` and confirm each
  invariant has a test. Introduce a deliberate bug (e.g. right padding, or `>=` in `predict`) and confirm a test fails.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-21 — Advice: running the model tests without a GPU
- **AI output:** Advice to keep the GPU model tests and to also run them on CPU in float32 with the 1.5B model
  (marked slow). Claim: a CPU pass catches logic bugs (padding, indexing, order) but does **not** prove that the
  1e-4 batched-vs-unbatched tolerance or exact determinism hold on GPU in fp16. Those need a run in the real setup
  (Kaggle).
- **Suggested check:** Run the full test file once on the Kaggle GPU with both models in fp16, and record whether the
  batched-vs-unbatched and determinism tests pass there as well as on CPU.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-21 — Test file `tests/test_score.py` and `pytest.ini` written by the AI
- **AI output:** `tests/test_score.py` (8 fast tests: messages, prompt ending, label tokens single/distinct/decode,
  no BPE merge at the label boundary, `predict` toy cases and int output; 8 `slow` model tests: load setup, left
  padding, output range, batched vs unbatched within 1e-4, determinism, order invariance, 6 hand-written obvious
  reviews, label mass > 0.5). `pytest.ini` (import path, `slow` marker, slow tests off by default).
  Choices made by the AI that need a human decision: the placeholder `INSTRUCTION`, the 6 obvious reviews, and the
  0.5 label-mass threshold (a guess, not based on any measurement). Not covered: the `ValueError` paths of
  `label_token_ids` (the labels are hard-coded, so they can't be triggered without changing the function).
  First local run (CPU, 2026-12-21): fast tests 13 passed, 2 failed (`predict` returns `None`); every slow test
  errored when loading the model because `device_map=` in `load_model` needs the `accelerate` package, which isn't
  in `requirements.txt`.
- **Suggested check:** Read each test and confirm it tests what its docstring says. Plant bugs one at a time
  (right padding, `>=` in `predict`, `[:, 0, :]` instead of `[:, -1, :]`) and confirm at least one test fails for
  each. Run `pytest -q -m slow` on the Kaggle GPU and look at the printed label mass before accepting the 0.5
  threshold.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-21 — Design advice for `src/run.py`
- **AI output:** A function list for `run.py` (load data, condition ids, condition list, subsets, corruption, batched
  scoring, result frame, completeness check, CLI). Design points proposed by the AI:
  (1) seed the corruption **per sentence** from `(seed, id)`, so a sentence's corruption doesn't depend on which other
  sentences are in the run (otherwise H1 subsets and the pilot would see different typos for the same sentence and seed);
  (2) write `results/corruptions/{condition_id}.csv` once and reuse it for every model, so H4 compares models on
  identical corrupted text;
  (3) the H1 subset depends only on `k`, so both arms and all seeds share it;
  (4) write each CSV to a temporary file and rename it at the end, so a crash never leaves a file that looks complete.
  Open design question raised, **not decided**: for `location=instruction`, one corrupted instruction per sentence or
  one per condition. The AI recommends per sentence; this needs a team decision (PLAN §2).
- **Suggested check:** (1) Corrupt the same sentence inside the full set and inside a 10-sentence subset with the same
  seed: outputs must match. (2) Regenerate a corruption file and compare it with the saved one. (3) A test that
  both H1 arms get identical ID sets for each `k`. (4) Kill a run mid-condition and confirm the rerun redoes that
  condition and skips the finished ones.
- **Check:** All of the design choices and list of functions where followed as they seemed
  reasonable
- **Result:** /
- **Correction / Re-check / Impact:** /

### 2026-12-21 — Spec advice for `run.py::condition_id`
- **AI output:** A spec for `condition_id`: format `{error_type}_{loc}_{r<percent>|k<k>}_s{seed}`, `clean` for the
  baseline; location codes in one explicit dict (`sentiment → sent` from the CLAUDE.md example); validation rules
  (exactly one of `rate` / `k`; rate goes with instruction/review, `k` with sentiment/other; raise on anything else);
  a parse function for a round-trip test. Open questions raised, **not decided**: the code for `instruction`, the
  units of the `rate` column (fraction vs percent), and what goes in the `seed` column for `clean`.
- **Suggested check:** Assert the exact CLAUDE.md examples (`typo_review_r10_s1`, `typo_sent_k2_s0`, `clean`);
  check that `condition_id` gives a different ID for every condition in `build_conditions()`; round-trip every ID
  through the parser.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-22 — Rules 6 and 7 of `condition_id` written by the AI, and review of `condition_id`
- **AI output:** In `src/run.py`: `_check_whole_percent(rate)` (rule 6: a number in (0, 1] that is a whole
  percentage, so `0.125` and `10` raise) and `_check_int(name, value, minimum)` (rule 7: an integer, `bool` rejected,
  numpy integers accepted), called for `rate`, `k` (≥ 1) and `seed` (≥ 0) in corrupted conditions. **This assumes rate
  is a fraction**, which is still an open team decision. The seed rule for `clean` is left alone (also open).
  Ran the helpers by hand on 2026-12-22: the cases above behaved as described.
  Review of Grégory's `condition_id`: `&` / `|` between comparisons raise `TypeError` on every call (operator
  precedence); the rate/k vs location check is inverted (it rejects the valid cases); rule 5 and the return
  value are missing.
- **Suggested check:** After the fix, run the CLAUDE.md examples (`clean`, `typo_review_r10_s1`, `typo_sent_k2_s0`)
  and one invalid input per rule; confirm that `rate=10` raises if the team decides rates are fractions, or change
  rule 6 if the decision is percentages.
- **Check:** Ran the suggested checks
- **Result:** Checks passed
- **Correction / Re-check / Impact:** Kept the function rewritten by AI

### 2026-12-22 — `run.py::condition_id` rewritten by the AI
- **AI output:** Rewrote `condition_id` in `src/run.py` (at Grégory's request), with the constants `ERROR_TYPES`,
  `LOCATION_CODES`, `RATE_LOCATIONS`, `COUNT_LOCATIONS`. Rules 1–7 each have their own check and message; the function
  returns the ID string. Choices made by the AI that are **open team decisions**: `instruction → instr`; rates are
  fractions (`0.10`); `clean` takes no seed (`seed` must be `None`, so the CSV `seed` column would be empty for clean);
  grammar follows the same rate/k split as typos (rate on instruction/review, `k` on other), which PLAN §2 doesn't
  spell out.
  Manual run on 2026-12-22: the 3 CLAUDE.md examples give the expected IDs; 17 invalid inputs (at least one per rule)
  all raise `ValueError`; the 31 typo conditions of PLAN §2 give 31 distinct IDs. No pytest file yet.
- **Suggested check:** Read each rule against the spec in the earlier entry. Turn the manual run into
  `tests/test_run.py` (valid examples, one invalid input per rule, uniqueness over `build_conditions()`).
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-22 — Toy check cell for `run.py::make_result_frame` (notebook, written by the AI)
- **AI output:** New last cell in `exploration.ipynb`: a 3-sentence toy subset (IDs 3, 17, 42, non-contiguous index
  on purpose), made-up log-probs covering pos > neg, pos < neg and a tie, then asserts on the column order, IDs, gold,
  scores staying next to their ID, `pred == [1, 0, 0]` (worked out by hand), `condition_id`, `Int64` for `k` / `seed`,
  and a CSV round trip in memory. The asserts were run on 2026-12-22 against a throwaway reference implementation
  (not Grégory's code) and passed, so a failure in the notebook points at `make_result_frame`, not at the cell.
  The cell assumes two choices: `k` / `seed` use the nullable `Int64` dtype, and `run.py` can be imported as
  `src.run`.
- **Suggested check:** Recompute the expected `pred` values by hand from the made-up log-probs. Change one expected
  value on purpose and confirm the cell fails.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-22 — Design advice for `check_complete`, `is_done`, `write_csv_atomic`, `main` in `run.py`
- **AI output:** Specs for the four functions. Design points proposed by the AI:
  (1) `check_complete` checks duplicates separately from set equality (a set comparison alone misses duplicated IDs);
  (2) `is_done` returns `False` only when the file is missing and **raises** when a file exists but fails the check
  (with atomic writes, a bad file means something changed and should be looked at, not overwritten silently);
  (3) claim: `os.replace` is atomic only when the temporary file is on the same filesystem, so write it next to the
  target; the temporary name must not end in `.csv`, so nothing that globs `results/*.csv` picks it up;
  (4) `--pilot` and `--limit` runs write to their own folders (e.g. `results/pilot/`, `results/debug/`), because the
  same condition ID on a different subset would otherwise clash with the full run;
  (5) load the model only if at least one condition still has to run.
- **Suggested check:** On the toy frame: dropping a row, duplicating a row and adding an extra ID each make
  `check_complete` raise. Interrupt `write_csv_atomic` (e.g. raise after writing the temp file) and confirm no `.csv`
  appears. Run `main` twice on `clean` and confirm the second run skips it.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-22 — `check_complete`, `is_done`, `write_csv_atomic`, `main` written by the AI in `run.py`
- **AI output:** In `src/run.py`: the four functions, plus helpers `known_conditions` (only `clean` for now),
  `reviews_for` (raises `NotImplementedError` for corrupted conditions), `pick_device`, `parse_args`, and constants
  `INSTRUCTION = None`, `SST2_FILE`, `RESULTS_DIR`, `PILOT_DIR`, `DEBUG_DIR`, `DEFAULT_BATCH_SIZE`, `CLEAN`; the
  `__main__` guard. Changed Grégory's import to `from src.score import ...` (needed for `python -m src.run`).
  `main` refuses to run while `INSTRUCTION` is `None`; `--pilot` raises `NotImplementedError` until `corrupt.py`
  exists; `--limit` writes to `results/debug/`.
  Manual run on 2026-12-22 (toy frames, temporary folders, model loading replaced by a stub that fails if called):
  `check_complete` passes the toy frame and raises on a dropped row, a duplicated row, a replaced ID, an empty
  `logp_pos` cell and two models in one file; `write_csv_atomic` leaves no `.tmp` file and the CSV round trip is
  identical; `is_done` gives `False` / `True` / raises as specified; `parse_args` rejects an unknown model, a missing
  `--conditions`/`--pilot`, both together, and `--batch-size 0`; `main` skips a complete file **without loading the
  model**. **Not tested:** the scoring path of `main` (blocked by `predict` returning `None`, `score_all` returning
  tensors, and `device_map` needing `accelerate`).
- **Suggested check:** Once those three are fixed: `python -m src.run --model qwen1.5b --conditions clean --limit 10`
  writes `results/debug/qwen1.5b__clean.csv` with 10 rows; the same command a second time prints "skip" and does
  not load the model; delete one row by hand in that **debug** file and confirm the next run raises.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-22 — Fix for `load_model` needing `accelerate`
- **AI output:** Advice to drop `device_map=device` from `from_pretrained` in `src/score.py::load_model` and move the
  model with `.to(device)` instead, so no new dependency is needed. Kept `torch_dtype=` rather than the newer `dtype=`:
  checked in the installed transformers 5.27.1 source that `torch_dtype` is still accepted (with a deprecation
  warning), while `requirements.txt` allows versions back to 4.43, where `dtype=` may not exist.
- **Suggested check:** After loading, print `next(model.parameters()).device` and `.dtype` (expect `cuda:0` /
  `torch.float16` on Kaggle, `cpu` / `torch.float32` locally). Then run `pytest -q -m slow`, which errored on this before.
- **Check:** Checked Hugging Face doc
- **Result:** Ok with the proposed changes
- **Correction / Re-check / Impact:** Implemented the recommended changes

### 2026-12-22 — Status review of `score.py` and `run.py`
- **AI output:** Review of both files. Ran on 2026-12-22: `pytest -q` gives 14 passed, 1 failed
  (`test_predict_returns_ints`: `predict` returns floats); the notebook toy cell for `make_result_frame` fails on the
  `Int64` check for `k` (dtype `object`; `pred` is also float). Found by reading, not run: `score_batch` returns
  `logp_pos.numpy` (the method, not an array, and no `.cpu()`); `score_all` still joins with `torch.cat`.
  Slow tests **not run**: only ~3 GB of free RAM, not enough for the 1.5B model in float32.
- **Suggested check:** After the fixes: `pytest -q` all green, the notebook toy cell passes, then `pytest -q -m slow`
  and `python -m src.run --model qwen1.5b --conditions clean --limit 10` on Kaggle.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-22 — `run.py::make_result_frame` rewritten by the AI
- **AI output:** Rewrote `make_result_frame` (at Grégory's request) and added `RESULT_COLUMNS`. Raises if the number
  of scores differs from the number of sentences; takes `id` / `gold` as numpy arrays (no alignment on the subset's
  old index); `k` and `seed` as nullable `Int64`; `rate` as float (NaN when `None`); columns returned in data-contract
  order. Also reviewed Grégory's fixes to `score_batch`, `score_all`, `predict` (correct); suggested moving `.float()`
  before `log_softmax` in `score_batch` (not done; Grégory's call).
  Ran on 2026-12-22: the notebook toy cell passes all its asserts; a `clean` frame has empty `rate` / `k` / `seed` and
  passes `check_complete`; a length mismatch raises; `pytest -q` 15 passed. Slow tests still not run.
- **Suggested check:** Rerun the notebook toy cell yourself. On Kaggle, run
  `python -m src.run --model qwen1.5b --conditions clean --limit 10` (with an instruction set) and open the CSV.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-22 — Design advice for `src/stats.py`
- **AI output:** A function list for `stats.py` (core statistics, data loading and pairing by ID, one table per
  hypothesis, figures, CLI). Proposed by the AI:
  (1) McNemar as the exact binomial test on the discordant pairs (`scipy.stats.binomtest(b, b + c, 0.5)`), returning
  p = 1 when b + c = 0; claim: for b = 8, c = 2 the exact two-sided p is 112/1024 = 0.109375 (worked out by hand and
  matched with scipy 1.17.1 on 2026-12-22);
  (2) paired bootstrap that resamples **sentence IDs** (the same draw for both arms), percentile 95 % CI;
  (3) H4 as a bootstrap of the difference of drops, resampling IDs shared by both models;
  (4) pairing always through an explicit ID join that raises if the ID sets differ.
  Open design question raised, **not decided**: how to combine the 3 seeds (PLAN doesn't say). The AI suggests
  per-sentence correctness averaged over seeds for the effect size and bootstrap CI, and McNemar per seed (all three
  reported), rather than pooling sentence×seed rows (which counts each sentence 3 times as if independent).
  Also open: whether to correct for multiple tests (e.g. Holm within each hypothesis).
- **Suggested check:** Compute the b = 8, c = 2 McNemar p by hand (2 × (1 + 10 + 45) / 2¹⁰) and compare with the
  code. Check the bootstrap on a toy case where every sentence has the same difference (the CI must collapse to that
  value). Decide the seed handling with Clovis and record it here.
- **Check:** Went with the suggested AI plan, documented myself on the statistics used
and why they would be pertinent for our experiments
- **Result:** Accuracy naturally kept, bootstraps a good idea for a more robust evaluation. Doubts about the utility of the McNemar tests, but still kept for now
- **Correction / Re-check / Impact:** /

### 2026-12-22 — Review of Part 1 of `src/stats.py`
- **AI output:** Review of Grégory's `accuracy`, `mcnemar`, `bootstrap_ci`, `paired_bootstrap_diff`,
  `diff_of_diffs_bootstrap`. Ran on 2026-12-22 with toy inputs:
  `mcnemar` raises on numpy arrays (`and` between arrays) and on b + c = 0 (`binomtest(0, 0)` raises, so p = 1 must be
  handled explicitly); `bootstrap_ci` fails on a Python list; `paired_bootstrap_diff` fails on boolean arrays
  (`pred == gold` gives booleans) and **silently broadcasts** a length-1 array against a length-3 one, returning a wrong
  result with no error; `diff_of_diffs_bootstrap` gives the right numbers on the "only the small model drops" case,
  but its variable names `hi` / `lo` are swapped (the output order is right by accident) and the first three lines
  are dead code. `bootstrap_ci` on all ones gives (1, 1, 1) as expected.
- **Suggested check:** After the fixes, the tests in `tests/test_stats.py` (to be written) for: b = 8, c = 2 →
  p = 0.109375; b = c = 0 → p = 1; boolean and list inputs; mismatched lengths raise.
- **Check:** Debugged myself
- **Result:** 
- **Correction / Re-check / Impact:** 

### 2026-12-22 — `diff_of_diffs_bootstrap` input checks and `tests/test_stats.py` written by the AI
- **AI output:** In `src/stats.py::diff_of_diffs_bootstrap`: length check across the four arrays, int conversion,
  docstring with the sign convention. New `tests/test_stats.py` (40 tests): hand-computed McNemar cases
  (b = 8, c = 2 → p = 0.109375; b = 5, c = 0 → p = 0.0625), concordant pairs ignored, identical arms → p = 1,
  symmetry, list/bool inputs, length mismatch, non-binary input; bootstrap constant inputs, reproducibility, estimate
  = real accuracy, normal approximation (n = 500, acc 0.85 → ±0.0313, tolerance 0.005), `n_boot = 0` raises; paired
  diff and diff-of-diffs: constant cases, hand-computed toy tables, swap → negation, equality with the bootstrap of
  per-sentence differences, paired CI narrower than unpaired, bools, length mismatch (incl. length 1).
  **AI mistake found and fixed in the same session:** the first version of `test_bootstrap_ci_reproducible` used
  n = 50, for which different seeds give identical percentiles (every bootstrap accuracy is a multiple of 0.02), so the
  test failed on correct code; changed to n = 497.
  Run on 2026-12-22: 32 passed, 8 failed. 7 failures come from Grégory's new `mcnemar` (concordant both-right pairs
  are subtracted from b and c: b = 8, c = 2 plus 5 both-right gives b = 3, c = −3); 1 from `bootstrap_ci` not
  validating `n_boot`. `test_mcnemar_non_binary_raises` currently passes **for the wrong reason** (scipy rejects the
  non-integer count, not an explicit check).
- **Suggested check:** Recompute the two McNemar p-values by hand. After fixing `mcnemar`, plant a bug (e.g. count
  both-right pairs into b) and confirm a test fails. Check that the non-binary test still passes once an explicit check
  is added.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-22 — Fix of the binary-input check in `stats.py::mcnemar`
- **AI output:** Replaced Grégory's check
  `np.isin(a, [0, 1]).any() == False | np.isin(b, [0, 1]).any() == False` with
  `not (np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all())`. Two problems in the original: `.any()` passes as soon
  as **one** value is 0/1, and `|` binds tighter than `==` (same precedence trap as in `condition_id`).
  Run on 2026-12-22: inputs containing 1/3 or 2 now raise; `tests/test_stats.py` 40 passed (this includes Grégory's
  own fix of the b / c counting with `np.maximum`). `test_mcnemar_non_binary_raises` now passes because of the
  explicit check, not by accident.
- **Suggested check:** Temporarily change `.all()` back to `.any()` and confirm `test_mcnemar_non_binary_raises` fails.
- **Check:** Debugged myself
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-22 — Parts 2–4 of `src/stats.py` and their tests written by the AI
- **AI output:** In `src/stats.py`: `holm`, `load_results` (top-level `results/*.csv` only, file checks: contract
  columns, one model/condition, name matches content, unique IDs), `select` / `correct_by_id` / `seed_runs` /
  `seed_mean` / `paired` (ID-aligned, raises if ID sets differ), `baseline_table`, `h3_tables`, `h2_tables`,
  `h1_tables`, `h4_table`, `mcnemar_table` (Holm within each hypothesis), `plot_dose_response`, `plot_h1`,
  `parse_args`, `main`. Every difference is oriented so that **positive supports the hypothesis**.
  Changed Grégory's `paired_bootstrap_diff` (and the AI's own earlier `diff_of_diffs_bootstrap`) to convert inputs
  to **float instead of int**: with seed-averaged correctness, int conversion silently truncated 1/3 and 2/3 to 0.
  Choices made by the AI that are **open team decisions**: seed handling (effects/CIs on seed-averaged correctness,
  McNemar per seed; clean is paired with every seed); Holm within each hypothesis (raw p also kept); H3 also tests
  every rate vs clean, not only 20 %; H1 figure drawn as dots with CI whiskers instead of the bar chart in PLAN Day 3
  (accuracies are far from 0, and bars must start at 0); tables are built from the conditions present in `results/`,
  not from a fixed list; grammar conditions are not analysed yet.
  Tests added to `tests/test_stats.py` (16 new): Holm by hand, file loading/validation, pairing by ID, seed mean by
  hand, and a synthetic results folder with hand-computed H1–H4 values (e.g. H2 diff 7/30, H4 dd 7/30 and 1/6,
  McNemar b = 4, c = 0, p = 0.125). Run on 2026-12-22: 56 passed in `test_stats.py`, 71 passed in the fast suite.
  Figures rendered once from **random fake data** (scratchpad only, not results) to check the layout.
- **Suggested check:** Recompute the hand values in the docstrings of `toy_results` and the H-table tests. Open the
  two figures after the first real run and check them against the CSV tables. Decide the seed handling and the
  multiple-test correction with Clovis and record the decision here.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-22 — Fixed instruction set; team decisions recorded so far
- **AI output:** Set `INSTRUCTION` in `src/run.py` to Grégory's text with three corrections (missing space after
  "assistant.", "You're task" → "Your task", "You're answer" → "Your answer"). `tests/test_score.py` now imports
  this instruction instead of the AI's placeholder, so the model tests (label mass especially) check the real prompt.
  Checked on 2026-12-22: `positive` / `negative` are still single, distinct tokens (30487 / 42224) for both
  tokenizers with this instruction; fast tests 71 passed.
  Decisions stated by Grégory on 2026-12-22: **one corrupted instruction per sentence**; per-sentence seeding in
  `corrupt()` is Clovis's call. Stated but **not yet applied, pending confirmation**: rates `[1, 5, 10, 25, 50]` %
  (PLAN §2 says 5/10/20 %, so this is a design change needing Clovis's agreement; the AI flagged that at 1 % most
  SST-2 sentences, ~19 words, would get 0 corrupted words); "seed = 42" (meaning unclear: seed for clean, or the
  corruption seeds). Still open: seed handling in stats, Holm correction (AI defaults in place).
- **Suggested check:** Read the rendered prompt once (printed by the label-token check) and confirm the wording.
  After the first Colab run, look at the label mass printed by `test_label_mass` for this instruction.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-22 — Colab notebook `colab_run.ipynb` written by the AI
- **AI output:** `colab_run.ipynb` (repo root): GPU check, Drive mount, clone/pull of branch `greg` (optional
  `GITHUB_TOKEN` from Colab Secrets for a private repo), `pip install -r requirements.txt` with versions printed,
  SST-2 download **pinned to dataset commit 8d51e7e4…** with a SHA-256 check against the local file, `results/`
  symlinked to `MyDrive/prompt-errors/results`, fast and slow tests, a debug run (twice, to check skipping), the clean
  baseline for both models, and the baseline table.
  Checked on 2026-12-22: the notebook is valid JSON and every code cell parses; the pinned download + hash check was
  run locally and matched the local file (872 rows, unique IDs, labels {0, 1}). **Not checked:** anything that needs
  Colab itself (Drive, GPU, clone). Colab's library versions differ from the local environment (e.g. pandas 2 vs 3,
  transformers 4.x vs 5.x); the code has only been tested locally.
- **Suggested check:** Run the notebook top to bottom. Compare the printed versions with the local ones and note
  them for the report. Confirm the second debug run prints "skip" and that results appear in Drive.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-22 — Decisions: rates kept, bootstrap seed 42, no seed for clean
- **AI output:** Recorded Grégory's decisions of 2026-12-22: rates stay at **5 / 10 / 20 %** as in PLAN §2 (the
  `[1, 5, 10, 25, 50]` proposal is withdrawn, no design change); corruption seeds are Clovis's call; the **bootstrap
  seed** in `stats.py` is now **42** (`--seed` default changed from 0; `notes/stats_plan.md` updated). For `clean`, the
  AI recommended keeping the `seed` column **empty** (no randomness in clean; "seed" then always means "corruption
  seed"), which is what `condition_id` and `make_result_frame` already do. Fast tests 71 passed after the change.
- **Suggested check:** Run `python -m src.stats` twice on the same results and confirm the CSV tables are identical
  (same seed → same CIs).
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-22 — AI check of the clean baseline files produced on Colab
- **AI output:** Downloaded `qwen1.5b__clean.csv`, `qwen3b__clean.csv` and `baseline.csv` from Google Drive (read-only)
  and checked the two result files with code independent of `stats.py`, against the local SST-2 file: contract
  columns in order; 872 unique IDs equal to the SST-2 `idx` set; `gold` equals the SST-2 label for every ID;
  `pred == (logp_pos > logp_neg)` on every row, no ties; all log-probs ≤ 0, none missing; `rate` / `k` / `seed` empty.
  Accuracy and share of positive predictions recomputed from the rows match `baseline.csv`. Label mass
  p(positive) + p(negative) is ≥ 0.99 for every sentence for both models, so the 0.5 threshold of `test_label_mass` is
  far from binding with this instruction. Observations for the analysis (numbers live in `baseline.csv`): the 1.5B
  model is more accurate than the 3B model on clean data, and the 3B model leans towards `negative` (more false
  negatives than false positives). **Not seen by the AI:** the Colab cell outputs (test results, library versions).
- **Suggested check:** Open both CSVs and recompute accuracy yourself (e.g. a spreadsheet `=AVERAGE` of
  `pred = gold`). Record whether `pytest -q -m slow` passed on Colab, in particular batched vs unbatched within 1e-4
  in fp16.
- **Check:** Baseline csv's checked by hand
- **Result:** Everything good
- **Correction / Re-check / Impact:** /

### [CLOVIS] 2026-12-22 — Tests for `tagging.py` partly written by the AI 
- **AI output:** In `tests/test_tagging.py`: the tests for `is_sentiment`, `eligible_indices` and `has_enough_words`.
  The AI also planted 12 bugs one at a time in a copy of `tagging.py`: every bug made at least one test fail.
- **Suggested check:** Work out the expected positions by hand. Plant a few bugs (e.g. `split()` instead of
  `split(" ")`) and confirm that a test fails.
- **Check:** ive read it
- **Result:** it works
- **Correction / Re-check / Impact:** no impact

### 2026-12-23 — Tests for run.py (`tests/test_run.py`)
- **AI output:** `tests/test_run.py`, 70 fast tests, no model loaded. Covers: `condition_id` (8 valid IDs including
  `0.07 → r7` and numpy ints, 20 invalid inputs, uniqueness over the whole design grid); `score_all` with a fake
  scorer (batches 2+2+1, batch size doesn't change scores); `make_result_frame` (column order, `Int64`, clean has
  empty rate/k/seed, pairing with a non-sorted, non-contiguous toy subset, length mismatch, CSV round trip);
  `check_complete` (missing / duplicate / extra IDs, empty cells, two condition IDs or models in one file);
  `is_done`; `write_csv_atomic` (a simulated crash mid-write leaves the old file untouched); `reviews_for`;
  `parse_args`; `main` end to end with a fake model (writes a complete file, skips without loading the model,
  raises on an incomplete file, `--limit` writes to `debug/` with the smallest IDs, unknown IDs rejected before
  loading); `load_sst2` on the real file (872 rows, unique IDs, labels 0/1; skipped if `data/` is absent).
  One of my own tests was wrong at first (swapping an ID triggers "missing" before "unexpected") and was fixed.
  Full fast suite: 141 passed locally.
- **Suggested check:** Break `run.py` on purpose and confirm a test fails, e.g. change `min` to `max` in
  `score_all`, drop the `.to_numpy()` on `subset["id"]` in `make_result_frame`, or remove the `os.replace` in
  `write_csv_atomic`; revert after each. Check that the fake scorer in the tests can't make a wrong `run.py` look right.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_


### 2026-12-23 — Batched vs unbatched failure in fp16: diagnosis
- **AI output:** Diagnostic cell (`notes/batch_diagnostic.md`, run on Colab by G.) comparing batched vs one-by-one
  label log-probs on 3 reviews, fp16 vs float32, with and without `position_ids` built from the attention mask.
  AI reading of the output: the failure is **fp16 rounding, not a code bug**. (1) float32 stays below 1e-4 for 1.5B
  with or without position IDs; fp16 is about 1e-2 to 3e-2 either way. (2) The fp16 gaps are exactly 2^-6 ≈ 0.0156
  and 2^-5 ≈ 0.031, the spacing between fp16 numbers of size 16–64, i.e. one rounding step of the logits, which are
  computed in fp16 before `.float()`. So 1e-4 can't be reached in fp16 whatever the code does. (3) `position_ids`
  has no consistent effect (expected: Qwen uses rotary embeddings, which depend only on distances between tokens, so
  a shift shared by all real tokens cancels out exactly). This corrects the AI's earlier claim that position IDs were a
  likely cause. (4) Predictions never changed. In the existing clean CSVs, the smallest |logp_pos − logp_neg| is
  about 0.05 (1.5B) and 0.06 (3B), and 1–2 sentences per model are below 0.125, so batch composition could flip
  at most a very small number of clean predictions. The 3B float32 run ran out of memory and was not seen.
  Proposed: no change to `score_batch`; keep the clean CSVs; change the invariant to "within 1e-4 in float32; in
  fp16, same predictions and within a few fp16 steps (e.g. 0.1)". This is an invariant change to agree as a team.
- **Suggested check:** Rerun the clean baseline with `--batch-size 1` into a separate folder and count predictions
  that differ from the batch-16 CSV (expect 0, or very few among the near-tie sentences). Check the fp16 spacing
  claim yourself: `np.spacing(np.float16(20))` and `np.spacing(np.float16(40))`.
- **Check:** This was atually checked by myself earlier on and the problem was the 
fp16 precision
- **Result:** fp16 precision issue
- **Correction / Re-check / Impact:** /

### 2026-12-23 — Invariant change: batched vs unbatched tolerance (agreed by the team)
- **AI output:** Following the diagnosis above, G. and C. agreed to change the CLAUDE.md invariant from "within 1e-4"
  to "within 1e-4 in float32; in fp16, same predictions and within 0.1". Changed: `tests/test_score.py`
  (`ATOL` per dtype, shared helper `check_batched_vs_unbatched` that also asserts identical predictions,
  `test_batched_matches_unbatched` now uses the model's dtype, new `test_batched_matches_unbatched_float32_gpu` runs the
  strict 1e-4 check on GPU with 1.5B in float32), CLAUDE.md (invariant + decisions), PLAN.md (Status). `score.py`
  and the clean CSVs are unchanged. The new slow tests have **not been run yet** (no GPU locally); fast suite 150 passed.
- **Suggested check:** Run `pytest -q -m slow -s` on Colab: all slow tests should pass, including the new float32
  test. Make sure 0.1 is not hiding anything: compare it with the gaps the diagnostic printed (≈0.031 max) and with
  the smallest clean margins (≈0.05–0.06).
- **Check:** Agreed
- **Result:** 
- **Correction / Re-check / Impact:** Tolerance modified

### 2026-12-23 — Tests for run.py part 2, written before the code (`tests/test_run.py`)
- **AI output:** Plan for `run.py` part 2 in `notes/run_plan.md`. 10 tests for its steps 1–2, each skipped until
  the function exists: `build_conditions` (clean first, unique IDs, typo grid = 18 rate + 12 count conditions as in
  PLAN §2), `known_conditions` covers the grid, `load_lexicon` (real nltk lexicon; skipped if not downloaded),
  `h1_subset` (toy cases worked out by hand, then checked against `tagging.has_enough_words`; the subset shrinks
  as k grows), `pilot_subset` (200 rows, sorted, same seed gives the same sample, a different seed a different one,
  too large raises), `subset_for` (all rows for clean/rate conditions; **identical subset for the sentiment and
  other arms**, the H1 invariant). `fake_env` now replaces `load_lexicon` with a toy lexicon.
- **Suggested check:** Recount one toy case by hand: which words of "a fun , good movie with a dull plot ." are
  sentiment vs other under the toy lexicon {good, bad, dull, fun}, and for which k it qualifies. Check that the
  expected grid matches PLAN §2 (rates, locations, k, seeds) and not just the code.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-23 — Test run on G.'s run.py part 2 (steps 1–2) and two new tests
- **AI output:** Ran `pytest -q` on G.'s `build_conditions`, `known_conditions`, `load_lexicon`, `h1_subset`,
  `pilot_subset`, `subset_for` and the new `main` wiring (code not changed by the AI). Findings reported to G.:
  (1) `build_conditions` creates grammar × sentiment conditions, which `condition_id` forbids; this one bug makes 8
  tests fail, including every `main` test. (2) `main` checks `is_done` against all IDs, so a complete H1 file
  (subset only) would be reported as incomplete on a rerun. (3) `pilot_subset` doesn't sort by id; the test passed
  only because its toy data was already sorted. (4) Looping over `{...}` sets gives a condition order that can change
  between Python runs (string hashing). Added 2 tests: `test_pilot_subset_sorted_even_if_data_is_not` and
  `test_main_skips_a_complete_h1_file`. In a scratch copy with finding (1) removed, exactly these 2 tests still fail,
  as expected. Also noted: grammar conditions were added to the grid before the team decided which ones exist.
- **Suggested check:** After the fixes, rerun `pytest -q`. For finding (2), remove the fix again and confirm
  `test_main_skips_a_complete_h1_file` fails.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-23 — Step 4 interface and tests, written before corrupt.py exists (`tests/test_run.py`)
- **AI output:** Assumptions about Clovis's `corrupt()` (signature and return value; per-sentence seed derived from
  the condition seed and the sentence id; the instruction corrupted once per sentence) and the step 4 interface
  (`corrupt_text`, `corruption_path(cid, out_dir)`, `make_corruptions`, `get_corruptions`,
  `reviews_for(..., corruptions)`, `instructions_for`), written in `notes/run_plan.md`. 17 tests, each skipped until
  its function exists: what `corrupt_text` passes to a fake `src.corrupt` module, including the per-sentence seed;
  the corruption table (columns, order, JSON indices, instruction case, clean raises); `get_corruptions` (builds
  once, then reuses without calling corrupt, raises on an incomplete file, keeps "NA"/"null" texts exactly); matching
  by id, not by row; `main` end to end with a fake model and a fake corrupt (corruption shared by both models,
  corrupted instruction in the system message, H1 subset only, `--limit` stays in `debug/`, skip doesn't corrupt).
  The existing fake prompt now includes the system message. Checked in a scratch copy: all pass against an AI
  reference implementation (not given to G.); 7 of 8 deliberately broken versions fail at least one test. Not
  caught: seed = condition seed + id (passes, as every sentence and every seed still gets its own seed).
  Without step 4 code: 82 passed, 17 skipped.
- **Suggested check:** When Clovis's `corrupt.py` lands, compare its real signature and seed handling with the three
  assumptions in `notes/run_plan.md`; any difference means changing `corrupt_text` and the two `corrupt_text` tests.
  Read `fake_corrupt_text` and check that it can't hide a real bug (e.g. it changes every word).
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-23 — Local STAND-IN `src/corrupt.py` for the Gate A pilot (not pushed)
- **AI output:** At G.'s request, a temporary `src/corrupt.py` (typos only) while Clovis's version isn't ready,
  plus `tests/test_corrupt_standin.py` (29 tests). Both are listed in `.git/info/exclude` (local ignore, never
  pushed) rather than `.gitignore`, so Clovis's real `corrupt.py` is not ignored on his machine. Signature as in
  the plan's assumption 1, plus a `lexicon=` keyword needed for sentiment/other (a gap in assumption 1: `corrupt()`
  can't find sentiment words without the lexicon). AI defaults, which are Clovis's to decide in the real version: rate =
  share of eligible words, rounded half up (so 0 words for very short reviews); one typo per chosen word, operation
  drawn uniformly from swap/delete/insert/keyboard neighbour; QWERTY neighbour map. Tests cover the CLAUDE.md
  invariants: deterministic per seed, different seeds differ, rate within ±1 word (on 150 real SST-2 sentences),
  exactly k words of the right kind, changed words differ, unchanged words byte-identical, protected words never
  changed. Any pilot result made with it depends on these defaults.
- **Suggested check:** Read 20 stand-in corruptions of real reviews and judge whether they look like natural typos.
  Compare the pilot's corruption file with Clovis's version once it exists (same rate definition?). Before pulling
  Clovis's `corrupt.py`, delete both stand-in files.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-23 — Step 4 tests follow G.'s ordering choice; step 5 (pilot) tests
- **AI output:** G. chose to put corruption rows in subset order inside `get_corruptions` (reorder by id after reading)
  instead of matching by id in `reviews_for`/`instructions_for`. The "reversed order" test moved accordingly:
  `test_get_corruptions_returns_subset_order_even_if_file_is_not` reverses the file on disk. Step 5 interface added to
  `notes/run_plan.md` (`PILOT_CONDITIONS`, `PILOT_N = 200`, `PILOT_SEED = 0`, `--pilot` + `--limit` rejected, Gate A
  report printed even when both files were already complete) with 4 tests, skipped until the constants exist. Checked
  in a scratch copy: all 102 run.py tests pass against an AI reference with a pilot (not given to G.).
  Test run on G.'s step 4 code: 11 failures, reported to G. (empty `corrupt_text`; `make_corruptions` changes the
  caller's DataFrame, keeps extra columns, doesn't use INSTRUCTION for instruction conditions, doesn't raise for clean;
  `get_corruptions` checks the corruption file with the results-file check (`is_done`); `instructions_for` returns
  reviews instead of INSTRUCTION).
- **Suggested check:** After the fixes, run `pytest -q`; then a `--pilot` run on Colab, and open
  `results/pilot/corruptions/typo_review_r20_s0.csv` to read 10 corruptions by eye.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-23 — Colab notebook: lexicon download and Gate A pilot cells
- **AI output:** `colab_run.ipynb`: new step 4b downloads the NLTK opinion lexicon (needed by every `run.py` run now,
  since `main` loads the lexicon); new step 11 copies the local stand-in `corrupt.py` from
  `MyDrive/prompt-errors/standin/` into `src/` (never over a real `corrupt.py` from the repo), runs
  `python -m src.run --model qwen1.5b --pilot`, and shows 10 random rows of the pilot corruption file to read by eye.
- **Suggested check:** On Colab, check that the copy cell prints "Using the AI STAND-IN", that the second pilot run
  prints `skip` for both conditions plus the Gate A line, and read the 10 corruptions.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-23 — Step 5: Gate A pilot in `run.py` (fixes to G.'s draft)
- **AI output:** At G.'s request, finished step 5 in `src/run.py`, starting from G.'s draft. Fixed: constants on one
  line (syntax error); `parse_args` rejected every `--limit` run (`args.pilot is not None` is always true, as
  `store_true` gives False); in the pilot branch `known` was a list (`known[cid]` crashed), `data`/`lexicon` were
  never loaded and the skip check used the full data. Now `main` replaces `data` with
  `pilot_subset(data, n=PILOT_N, seed=PILOT_SEED)` and `out_dir` with `PILOT_DIR`, so the skip check, the corruption
  file and the scoring use the same sentences. The old loop moved unchanged to `run_conditions()`.
  New `report_gate_a()` reads both pilot CSVs back (paired by id), prints both accuracies, the drop in points and
  whether it is below `GATE_A_MIN_DROP = 2.0` (PLAN §4); it runs even when nothing was left to score.
  `pytest -q`: 211 passed, 2 skipped (both replaced by newer tests).
- **Suggested check:** On Colab, check that the printed accuracies match a by-hand computation from the two CSVs in
  `results/pilot/` (`(pred == gold).mean()` on each, same 200 IDs in both); check that `--pilot` with `--limit 10`
  is refused; read `run_conditions` against the old `main` loop to check that nothing changed for non-pilot runs.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### [CLOVIS] 2026-12-23 — Tests for `corrupt.py` written by the AI
- **AI output:** All of `tests/test_corrupt.py` (18 test functions, 39 cases). The AI also planted 22 bugs one at a time
  in a copy of `corrupt.py` (e.g. `round()` instead of rounding half up, `location` ignored, unsorted positions): every
  bug made at least one test fail. Not covered: whether the typos look natural, and typos that create another real word.
- **Suggested check:** Work out by hand the expected sets for `movie` and `a.`, and the counts 0 / 1 / 2 for the
  8-word sentence. Plant 3 bugs of our own and note which test fails for each.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### [CLOVIS] 2026-12-23 — Design choices in `corrupt.py` proposed by the AI
- **AI output:** (1) The rate applies to words containing at least one letter, rounded half up; at 5 %, 167 of the 872
  reviews then get no typo. (2) The `KEYBOARD_NEIGHBOURS` map (QWERTY). (3) A typo is redrawn if it leaves the word
  unchanged or creates a protected word (`hot` → `not`). (4) One generator per sentence in `run.py`:
  `random.Random(f"{seed}-{id}")`. (1) and (4) still need a team decision. `corrupt.py` itself was written by Clovis,
  with AI explanations and review.
- **Suggested check:** Compare the map with a real QWERTY keyboard. Recount the reviews without typos at 5 %. Read
  20 corrupted reviews and judge whether the typos look natural.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-23 — `test_run.py` updated for Clovis's `corrupt()` signature (`lexicon`, `rng`)
- **AI output:** At G.'s request, after G. adapted `corrupt_text(text, cond, sentence_id, lexicon)` and passed the
  lexicon through `make_corruptions` / `get_corruptions`. The `fake_corrupt` fixture now **requires** a 4th argument
  `lexicon` (no default), so a caller that forgets it fails; every `make_corruptions` / `get_corruptions` call passes
  `TOY_LEXICON`. The fake `corrupt()` has Clovis's signature (`text, location, error_type, lexicon, rng, rate, k`),
  patched both as `run.corrupt` and in `sys.modules`. New/rewritten tests: the fake's signature equals the real one;
  the condition and the **same** lexicon object are passed; `rng` is a fresh `random.Random` per call (same draws
  for the same (seed, id), 872 different streams, 3 seeds differ); two tests call the **real** `corrupt()` through
  `corrupt_text` (deterministic, changed indices = words that differ; k = 1 on sentiment hits a lexicon word); two
  `main` / `make_corruptions` tests check the lexicon reaches `corrupt_text`. `pytest -q`: 224 passed, 2 skipped.
  Checked in a scratch copy: 6 deliberately broken `run.py` versions each fail at least one test (`seed=` instead
  of `rng=`; lexicon not passed in `make_corruptions`; one shared rng; lexicon reloaded inside; seed ignoring the
  sentence id; the `random` module as rng).
- **Suggested check:** Read `test_corrupt_text_with_real_corrupt_uses_the_lexicon` and check that it would fail if
  `corrupt()` picked a non-lexicon word (`clever`, `funny` are left out of the lexicon on purpose). Ask Clovis
  whether his tokenizer always splits on single spaces for SST-2 text (the real-corrupt test assumes it).
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-23 — Pilot rerun recorded; math extension back to stretch (PLAN.md / CLAUDE.md)
- **AI output:** At G.'s request, after the Gate A pilot rerun with Clovis's `corrupt.py` (numbers reported by G.
  from Colab) and the G. + C. decision to move the math extension back to stretch. `docs/PLAN.md`: Status rewritten
  (both pilot runs with their numbers as G. reported them, stand-in files kept in `results/pilot_standin/` on Drive;
  open issue 5 notes that the rate denominator probably changes the effect size, which is **not verified**; the AI
  count of reviews left unchanged by rounding with Clovis's `corrupt.py`: 4 / 26 / 167 of 872 at 20 / 10 / 5 %);
  pilot and Gate A boxes ticked; math extension back to stretch in §2, Day 2, §5, risks and definition of done.
  Also moved "fixed instruction" and "clean baseline" back under "Done (Grégory)" (wrongly put under Clovis in the
  previous update). `CLAUDE.md`: math extension = stretch only, decision line updated, `corrupt.py` already in `greg`.
  Hand computation offered to G. (not written in any file): exact McNemar on 10 vs 2 discordant pairs, two-sided
  p = 2·(1 + 12 + 66)/4096 ≈ 0.039.
- **Suggested check:** Compare the numbers in PLAN Status with the two pilot CSVs on Drive (`pilot/` and
  `pilot_standin/`): accuracies, 10 / 2 discordant pairs, 1 unchanged review. Recompute the McNemar p-value with
  `stats.py` on the pilot files. Recount the unchanged reviews (4 / 26 / 167) with Clovis's `count_to_corrupt`.
- **Check:** We saw that there was a difference in how AI handled corruptions and Clovis handled them, leading to a discrepancy in pilot results. 
- **Result:** Clovis's corruption led to a much more significant drop 4 points against 1.5 points previously
- **Correction / Re-check / Impact:** We preferred Clovis's code, it modifid every word that contained a letter, whilst the AI modified only eligible words. Clovis's apporach corrupted a larger share of the words in the sentences.

### 2026-12-24 — Rate definition and grammar cut written into CLAUDE.md / PLAN.md; NLTK path in `load_lexicon`
- **AI output:** After the G. + C. decisions of 2026-12-24. `CLAUDE.md`: data contract gets the rate definition
  (share of the words of the corrupted text that contain a letter; floor(n × rate + 0.5); only eligible words are
  changed, so short reviews can get 0 words; `corrupt()` raises if too few eligible words), the ±1-word invariant
  names the same denominator, error types = typos only (`grammar` marked as cut), two decision lines.
  `docs/PLAN.md`: Status (decisions, open issue 5 closed), a new deviation row (grammar cut, reason: time), grammar
  struck out in the design, Day 1 and Day 2 tasks, risk row. `src/run.py`: `load_lexicon` adds `data/nltk_data`
  to `nltk.data.path` once (module constant `NLTK_DATA_DIR`) and gets a docstring; new test
  `test_load_lexicon_adds_data_folder_once` (fake lexicon, path appended once, existing paths kept). Only the 2
  lexicon tests were run by the AI (both pass); G. runs the full `pytest -q`. Not changed: `ERROR_TYPES` and the
  grammar check in `condition_id` still accept `grammar` (harmless, no grammar condition in the grid).
- **Suggested check:** Read the rate definition in CLAUDE.md next to `count_to_corrupt` in `src/corrupt.py`: same
  denominator, same rounding? Locally, delete `~/nltk_data/corpora/opinion_lexicon*` temporarily (or rename) and
  check that `load_lexicon()` still finds the copy in `data/nltk_data`.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### [CLOVIS] 2026-12-28 — AI review of the hand checks and `checks/check_results.py`
- **AI output:** (1) Suggested corrections to the filled sheets: 17 more wrong tags (sheet 1), 3 `typos_natural` and
  4 `meaning_kept` (sheet 2), 3 rows (sheet 3). First answers kept in `checks/*_first.csv`. In sheet 3, the first
  answers named one word that had not been changed (`cool`, id 626), so the script reads only the revised sheet.
  (2) `checks/check_results.py`, including an exploratory comparison of each review with itself across seeds.
- **Suggested check:** Compare each `_first` sheet with the revised one and confirm every change. Recount 36 wrong
  tags and 19 flips by hand. For one review, recompute the flip rate with and without a hit.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_