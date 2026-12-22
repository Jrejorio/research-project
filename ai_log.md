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
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-21 — Claim: left padding does not change scores (RoPE)
- **AI output:** Claim that with left padding, `logits[:, -1, :]` is the last real token for every row, and that the
  shift in positions caused by the pad tokens should not change the scores (apart from fp16 rounding) because Qwen
  uses rotary position embeddings, which depend only on relative positions, and pads are hidden by the attention mask.
  Not checked against the `transformers` source for the installed version.
- **Suggested check:** The invariant test "batched and unbatched scores agree within 1e-4", run on prompts of very
  different lengths, for both models. If it fails, check how `position_ids` are built when not passed in.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-21 — Claim: `from_pretrained` returns the model in eval mode
- **AI output:** Claim that Hugging Face `from_pretrained` already calls `model.eval()`; advice to call it explicitly
  anyway, together with `torch.inference_mode()`.
- **Suggested check:** Print `model.training` right after loading (expect `False`). Score the same prompt twice and
  compare: the values should be identical.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

### 2026-12-21 — Review of `score.py`: label-token check and numerical precision
- **AI output:** Two review points on `src/score.py`.
  (1) `label_token_ids` assumes the tokens of `prompt + "positive"` start with the tokens of `prompt`. If BPE merges
  across the boundary, `p_ids[k:]` is wrong with no error. Suggested asserting the prefix matches.
  (2) Suggested slicing the last position, converting to float32, then `log_softmax` (instead of `log_softmax` on the
  full fp16 tensor), to save memory and reduce rounding.
- **Suggested check:** (1) For both models, check `encode(prompt + "positive")[:k] == encode(prompt)` and that
  `decode([p_id])`, `decode([n_id])` give exactly `positive` / `negative`. (2) Compare fp16 and float32 `log_softmax`
  results on a few prompts and note the size of the difference.
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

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
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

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
- **Check:** _(humans)_
- **Result:** _(humans)_
- **Correction / Re-check / Impact:** _(humans)_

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
