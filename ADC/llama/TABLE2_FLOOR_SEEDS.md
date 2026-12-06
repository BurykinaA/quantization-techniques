# Table 2 with seeds, floor reading

The paper's Table 2 reports one run per row, with the converter read by the
floor, q·Δ. `run_table2_floor_seeds.sh` reruns every row of that table that
depends on a seed, from scratch, for three seeds per model, and
`summarize_table2_floor_seeds.py` builds the table with mean ± std cells.
Nothing in this run uses the midpoint reading; the midpoint table is
`run_table2_seeds.sh` (`TABLE2_SEEDS.md`).

## Rows

| Row of Table 2 | What a seed runs | Job |
| :-- | :-- | :-- |
| BF16 reference | nothing: the row has no randomness and is copied from the paper | none |
| FlatQuant, no ADC | FlatQuant Stage A without the converter in the calibration loss, then perplexity and the eight tasks with the converter bypassed | `flatquant` |
| ADC, no calib. | the same transforms with the converter enabled, perplexity only | `flatquant` |
| ADC-Quant, Stages 1–2 | FlatQuant Stage A and the converter-aware Stage B with the converter in the loss, ADC scale calibration, converter-on perplexity and the eight tasks | `adcquant` |
| ADC-Quant, Stages 1–3 | the Stage 3 residual on that backbone, then perplexity and the eight tasks again | `adcquant` |

One `adcquant` job is `run_table2_seeds.sh` with `ADC_MIDPOINT=0`, called for
one (model, seed): the protocol of the midpoint seeds run with the floor
reading in the calibration loss, in Stage 3 and in the evaluation. One
`flatquant` job calibrates FlatQuant with `--fq_bypass_adc_floor
--fq_stage_b_epochs 0` (the calibration of `run_matched_lora_control.sh`),
saves the transforms and evaluates them twice: `--adc_off_eval_only` with
the downstream tasks, and converter on with `--run_no_adc_eval`, which
repeats the bypassed perplexity as a consistency check.

## What a seed changes

- The random orthogonal initialization of the Kronecker transforms
  (`--seed`), in both jobs.
- The residual's 256 calibration sequences (`--lora_data_seed`, with
  `DATA_SEED=1`).
- The adapter initialization (`--lora_init_seed`, with `LORA_INIT_SEED=1`).

The FlatQuant calibration data is the first 1024 sequences in corpus order
for every seed.

The third item needs its own flag. The adapters are drawn from the global
generator, and the downstream pass that precedes Stage 3 resets that
generator: lm-evaluation-harness seeds torch with 1234 on every
`simple_evaluate` call. Without `--lora_init_seed` every uninterrupted seed
therefore starts from the same adapters, and a run resumed after that pass
starts from different ones. The midpoint seeds run was made that way, so
the ± of its Stages 1–3 row covers the transforms and the residual's data
but not the adapter initialization. `LORA_INIT_SEED=0` reproduces that
behaviour here.

## Settings against the paper's runs

| Setting | Paper | This run |
| :-- | :-- | :-- |
| dtype, Llama-3.2-1B | float16 | float16 |
| dtype, SmolLM2 and TinyLlama | bfloat16 | bfloat16 |
| FlatQuant Stage A | 1024 sequences, 30 epochs, batch 16, MLP diagonals | same |
| Stage B | 10 epochs, α = 0.5, attention diagonals | same |
| Converter | b_x = b_w = 4, 8-bit ADC, k = 16, tiles of 256, floor | same |
| Stage 3 | rank 4, α = 8, seven projections, CE + 0.5 KL at T = 2, lr 1e-4, 5 epochs, effective batch 4 | same |
| Seed | 42 | 42, 43, 44 |
| Residual data | first 256 sequences | pool permuted by the seed (`DATA_SEED=0` restores the paper's order) |
| Adapter initialization | Llama: the seed-42 generator; SmolLM2 and TinyLlama: the generator after lm-evaluation-harness's fixed seed | the seed (`LORA_INIT_SEED=0` restores the fixed one) |
| Residual microbatch | Llama 4 × 1, others 2 × 2 | 2 × 2 (Llama's 4 × 1 no longer fits with the converter on) |
| CE+KL teacher | CPU | GPU |
| lm-evaluation-harness batch | 1 | 16 |

Three rows of the paper cannot be reproduced by a seed, and the summary says
so next to them:

- The paper's "FlatQuant, no ADC" rows of SmolLM2 and TinyLlama are ADC-Quant
  transforms with the converter bypassed. Here the row is converter-free
  FlatQuant for every model, as the paper defines it. The single runs of
  that protocol gave 11.39 / 17.74 (SmolLM2) and 8.75 / 14.38 (TinyLlama).
- The paper's "ADC, no calib." numbers come from earlier runs (for Llama a
  128-sequence calibration with the converter in the loss). Here the row is
  the FlatQuant transforms of the same seed with the converter enabled. The
  paper's text defines the row as the tiled path without learned transforms;
  that model has no seed and measured 319919.74 / 275626.00 (Llama),
  13567117.81 / 12232719.88 (SmolLM2) and 31572.64 / 38842.62 (TinyLlama).
- The paper's Llama ADC-Quant rows were trained with older code, before
  best-epoch restoration of the transforms.

For SmolLM2 and TinyLlama the Stages 1–2 perplexity of seed 42 should be
close to the paper's row: the calibration settings, seed and data are the
same.

## Commands

From the repository root, in the server environment:

```bash
python3 -m pytest ADC/llama/tests/test_table2_floor_seeds.py ADC/llama/tests/test_table2_seeds.py -q
bash -n ADC/llama/run_table2_floor_seeds.sh
DRY_RUN=1 bash ADC/llama/run_table2_floor_seeds.sh   # print every command
SMOKE=1 bash ADC/llama/run_table2_floor_seeds.sh     # tiny end-to-end run, two seeds, both GPUs
```

The tests include the launcher executed with a stand-in for the training
runner (`tests/fake_table2_runner.py`): the queue, both workers, retries and
resume run for real, in seconds and without a GPU.

The full run, detached, with the console in a file; the smoke run gates it:

```bash
tmux new -d -s table2_floor 'cd ~/project && source .venv/bin/activate && \
  SMOKE=1 bash ADC/llama/run_table2_floor_seeds.sh > ADC/llama/table2_floor_seeds_smoke.out 2>&1 && \
  bash ADC/llama/run_table2_floor_seeds.sh > ADC/llama/table2_floor_seeds.out 2>&1'
```

Both GPUs take jobs from one queue: all jobs of seed 42, then 43, then 44;
within a seed the ADC-Quant jobs first, slowest model first. Knobs:

- `SEEDS` (`42 43 44`; `42 43` in a smoke run), `MODELS` (`smollm2_17b
  tinyllama_11b llama32_1b`), `ROWS` (`adcquant flatquant`), `GPUS` (`0 1`;
  `0` or `1` for one GPU).
- `JOBS`: an explicit queue, for example
  `JOBS="adcquant:llama32_1b:42 flatquant:llama32_1b:42"`.
- `DTYPE_LLAMA32_1B` (float16), `DTYPE_SMOLLM2_17B`, `DTYPE_TINYLLAMA_11B`
  (bfloat16). Every dtype writes to its own directories.
- `DATA_SEED` (1), `LORA_INIT_SEED` (1), `LM_EVAL` (1), `LM_EVAL_BATCH_SIZE`
  (16), `LORA_TEACHER_DEVICE` (cuda), `LORA_MICROBATCH_SIZE` ×
  `LORA_GRADIENT_ACCUMULATION_STEPS` (2 × 2), `LORA_DTYPE` (float32),
  `PRE_LORA_PPL_THRESHOLD` (500, empty disables the guard), `MAX_ATTEMPTS`
  (2), `SAVE_MODEL` (0), `SKIP_COMPLETED` (1), `PYTHON_BIN`, `TABLE2_ROOT`.
- `MAX_FAST_FAILURES` (2), `FAST_FAILURE_SECONDS` (900), `GPU_BUSY_MIB`
  (2048), `GPU_CHECK_DELAY_SECONDS` (10): see below.
- `ADC_MIDPOINT=1` is refused.

### Unattended operation

- A failed job is retried `MAX_ATTEMPTS` times and then skipped; the GPU
  takes the next job and the script exits non-zero at the end. The console
  shows the end of the failed run's log.
- A job is finished when its result record holds every number of its rows.
  The runner skips a corpus it cannot load and still reports success; such
  a record is not accepted. The evaluation is repeated from the saved
  transforms and adapters, and an incomplete ADC-Quant record is kept as
  `results/<run>.json.incomplete.<time>`.
- When `MAX_FAST_FAILURES` jobs in a row fail on a GPU, each within
  `FAST_FAILURE_SECONDS`, the GPU is checked. If CUDA does not start on it
  or another process holds more than `GPU_BUSY_MIB` of its memory, the GPU
  stops taking jobs and returns those jobs to the queue for the other GPU.
  If the GPU is usable, the failures belong to the jobs and it goes on.
- Rerunning the same command skips finished jobs and resumes the others:
  Stage A and Stage B from their per-layer checkpoints, Stage 3 from saved
  transforms, the evaluation from saved adapters, the FlatQuant evaluation
  from saved transforms.
- With `flock` installed, a second invocation with the same `TABLE2_ROOT` is
  refused while the first one runs. A smoke run has its own lock.
- To stop a run: `tmux kill-session -t table2_floor`, then check with
  `nvidia-smi` that no runner process is left before starting again.

To retrain one run from scratch, delete everything it left, with `<root>`
for `ADC/llama/table2_floor_seeds_results`:

```bash
# an ADC-Quant run, e.g. llama32_1b seed 43 (float16 directory)
rm -rf <root>/adcquant_floor_float16/checkpoints/llama32_1b_floor_seed43
rm -f  <root>/adcquant_floor_float16/results/llama32_1b_floor_seed43.json
rm -f  <root>/adcquant_floor_float16/logs/llama32_1b_floor_seed43.log \
       <root>/adcquant_floor_float16/logs/llama32_1b_floor_seed43.pre_lora_resume.log

# a FlatQuant run, e.g. smollm2_17b seed 43 (bfloat16 directory): both records
rm -rf <root>/flatquant/checkpoints/smollm2_17b_flatquant_seed43
rm -f  <root>/flatquant/results/smollm2_17b_flatquant_seed43.json \
       <root>/flatquant/results/smollm2_17b_flatquant_seed43_adcon.json
```

Progress while it runs:

```bash
grep -E "START|DONE|FAIL|GIVING UP|STOPS|RESULT|queue is done" ADC/llama/table2_floor_seeds.out
cat ADC/llama/table2_floor_seeds_results/results.log     # one line per finished job
cat ADC/llama/table2_floor_seeds_results/summary.md      # rebuilt after every job
```

## Outputs

Under `ADC/llama/table2_floor_seeds_results/` (`smoke/` below it for
`SMOKE=1`):

- `adcquant_floor/` (bfloat16 models) and `adcquant_floor_float16/` (Llama):
  the output directories of `run_table2_seeds.sh`, with
  `checkpoints/<key>_floor_seed<s>/` (Stage A and final transforms,
  adapters), `results/<run>.json` and `logs/<run>.log`. The `summary.md`
  and `table_rows.tex` inside them are written by that script, hold only
  the ADC-Quant rows of one dtype and are not the table of this run.
- `flatquant/` (bfloat16 models) and `flatquant_float16/` (Llama):
  `checkpoints/<key>_flatquant_seed<s>/flat_quant_transforms.pt`,
  `results/<key>_flatquant_seed<s>.json` (converter bypassed:
  `ppl_int4_ptq_*`, `downstream_int4_ptq`),
  `results/<key>_flatquant_seed<s>_adcon.json` (converter enabled:
  `ppl_adc_*`, and `ppl_bypass_*` for the check) and `logs/`.
- `logs/<run>.console.log`: the console of each ADC-Quant job.
- `results.log`: one line of headline numbers per finished job.
- `summary.md`: per model, mean ± std of every row, every seed next to the
  paper's row, the Stage 3 gain with a 95% t confidence interval, and
  checks.
- `table_rows.tex`: the rows of Table 2 with `\pmcell{mean}{std}` cells
  (`\newcommand{\pmcell}[2]{#1\,{\scriptsize$\pm$#2}}`), the BF16 row copied
  from the paper, bold on the best converter-enabled row. The comment after
  a row gives the number of seeds, and names a cell that averages fewer.
- `status.txt`: written when the queue is done.

The checks of `summary.md` flag: a missing seed, perplexity or downstream
result; a run made with the midpoint reading; a dtype that differs between
the runs of a model or from the paper's rows; FlatQuant calibrated with the
converter in the loss, or ADC-Quant without it; adapters that follow the
seed in some runs only; two bypassed evaluations of the same transforms
that disagree by more than 0.5%; a converter-enabled perplexity equal to
the bypassed one; a Stage 3 that raised perplexity.

Rebuild the summary at any time:

```bash
python3 ADC/llama/summarize_table2_floor_seeds.py \
  --adcquant-results-dir ADC/llama/table2_floor_seeds_results/adcquant_floor/results \
                         ADC/llama/table2_floor_seeds_results/adcquant_floor_float16/results \
  --flatquant-results-dir ADC/llama/table2_floor_seeds_results/flatquant/results \
                          ADC/llama/table2_floor_seeds_results/flatquant_float16/results \
  --markdown-output ADC/llama/table2_floor_seeds_results/summary.md \
  --latex-output ADC/llama/table2_floor_seeds_results/table_rows.tex
```

## Time

Measured in the midpoint seeds run, per ADC-Quant job on one 80 GiB GPU:
SmolLM2 24.6 h, TinyLlama 18.1 h, Llama 15.2 h. A FlatQuant job is Stage A
alone plus one downstream pass and two perplexity evaluations: an estimated
13 h, 10 h and 9 h. That is about 270 GPU-hours for the 18 jobs. With two
GPUs the first complete seed is ready after about 2 days and all three after
about 5.5 to 6 days. `ROWS=adcquant` runs only the ADC-Quant rows (about
3.7 days); `ROWS=flatquant` afterwards adds the other two (about 2 days).

## Code changes

- Runner: `--lora_init_seed` reseeds the generators right before the
  adapters are created (`seed_adapter_initialization`). Without the flag
  nothing changes.
- `run_table2_seeds.sh`: `LORA_INIT_SEED` (0 by default, so the midpoint
  protocol is as it ran) passes that flag.
