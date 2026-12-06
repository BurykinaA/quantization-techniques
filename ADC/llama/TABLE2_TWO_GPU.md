# Table 2 for a larger model on two GPUs

`run_table2_two_gpu.sh` runs the Table 2 protocol of `run_table2_seeds.sh`
for one (model, seed) on both GPUs. Default: Llama-3.2-3B, seed 42, midpoint
ADC reading, bfloat16. The training is the one of `TABLE2_SEEDS.md`; two
things are done differently so that a 3B model fits and finishes sooner, and
neither changes the result.

**Stage A in two parts.** Stage A has no propagated inputs: a layer is
trained to map its full-precision input to its full-precision output, so the
layers are independent. GPU A trains layers `[0, STAGE_A_SPLIT)` and GPU B
the rest (`--fq_stage_a_layers`), each process forwarding the full-precision
reference through the layers it does not train.
`merge_flatquant_stage_a.py` then takes every layer from the part that
trained it and writes the same `flat_quant_transforms_stage_a.pt` a
single-process Stage A saves. Stage B cannot be split this way: with
propagation a layer's input is the output of the quantized layers before it.

**FlatQuant microbatches.** The protocol's batch is 16 sequences. Stage B
forwards every batch twice (clean and propagated input), which for a 3B
model does not fit an 80 GB GPU in one pass. With `--fq_microbatch_size` the
batch is forwarded and backpropagated in chunks, one (chunk, input) graph at
a time, and the optimizer takes one step per batch on the accumulated
gradient. The calibration loss is normalized by its own value, so the chunks
accumulate the unnormalized gradient and it is divided by the batch loss at
the end; this is the gradient of the single-pass path up to rounding
(`_backward_in_microbatches`, tested against it). Steps, learning-rate
schedule and data order are those of batch 16.

**Stage 3 with gradient checkpointing.** The residual is trained through
the whole converter-on model, and for Llama-3.2-3B the graph of one
512-token sequence does not fit an 80 GiB GPU (out of memory at 77.8 GiB in
the first forward pass). With `--lora_gradient_checkpointing` every decoder
block is recomputed during the backward pass instead of being kept, so only
one block's graph is alive. The gradients are the same (the trained adapters
are compared with the plain path in a test), a step costs one more forward
pass, and the microbatch stays 2 × 2 as in the 1B runs.

The Stages 1–2 downstream tasks are evaluated by a second process on the
saved transforms while the first one trains Stage 3.

## Phases

1. Stage A part 0 on GPU A and part 1 on GPU B, in parallel.
2. Merge into `flat_quant_transforms_stage_a.pt`.
3. GPU A: Stage B, ADC scale calibration, converter-on perplexity before
   Stage 3 (with the quality guard), Stage 3, perplexity and the eight tasks
   of the Stages 1–3 model.
   GPU B meanwhile: the BF16 reference (perplexity and the eight tasks),
   then, as soon as the final transforms are saved, perplexity and the eight
   tasks of the Stages 1–2 backbone on those transforms (no residual).
4. `summary.md`, `table_rows.tex`, `results.log`, `status.txt`.

With `GPUS="0"` the same steps run one after another on one GPU.

## Commands

From the repository root, in the server environment:

```bash
python3 -m pytest ADC/llama/tests/test_table2_two_gpu.py ADC/llama/tests/test_table2_seeds.py \
  ADC/llama/tests/test_adc_midpoint.py ADC/llama/tests/test_multi_arch_flat_quant.py -q
bash -n ADC/llama/run_table2_two_gpu.sh
DRY_RUN=1 bash ADC/llama/run_table2_two_gpu.sh     # print every command
```

Before the first full run of a model, measure it (about 15 minutes, GPU A
only):

```bash
PROBE=1 bash ADC/llama/run_table2_two_gpu.sh
```

`PROBE=1` trains FlatQuant on one layer for one epoch with the configured
microbatch and prints the seconds per optimizer step, the peak GPU memory
and the projected Stage A and Stage B time. It then runs four Stage 3
optimizer steps on the uncalibrated converter-on model (the residual's graph
does not depend on the transforms) and prints the seconds per step, the peak
GPU memory and the projected Stage 3 time. `PROBE=flatquant` and
`PROBE=stage3` run one of the two. When a step fails, the console shows the
end of its log.

Stage 3 backpropagates through the whole model and is the tightest step for
memory. `LORA_GRADIENT_CHECKPOINTING` (on by default for Llama-3.2-3B, off
for the 1B models) decides whether it keeps the graph of every block or
recomputes one block at a time; `PROBE=stage3` with the knob set to 0 or 1
measures either. Moving the teacher to the CPU (`LORA_TEACHER_DEVICE=cpu`)
frees only the teacher's weights, and a 3B teacher on the CPU is expected to
make Stage 3 take more than a day.
`PROBE=flatquant FQ_MICROBATCH_SIZE=16` measures the batch in one pass.

Then the smoke run (every phase on tiny data, both GPUs) and the full run,
detached, with the console in a file:

```bash
tmux new -d -s table2_3b 'cd ~/project && source .venv/bin/activate && \
  SMOKE=1 bash ADC/llama/run_table2_two_gpu.sh > ADC/llama/table2_two_gpu_smoke.out 2>&1 && \
  bash ADC/llama/run_table2_two_gpu.sh > ADC/llama/table2_two_gpu.out 2>&1'
```

The full run starts only if the smoke run passes. A smoke run always starts
from scratch (it deletes its own `smoke/` directory first).

Knobs: `MODEL` (`llama32_3b`; also `llama32_1b`, `smollm2_17b`,
`tinyllama_11b`), `SEED` (42), `GPUS` (`"0 1"`: GPU A and GPU B),
`STAGE_A_SPLIT` (half of the layers), `FQ_MICROBATCH_SIZE` (8 for
Llama-3.2-3B, the full batch for the 1B models; empty = full batch),
`LORA_MICROBATCH_SIZE` × `LORA_GRADIENT_ACCUMULATION_STEPS` (2 × 2; the
product must be 4), `ADC_MIDPOINT` (1),
`DATA_SEED` (1), `TORCH_DTYPE` (bfloat16), `LORA_DTYPE` (float32), `LM_EVAL`
(1), `LM_EVAL_BATCH_SIZE` (16), `LORA_TEACHER_DEVICE` (cuda),
`LORA_GRADIENT_CHECKPOINTING` (1 for Llama-3.2-3B, 0 for the 1B models),
`BF16_EVAL` (1),
`PRE_LORA_PPL_THRESHOLD` (500, empty disables the guard),
`MAX_ATTEMPTS` (2), `SAVE_MODEL` (0), `PROBE_LAYER` (0), `NUM_LAYERS`,
`PYTHON_BIN`, `TABLE2_ROOT`.

### Unattended operation

- Every step is retried `MAX_ATTEMPTS` times; a retry resumes from the
  checkpoints the failed attempt left behind.
- Rerunning the same command resumes: a Stage A part from its per-layer
  progress checkpoint, Stage B from its per-layer progress checkpoint,
  Stage 3 from the saved final transforms (the pre-Stage 3 perplexity is
  measured again), the evaluation from the saved adapters. Finished steps
  are skipped. To retrain from scratch, delete `checkpoints/<run>/`.
- If the main run fails after Stage B (for example on the quality guard or
  in Stage 3), the BF16 reference and the Stages 1–2 evaluation still
  finish, the summary shows what exists, and the script exits non-zero.
- A lock on the output directory prevents two copies of the script from
  running in it.

Progress while it runs:

```bash
grep -E "START|DONE|FAIL|RESULT|All steps" ADC/llama/table2_two_gpu.out
grep -E "FlatQuant calibration: Layer|optimizer steps in" \
  ADC/llama/table2_two_gpu_results/logs/llama32_3b_midpoint_seed42_stage_a_part0.log | tail -n 4
cat ADC/llama/table2_two_gpu_results/summary.md      # rebuilt after every finished step
```

Each trained layer logs its optimizer steps, minutes, seconds per step and
peak GPU memory, and the validation objective per epoch, so the first layer
(about 20–40 minutes) already shows whether the loss goes down.

## Outputs

Under `ADC/llama/table2_two_gpu_results/` (`_floor`, `_<dtype>` and
`_lora_<dtype>` suffixes when the defaults change; `smoke/` for `SMOKE=1`),
with `<run>` = `<key>_midpoint_seed<seed>`:

- `checkpoints/<run>/stage_a_part{0,1}/`: the per-layer progress checkpoint
  and the finished part (`flat_quant_transforms_stage_a_part.pt`).
- `checkpoints/<run>/`: `flat_quant_transforms_stage_a.pt` (merged Stage A),
  `flat_quant_stage_b_progress.pt` while Stage B runs,
  `flat_quant_transforms.pt` (final Stages 1–2), `lora_weights.pt` (the
  residual), and the merged model with `SAVE_MODEL=1`.
- `results/<run>.json`: the main run (`ppl_adc_prelora_*`, `ppl_adc_*`,
  `downstream_adc_lora`); `results/<run>_stages12.json`: the Stages 1–2
  evaluation (`ppl_adc_*`, `downstream_adc_ptq`); `results/<key>_bf16.json`:
  the reference (`ppl_bf16_*`, `downstream_bf16`).
- `logs/`: one log per step (an older attempt is kept with a timestamp).
- `summary.md`: the three rows of Table 2 (BF16 reference, ADC-Quant
  Stages 1–2, ADC-Quant Stages 1–3), the Stage 3 gain, both measurements of
  the Stages 1–2 perplexity (in the main run before Stage 3 and on the
  reloaded transforms) and checks: unfinished parts, missing perplexity or
  downstream results, a difference above 0.5% between the two Stages 1–2
  measurements, a Stage 3 that raised perplexity.
- `table_rows.tex`: the same rows in the format of Table 2 (single seed, no
  `\pmcell`).
- `results.log`: one line with the perplexities and downstream means.
- `status.txt`: written when every step has finished.

Rebuild the summary at any time:

```bash
python3 ADC/llama/summarize_table2_two_gpu.py \
  --results-dir ADC/llama/table2_two_gpu_results/results \
  --model llama32_3b --model-label Llama-3.2-3B \
  --markdown-output ADC/llama/table2_two_gpu_results/summary.md \
  --latex-output ADC/llama/table2_two_gpu_results/table_rows.tex
```

## Time and memory

Llama-3.2-3B on two 80 GiB GPUs, FlatQuant batch 16 in microbatches of 8.
`PROBE=1` measured 1.35 s per optimizer step and a peak of 47.9 GiB in
Stage A; a layer takes 1920 Stage A steps and 640 Stage B steps of two
passes each. Stage 3 with gradient checkpointing and the teacher on the same
GPU, measured by `PROBE=stage3`: 17.4 s per optimizer step at the default
LoRA microbatch 2 × 2, 1.5 h for the 320 steps, peak 23.5 GiB (at 1 × 4:
32.9 s per step, 2.9 h, peak 20.6 GiB).

The seed 42 run (2026-11-30 to 2026-12-02) took 34.9 h:

| Phase | GPU | Wall time |
| :-- | :-- | --: |
| Stage A, two parts in parallel | A and B | 10.4 h |
| BF16 reference | B | 0.3 h |
| Stage B, up to the saved transforms | A | 14.4 h |
| ADC calibration, perplexity, Stage 3, Stages 1–3 downstream | A | 10.1 h |
| Stages 1–2 perplexity and downstream, parallel to the row above | B | 7.8 h |
| Total | | 34.9 h |

Stage B ran at 2.8–2.9 s per optimizer step, 30 min per layer. One
converter-on downstream pass of the eight tasks takes about 7 h at
lm-evaluation-harness batch 16, about twice the estimate scaled from the 1B
runs. On one GPU the same phases add up to about 53 h.

GPU memory, of 80 GiB, all measured: Stage A 47.9 GiB, Stage B 48.9 GiB,
Stage 3 with checkpointing 23.5 GiB. A full batch of 16 in one pass would
not fit either FlatQuant stage. Stage 3 without checkpointing ran out of
memory in the first forward pass of one sequence, with 77.8 GiB allocated.

## Code changes

- `calibrate_flat_quant(..., microbatch_size=...)` and the runner's
  `--fq_microbatch_size`; without the flag the single-pass path is unchanged.
- `--fq_stage_a_layers` (Stage A for a layer subset, saved as a part, with
  the Stage A layer checkpoints), `merge_flat_transform_parts` and
  `merge_flatquant_stage_a.py`. A part records the run settings it was
  trained with; parts from different settings are not merged. The Stage A
  progress checkpoint records its layer subset and is not resumed by a run
  over another subset.
- Every trained FlatQuant layer logs its optimizer steps, time per step and
  peak GPU memory; Stage 3 logs the same after its last step.
- `calibrate_adc_lora(..., gradient_checkpointing=True)` and the runner's
  `--lora_gradient_checkpointing`: transformers' non-reentrant gradient
  checkpointing around the residual's training loop.
