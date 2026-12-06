#!/usr/bin/env bash
# One (model, seed) of the Table 2 protocol spread over two GPUs, for models
# that are too slow for the one-lane-per-run layout of run_table2_seeds.sh.
# Default: Llama-3.2-3B, seed 42, midpoint ADC reading.
#
# The protocol is the one of run_table2_seeds.sh (FlatQuant Stage A, the
# converter-aware Stage B, ADC scale calibration, converter-on perplexity and
# the eight downstream tasks of the Stages 1-2 backbone, the Stage 3 residual,
# perplexity and downstream again). Two things differ, neither changes the
# training:
#
#   * Stage A runs in two parts, one per GPU. Stage A has no propagated
#     inputs, so a layer is trained from full-precision activations only and
#     the layers are independent: GPU A trains layers [0, STAGE_A_SPLIT), GPU B
#     the rest, and merge_flatquant_stage_a.py combines the two files.
#   * FlatQuant batches of 16 sequences are processed in microbatches
#     (FQ_MICROBATCH_SIZE) with one optimizer step per batch on the
#     accumulated gradient, so the batch of the protocol fits a larger model.
#
# Phases (rerunning the same command resumes each of them):
#   1. Stage A part 0 on GPU A and part 1 on GPU B, in parallel.
#   2. Merge the parts into flat_quant_transforms_stage_a.pt.
#   3. GPU A: Stage B, ADC calibration, pre-Stage 3 perplexity, Stage 3,
#      perplexity and downstream of the Stages 1-3 model.
#      GPU B meanwhile: the BF16 reference (perplexity and downstream), then,
#      as soon as the final Stages 1-2 transforms are saved, perplexity and
#      downstream of the Stages 1-2 backbone on those transforms.
#   4. summary.md, table_rows.tex, results.log, status.txt.
#
# With one GPU (GPUS="0") the same steps run one after another.
#
# PROBE=1 measures a model before its first full run: FlatQuant on one layer
# for one epoch (seconds per optimizer step, peak GPU memory, projected Stage
# A and B time) and four Stage 3 optimizer steps (the same for the residual).
# PROBE=flatquant or PROBE=stage3 runs one of the two.
#
# See ADC/llama/TABLE2_TWO_GPU.md.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL="${MODEL:-llama32_3b}"
SEED="${SEED:-42}"
# One or two GPU indices: "<GPU A> <GPU B>".
GPUS="${GPUS:-0 1}"
SMOKE="${SMOKE:-0}"
DRY_RUN="${DRY_RUN:-0}"
PROBE="${PROBE:-0}"
PROBE_LAYER="${PROBE_LAYER:-0}"
SKIP_COMPLETED="${SKIP_COMPLETED:-1}"
# 1: every converter in the run reads non-saturated codes at (q + 0.5) * delta,
# the FlatQuant Stage A/B calibration loss included. 0: floor.
ADC_MIDPOINT="${ADC_MIDPOINT:-1}"
# 1: --lora_data_seed <seed> permutes the residual's calibration pool.
DATA_SEED="${DATA_SEED:-1}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
LORA_DTYPE="${LORA_DTYPE:-float32}"
LM_EVAL="${LM_EVAL:-1}"
LM_EVAL_BATCH_SIZE="${LM_EVAL_BATCH_SIZE:-16}"
LORA_TEACHER_DEVICE="${LORA_TEACHER_DEVICE:-cuda}"
# 1: Stage 3 recomputes each decoder block during the backward pass instead
# of keeping the graph of the whole model: same gradients, far less memory,
# one more forward pass. Default per model: 1 for Llama-3.2-3B, whose Stage 3
# does not fit an 80 GB GPU otherwise, 0 for the 1B models.
LORA_GRADIENT_CHECKPOINTING="${LORA_GRADIENT_CHECKPOINTING-}"
# 1: also evaluate the BF16 model (the table's reference row).
BF16_EVAL="${BF16_EVAL:-1}"
PRE_LORA_PPL_THRESHOLD="${PRE_LORA_PPL_THRESHOLD-500}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-2}"
SAVE_MODEL="${SAVE_MODEL:-0}"
TABLE2_ROOT="${TABLE2_ROOT:-${SCRIPT_DIR}/table2_two_gpu_results}"

LORA_TARGETS=(q_proj k_proj v_proj o_proj gate_proj up_proj down_proj)
LM_EVAL_TASKS=(hellaswag mmlu winogrande arc_easy arc_challenge piqa openbookqa boolq)

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
# The runner skips a corpus it cannot load; the default 10 s metadata timeout
# of the Hub has already cost one C4 evaluation.
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-60}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"

log() {
  printf '[%s] [%s] %s\n' "$(date '+%F %T')" "${LANE_LABEL:-main}" "$*"
}

die() {
  log "ERROR: $*" >&2
  exit 1
}

# key -> "<model id> <label> <decoder layers> <hidden size>
#         <FlatQuant microbatch> <LoRA microbatch> <LoRA accumulation>
#         <LoRA gradient checkpointing>"
# A FlatQuant microbatch of "-" keeps the full batch in one pass. Llama-3.2-3B
# (measured 2026-11-30 on 80 GiB GPUs): FlatQuant at microbatch 8 peaks at
# 47.9 GiB; Stage 3 without checkpointing runs out of memory in the first
# forward pass of one sequence, with it the 2 x 2 microbatch of the 1B models
# peaks at 23.5 GiB.
model_spec() {
  case "$1" in
    llama32_3b) echo "meta-llama/Llama-3.2-3B Llama-3.2-3B 28 3072 8 2 2 1" ;;
    llama32_1b) echo "meta-llama/Llama-3.2-1B Llama-3.2-1B 16 2048 - 2 2 0" ;;
    smollm2_17b) echo "HuggingFaceTB/SmolLM2-1.7B SmolLM2-1.7B 24 2048 - 2 2 0" ;;
    tinyllama_11b) echo "TinyLlama/TinyLlama_v1.1 TinyLlama-1.1B 22 2048 - 2 2 0" ;;
    *) return 1 ;;
  esac
}

# ---------------------------------------------------------------------------
# Validation

for flag in SMOKE DRY_RUN SKIP_COMPLETED ADC_MIDPOINT DATA_SEED LM_EVAL BF16_EVAL SAVE_MODEL; do
  [[ "${!flag}" =~ ^[01]$ ]] || die "${flag} must be 0 or 1, got '${!flag}'"
done
[[ "${PROBE}" =~ ^(0|1|flatquant|stage3)$ ]] \
  || die "PROBE must be 0, 1, flatquant or stage3, got '${PROBE}'"
spec="$(model_spec "${MODEL}")" || die "unknown MODEL '${MODEL}' (llama32_3b, llama32_1b, smollm2_17b, tinyllama_11b)"
read -r MODEL_ID MODEL_LABEL spec_layers HIDDEN_SIZE spec_fq_micro spec_lora_micro spec_lora_accum spec_lora_checkpointing <<< "${spec}"
NUM_LAYERS="${NUM_LAYERS:-${spec_layers}}"
[[ "${spec_fq_micro}" == "-" ]] && spec_fq_micro=""
# Physical FlatQuant microbatch; empty processes the batch of 16 in one pass.
FQ_MICROBATCH_SIZE="${FQ_MICROBATCH_SIZE-${spec_fq_micro}}"
# Physical LoRA microbatch x accumulation, product 4 as in every Table 2 run.
LORA_MICROBATCH_SIZE="${LORA_MICROBATCH_SIZE:-${spec_lora_micro}}"
LORA_GRADIENT_ACCUMULATION_STEPS="${LORA_GRADIENT_ACCUMULATION_STEPS:-${spec_lora_accum}}"
LORA_GRADIENT_CHECKPOINTING="${LORA_GRADIENT_CHECKPOINTING:-${spec_lora_checkpointing}}"
[[ "${LORA_GRADIENT_CHECKPOINTING}" =~ ^[01]$ ]] \
  || die "LORA_GRADIENT_CHECKPOINTING must be 0 or 1, got '${LORA_GRADIENT_CHECKPOINTING}'"
# First decoder layer of Stage A part 1 (GPU B); part 0 trains the layers before it.
STAGE_A_SPLIT="${STAGE_A_SPLIT:-$(( NUM_LAYERS / 2 ))}"

[[ "${SEED}" =~ ^[0-9]+$ ]] || die "SEED must be a non-negative integer, got '${SEED}'"
[[ "${NUM_LAYERS}" =~ ^[1-9][0-9]*$ ]] || die "NUM_LAYERS must be a positive integer, got '${NUM_LAYERS}'"
[[ "${STAGE_A_SPLIT}" =~ ^[1-9][0-9]*$ ]] && (( STAGE_A_SPLIT < NUM_LAYERS )) \
  || die "STAGE_A_SPLIT must be in [1, ${NUM_LAYERS} - 1], got '${STAGE_A_SPLIT}'"
[[ "${PROBE_LAYER}" =~ ^[0-9]+$ ]] && (( PROBE_LAYER < NUM_LAYERS )) \
  || die "PROBE_LAYER must be in [0, ${NUM_LAYERS} - 1], got '${PROBE_LAYER}'"
[[ "${MAX_ATTEMPTS}" =~ ^[1-9][0-9]*$ ]] \
  || die "MAX_ATTEMPTS must be a positive integer, got '${MAX_ATTEMPTS}'"
[[ "${LM_EVAL_BATCH_SIZE}" =~ ^(auto|[1-9][0-9]*)$ ]] \
  || die "LM_EVAL_BATCH_SIZE must be a positive integer or auto, got '${LM_EVAL_BATCH_SIZE}'"
[[ "${TORCH_DTYPE}" =~ ^(float16|bfloat16|float32)$ ]] \
  || die "TORCH_DTYPE must be float16, bfloat16 or float32, got '${TORCH_DTYPE}'"
[[ "${LORA_DTYPE}" =~ ^(float32|bfloat16|float16)$ ]] \
  || die "LORA_DTYPE must be float32, bfloat16 or float16, got '${LORA_DTYPE}'"
[[ -z "${PRE_LORA_PPL_THRESHOLD}" || "${PRE_LORA_PPL_THRESHOLD}" =~ ^[0-9]+(\.[0-9]+)?$ ]] \
  || die "PRE_LORA_PPL_THRESHOLD must be empty or a number, got '${PRE_LORA_PPL_THRESHOLD}'"
[[ "${LORA_TEACHER_DEVICE}" =~ ^(cpu|cuda)$ ]] \
  || die "LORA_TEACHER_DEVICE must be cpu or cuda, got '${LORA_TEACHER_DEVICE}'"
[[ -z "${FQ_MICROBATCH_SIZE}" || "${FQ_MICROBATCH_SIZE}" =~ ^[1-9][0-9]*$ ]] \
  || die "FQ_MICROBATCH_SIZE must be empty or a positive integer, got '${FQ_MICROBATCH_SIZE}'"
[[ "${LORA_MICROBATCH_SIZE}" =~ ^[1-9][0-9]*$ && "${LORA_GRADIENT_ACCUMULATION_STEPS}" =~ ^[1-9][0-9]*$ ]] \
  || die "LORA_MICROBATCH_SIZE and LORA_GRADIENT_ACCUMULATION_STEPS must be positive integers"
if [[ "${SMOKE}" != "1" ]]; then
  (( LORA_MICROBATCH_SIZE * LORA_GRADIENT_ACCUMULATION_STEPS == 4 )) \
    || die "LORA_MICROBATCH_SIZE x LORA_GRADIENT_ACCUMULATION_STEPS must equal the effective batch 4"
  [[ -z "${FQ_MICROBATCH_SIZE}" ]] || (( FQ_MICROBATCH_SIZE <= 16 )) \
    || die "FQ_MICROBATCH_SIZE must not exceed the FlatQuant batch 16, got '${FQ_MICROBATCH_SIZE}'"
fi

read -r -a GPU_LIST <<< "${GPUS}"
(( ${#GPU_LIST[@]} == 1 || ${#GPU_LIST[@]} == 2 )) \
  || die "GPUS must hold one or two GPU indices, got '${GPUS}'"
for gpu in "${GPU_LIST[@]}"; do
  [[ "${gpu}" =~ ^[0-9]+$ ]] || die "GPUS must hold GPU indices, got '${GPUS}'"
done
GPU_A="${GPU_LIST[0]}"
GPU_B="${GPU_LIST[1]:-${GPU_LIST[0]}}"
TWO_GPUS=0
if [[ "${GPU_A}" != "${GPU_B}" ]]; then
  TWO_GPUS=1
fi

# ---------------------------------------------------------------------------
# Output layout

if [[ "${ADC_MIDPOINT}" == "1" ]]; then
  CONVENTION="midpoint"
else
  CONVENTION="floor"
  TABLE2_ROOT="${TABLE2_ROOT}_floor"
fi
if [[ "${TORCH_DTYPE}" != "bfloat16" ]]; then
  TABLE2_ROOT="${TABLE2_ROOT}_${TORCH_DTYPE}"
fi
if [[ "${LORA_DTYPE}" != "float32" ]]; then
  TABLE2_ROOT="${TABLE2_ROOT}_lora_${LORA_DTYPE}"
fi
OUTPUT_ROOT="${TABLE2_ROOT}"
RUN_SUFFIX=""
if [[ "${SMOKE}" == "1" ]]; then
  OUTPUT_ROOT="${TABLE2_ROOT}/smoke"
  RUN_SUFFIX="_smoke"
fi
RESULTS_DIR="${OUTPUT_ROOT}/results"
LOG_ROOT="${OUTPUT_ROOT}/logs"
RESULTS_LOG="${OUTPUT_ROOT}/results.log"

RUN_NAME="${MODEL}_${CONVENTION}_seed${SEED}${RUN_SUFFIX}"
STAGES12_NAME="${RUN_NAME}_stages12"
BF16_NAME="${MODEL}_bf16${RUN_SUFFIX}"
RUN_DIR="${OUTPUT_ROOT}/checkpoints/${RUN_NAME}"
STAGE_A="${RUN_DIR}/flat_quant_transforms_stage_a.pt"
STAGE_B_PROGRESS="${RUN_DIR}/flat_quant_stage_b_progress.pt"
TRANSFORMS="${RUN_DIR}/flat_quant_transforms.pt"
LORA_WEIGHTS="${RUN_DIR}/lora_weights.pt"
# Written when the main run has stopped, so the lane that waits for the final
# transforms does not wait for a run that failed.
MAIN_FINISHED="${RUN_DIR}/.main_finished"

part_dir() { echo "${RUN_DIR}/stage_a_part$1"; }
part_file() { echo "$(part_dir "$1")/flat_quant_transforms_stage_a_part.pt"; }

# ---------------------------------------------------------------------------
# Runner arguments: the Table 2 protocol of run_table2_seeds.sh.

calibration_batches=100
adc_calibration_batch_size=4
calibration_length=512
max_eval_samples=1000
max_length=2048
stride=1024
fq_nsamples=1024
fq_cali_bsz=16
fq_epochs=30
fq_stage_b_epochs=10
fq_micro="${FQ_MICROBATCH_SIZE}"
lora_nsamples=1024
lora_epochs=5
lora_micro="${LORA_MICROBATCH_SIZE}"
lora_accum="${LORA_GRADIENT_ACCUMULATION_STEPS}"
smoke_args=()
if [[ "${SMOKE}" == "1" ]]; then
  # Two sequences per batch in microbatches of one, so the smoke run covers
  # the accumulation path, the two Stage A parts, the merge and the resume
  # from Stage A transforms.
  calibration_batches=1
  adc_calibration_batch_size=1
  calibration_length=64
  max_eval_samples=2
  max_length=64
  stride=32
  fq_nsamples=4
  fq_cali_bsz=2
  fq_epochs=1
  fq_stage_b_epochs=1
  fq_micro=1
  lora_nsamples=4
  lora_epochs=1
  lora_micro=1
  lora_accum=1
  smoke_args=(--max_eval_windows 8)
fi
if [[ "${PROBE}" != "0" ]]; then
  fq_epochs="${PROBE_EPOCHS:-1}"
fi

FQ_ARGS=(
  --preprocess_method flat_quant
  --fq_w_bits 4
  --fq_a_bits 4
  --fq_nsamples "${fq_nsamples}"
  --fq_cali_bsz "${fq_cali_bsz}"
  --fq_epochs "${fq_epochs}"
  --fq_diag_mlp
  --fq_stage_b_epochs "${fq_stage_b_epochs}"
  --fq_stage_b_prop_alpha 0.5
  --fq_stage_b_diag_attn
)
if [[ -n "${fq_micro}" ]] && (( fq_micro < fq_cali_bsz )); then
  FQ_ARGS+=(--fq_microbatch_size "${fq_micro}")
fi

HW_ARGS=(
  --bx 4
  --bw 4
  --ba 8
  --k 16
  --mvm_limit 256
  --activation_quant symmetric
  --calibration_dataset wikitext2
  --num_calibration_batches "${calibration_batches}"
  --calibration_batch_size "${adc_calibration_batch_size}"
  --calibration_max_length "${calibration_length}"
)

EVAL_ARGS=(
  --eval_datasets wikitext2 c4
  --eval_split test
  --max_eval_samples "${max_eval_samples}"
  --max_length "${max_length}"
  --stride "${stride}"
  --disable_visualizations
  --disable_wandb
  ${smoke_args[@]+"${smoke_args[@]}"}
)

STAGE3_ARGS=(
  --lora_mode residual
  --lora_rank 4
  --lora_alpha 8
  --lora_target_modules "${LORA_TARGETS[@]}"
  --lora_epochs "${lora_epochs}"
  --lora_lr 1e-4
  --lora_nsamples "${lora_nsamples}"
  --lora_loss ce_kl
  --lora_kl_weight 0.5
  --lora_kl_temperature 2.0
  --lora_microbatch_size "${lora_micro}"
  --lora_gradient_accumulation_steps "${lora_accum}"
  --lora_dtype "${LORA_DTYPE}"
  --eval_pre_lora
  --save_lora_weights
  --lora_teacher_device "${LORA_TEACHER_DEVICE}"
)
if [[ "${LORA_GRADIENT_CHECKPOINTING}" == "1" ]]; then
  STAGE3_ARGS+=(--lora_gradient_checkpointing)
fi

SEED_ARGS=(--seed "${SEED}")
if [[ "${DATA_SEED}" == "1" ]]; then
  SEED_ARGS+=(--lora_data_seed "${SEED}")
fi
CONVENTION_ARGS=()
if [[ "${ADC_MIDPOINT}" == "1" ]]; then
  CONVENTION_ARGS=(--adc_midpoint)
fi
# The protocol check and the quality guard of the full runs.
PROTOCOL_ARGS=()
if [[ "${SMOKE}" != "1" && "${PROBE}" == "0" ]]; then
  if [[ -n "${PRE_LORA_PPL_THRESHOLD}" ]]; then
    PROTOCOL_ARGS+=(--pre_lora_ppl_threshold "${PRE_LORA_PPL_THRESHOLD}")
  fi
  # The transfer protocol check accepts only bfloat16.
  if [[ "${TORCH_DTYPE}" == "bfloat16" ]]; then
    PROTOCOL_ARGS+=(--enforce_transfer_quant_config)
  fi
fi
LM_EVAL_ARGS=()
if [[ "${LM_EVAL}" == "1" ]]; then
  LM_EVAL_ARGS=(
    --run_lm_eval
    --lm_eval_tasks "${LM_EVAL_TASKS[@]}"
    --lm_eval_batch_size "${LM_EVAL_BATCH_SIZE}"
  )
  if [[ "${SMOKE}" == "1" ]]; then
    LM_EVAL_ARGS+=(--lm_eval_limit 4)
  fi
fi

# ---------------------------------------------------------------------------
# Helpers

has_success() {
  local run_name="$1"
  local json_path="${RESULTS_DIR}/${run_name}.json"
  [[ -f "${json_path}" ]] || return 1
  "${PYTHON_BIN}" - "${json_path}" "${run_name}" <<'PY'
import json
import sys

path, run_name = sys.argv[1:3]
try:
    with open(path, encoding="utf-8") as handle:
        records = json.load(handle)
except (FileNotFoundError, json.JSONDecodeError):
    raise SystemExit(1)

found = any(
    record.get("run_name") == run_name and record.get("status") == "success"
    for record in records
)
raise SystemExit(0 if found else 1)
PY
}

is_completed() {
  [[ "${DRY_RUN}" != "1" && "${SKIP_COMPLETED}" == "1" ]] && has_success "$1"
}

# run_step <label> <gpu> <log> <command...>: one command on one GPU.
run_step() {
  local label="$1" gpu="$2" log_path="$3"
  shift 3
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run] %s (GPU %s)\n ' "${label}" "${gpu}"
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi

  local started="${SECONDS}" status=0
  if [[ -f "${log_path}" ]]; then
    mv "${log_path}" "${log_path}.$(date '+%Y%m%d_%H%M%S')"
  fi
  log "START ${label} on GPU ${gpu} (log: ${log_path})"
  {
    printf 'Running (CUDA_VISIBLE_DEVICES=%s):' "${gpu}"
    printf ' %q' "$@"
    printf '\n'
  } > "${log_path}"
  CUDA_VISIBLE_DEVICES="${gpu}" "$@" >> "${log_path}" 2>&1 || status=$?
  local minutes=$(( (SECONDS - started) / 60 ))
  if (( status == 0 )); then
    log "DONE  ${label} (${minutes} min)"
  else
    log "FAIL  ${label} (exit ${status} after ${minutes} min); see ${log_path}"
    # The end of the step's log, so the console shows why it failed.
    tail -n 15 "${log_path}" 2>/dev/null | cut -c1-400 | sed 's/^/    | /' || true
  fi
  return "${status}"
}

# with_attempts <label> <function> [args...]: up to MAX_ATTEMPTS attempts; a
# retry resumes from the checkpoints the failed attempt left behind.
with_attempts() {
  local label="$1"
  shift
  local attempt status=1
  for (( attempt = 1; attempt <= MAX_ATTEMPTS; attempt++ )); do
    if (( attempt > 1 )); then
      log "attempt ${attempt}/${MAX_ATTEMPTS} of ${label}"
    fi
    if "$@"; then
      return 0
    else
      status=$?
    fi
    if [[ "${DRY_RUN}" == "1" ]]; then
      break
    fi
  done
  log "GIVING UP on ${label} after ${MAX_ATTEMPTS} attempt(s)"
  return "${status}"
}

# Rebuild summary.md and table_rows.tex from whatever has finished. Lanes
# serialize on a lock so two of them never write the files at once.
refresh_summary() {
  if [[ "${DRY_RUN}" == "1" || "${PROBE}" != "0" ]]; then
    return 0
  fi
  local -a cmd=(
    "${PYTHON_BIN}" "${SCRIPT_DIR}/summarize_table2_two_gpu.py"
    --results-dir "${RESULTS_DIR}"
    --model "${MODEL}"
    --model-label "${MODEL_LABEL}"
    --convention "${CONVENTION}"
    --seed "${SEED}"
    --run-suffix "${RUN_SUFFIX}"
    --markdown-output "${OUTPUT_ROOT}/summary.md"
    --latex-output "${OUTPUT_ROOT}/table_rows.tex"
  )
  if command -v flock >/dev/null 2>&1; then
    flock "${OUTPUT_ROOT}/.summary.lock" "${cmd[@]}" >/dev/null \
      || log "summary failed; rerun summarize_table2_two_gpu.py manually"
  else
    "${cmd[@]}" >/dev/null || log "summary failed; rerun summarize_table2_two_gpu.py manually"
  fi
}

# ---------------------------------------------------------------------------
# Steps

# Stage A for the decoder layers [first, last) on one GPU.
stage_a_part_once() {
  local index="$1" gpu="$2" first="$3" last="$4"
  local output_dir progress
  output_dir="$(part_dir "${index}")"
  progress="${output_dir}/flat_quant_stage_a_progress.pt"
  local -a resume_args=(--fq_layer_checkpoint_path "${progress}")
  if [[ "${DRY_RUN}" != "1" ]]; then
    mkdir -p "${output_dir}"
    if [[ -f "${progress}" ]]; then
      log "${RUN_NAME}: resuming Stage A part ${index} from its layer checkpoint"
      resume_args+=(--fq_resume_layer_checkpoint)
    fi
  fi
  local -a layers=()
  local layer
  for (( layer = first; layer < last; layer++ )); do
    layers+=("${layer}")
  done

  run_step "${RUN_NAME}_stage_a_part${index} (layers ${first}-$(( last - 1 )))" "${gpu}" \
    "${LOG_ROOT}/${RUN_NAME}_stage_a_part${index}.log" \
    "${PYTHON_BIN}" -m ADC.llama.runs.llama_smooth_quant_adc_ptq \
    --model_name "${MODEL_ID}" \
    --torch_dtype "${TORCH_DTYPE}" \
    --output_dir "${output_dir}" \
    --no_date_suffix \
    --wandb_run_name "${RUN_NAME}_stage_a_part${index}" \
    "${FQ_ARGS[@]}" \
    "${HW_ARGS[@]}" \
    "${EVAL_ARGS[@]}" \
    "${STAGE3_ARGS[@]}" \
    "${SEED_ARGS[@]}" \
    --skip_model_save \
    ${CONVENTION_ARGS[@]+"${CONVENTION_ARGS[@]}"} \
    ${PROTOCOL_ARGS[@]+"${PROTOCOL_ARGS[@]}"} \
    --fq_stage_a_layers "${layers[@]}" \
    "${resume_args[@]}"
}

stage_a_part() {
  local index="$1" gpu="$2" first="$3" last="$4"
  if [[ "${DRY_RUN}" != "1" && "${SKIP_COMPLETED}" == "1" && -f "$(part_file "${index}")" ]]; then
    log "skip Stage A part ${index}: $(part_file "${index}") exists"
    return 0
  fi
  with_attempts "${RUN_NAME}_stage_a_part${index}" \
    stage_a_part_once "${index}" "${gpu}" "${first}" "${last}"
}

merge_stage_a() {
  local -a cmd=(
    "${PYTHON_BIN}" -m ADC.llama.merge_flatquant_stage_a
    --parts "$(part_file 0)" "$(part_file 1)"
    --output "${STAGE_A}"
  )
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run] merge the Stage A parts\n '
    printf ' %q' "${cmd[@]}"
    printf '\n'
    return 0
  fi
  local log_path="${LOG_ROOT}/${RUN_NAME}_merge.log"
  if "${cmd[@]}" > "${log_path}" 2>&1; then
    log "DONE  merged the Stage A parts into ${STAGE_A}"
  else
    log "FAIL  merging the Stage A parts; see ${log_path}"
    return 1
  fi
}

# Stage B on the merged Stage A transforms, then ADC calibration, the
# pre-Stage 3 perplexity, Stage 3 and the evaluation of the Stages 1-3 model.
# The Stages 1-2 downstream tasks are left to stages12_eval.
main_run_once() {
  local gpu="$1"
  local -a resume_args=()
  local -a save_args=(--fq_save_transforms)
  if [[ "${DRY_RUN}" != "1" && -f "${TRANSFORMS}" ]]; then
    log "${RUN_NAME}: reusing the final Stages 1-2 transforms"
    resume_args=(--fq_reload_path "${TRANSFORMS}" --fq_skip_stage_b_on_reload)
    save_args=()
  elif [[ "${DRY_RUN}" == "1" || -f "${STAGE_A}" ]]; then
    resume_args=(
      --fq_start_stage_b_from "${STAGE_A}"
      --fq_stage_b_layer_checkpoint_path "${STAGE_B_PROGRESS}"
    )
    if [[ "${DRY_RUN}" != "1" && -f "${STAGE_B_PROGRESS}" ]]; then
      log "${RUN_NAME}: resuming Stage B from its layer checkpoint"
      resume_args+=(--fq_resume_stage_b_layer_checkpoint)
    fi
  else
    log "FAIL  ${RUN_NAME}: ${STAGE_A} not found"
    return 1
  fi
  if [[ "${DRY_RUN}" != "1" && -f "${LORA_WEIGHTS}" ]]; then
    log "${RUN_NAME}: reusing the saved adapters"
    resume_args+=(--lora_reload_path "${LORA_WEIGHTS}")
  fi
  if [[ "${SAVE_MODEL}" != "1" ]]; then
    save_args+=(--skip_model_save)
  fi
  local -a lm_eval_args=()
  if [[ "${LM_EVAL}" == "1" ]]; then
    lm_eval_args=("${LM_EVAL_ARGS[@]}" --no_pre_lora_lm_eval)
  fi

  run_step "${RUN_NAME}" "${gpu}" "${LOG_ROOT}/${RUN_NAME}.log" \
    "${PYTHON_BIN}" -m ADC.llama.runs.llama_smooth_quant_adc_ptq \
    --model_name "${MODEL_ID}" \
    --torch_dtype "${TORCH_DTYPE}" \
    --output_dir "${RUN_DIR}" \
    --no_date_suffix \
    --wandb_run_name "${RUN_NAME}" \
    --results_json_path "${RESULTS_DIR}/${RUN_NAME}.json" \
    "${FQ_ARGS[@]}" \
    "${HW_ARGS[@]}" \
    "${EVAL_ARGS[@]}" \
    "${STAGE3_ARGS[@]}" \
    "${SEED_ARGS[@]}" \
    ${save_args[@]+"${save_args[@]}"} \
    ${CONVENTION_ARGS[@]+"${CONVENTION_ARGS[@]}"} \
    ${PROTOCOL_ARGS[@]+"${PROTOCOL_ARGS[@]}"} \
    ${lm_eval_args[@]+"${lm_eval_args[@]}"} \
    "${resume_args[@]}"
}

main_run() {
  local gpu="$1"
  if is_completed "${RUN_NAME}"; then
    log "skip completed ${RUN_NAME}"
    return 0
  fi
  with_attempts "${RUN_NAME}" main_run_once "${gpu}"
}

# Converter-on perplexity and the eight downstream tasks of the Stages 1-2
# backbone, on the saved final transforms (no residual).
stages12_eval_once() {
  local gpu="$1"
  if [[ "${DRY_RUN}" != "1" && ! -f "${TRANSFORMS}" ]]; then
    log "FAIL  ${STAGES12_NAME}: ${TRANSFORMS} not found"
    return 1
  fi
  local output_dir="${OUTPUT_ROOT}/checkpoints/${STAGES12_NAME}"
  if [[ "${DRY_RUN}" != "1" ]]; then
    mkdir -p "${output_dir}"
  fi
  run_step "${STAGES12_NAME}" "${gpu}" "${LOG_ROOT}/${STAGES12_NAME}.log" \
    "${PYTHON_BIN}" -m ADC.llama.runs.llama_smooth_quant_adc_ptq \
    --model_name "${MODEL_ID}" \
    --torch_dtype "${TORCH_DTYPE}" \
    --output_dir "${output_dir}" \
    --no_date_suffix \
    --wandb_run_name "${STAGES12_NAME}" \
    --results_json_path "${RESULTS_DIR}/${STAGES12_NAME}.json" \
    "${FQ_ARGS[@]}" \
    --fq_reload_path "${TRANSFORMS}" \
    --fq_skip_stage_b_on_reload \
    "${HW_ARGS[@]}" \
    "${EVAL_ARGS[@]}" \
    --seed "${SEED}" \
    --lora_rank 0 \
    --skip_model_save \
    ${CONVENTION_ARGS[@]+"${CONVENTION_ARGS[@]}"} \
    ${LM_EVAL_ARGS[@]+"${LM_EVAL_ARGS[@]}"}
}

stages12_eval() {
  local gpu="$1"
  if [[ "${LM_EVAL}" != "1" ]]; then
    return 0
  fi
  if is_completed "${STAGES12_NAME}"; then
    log "skip completed ${STAGES12_NAME}"
    return 0
  fi
  with_attempts "${STAGES12_NAME}" stages12_eval_once "${gpu}"
}

# The BF16 model: perplexity and the eight downstream tasks.
bf16_eval_once() {
  local gpu="$1"
  local output_dir="${OUTPUT_ROOT}/checkpoints/${BF16_NAME}"
  if [[ "${DRY_RUN}" != "1" ]]; then
    mkdir -p "${output_dir}"
  fi
  run_step "${BF16_NAME}" "${gpu}" "${LOG_ROOT}/${BF16_NAME}.log" \
    "${PYTHON_BIN}" -m ADC.llama.runs.llama_smooth_quant_adc_ptq \
    --model_name "${MODEL_ID}" \
    --torch_dtype "${TORCH_DTYPE}" \
    --output_dir "${output_dir}" \
    --no_date_suffix \
    --wandb_run_name "${BF16_NAME}" \
    --results_json_path "${RESULTS_DIR}/${BF16_NAME}.json" \
    --preprocess_method none \
    --fp_only_eval \
    "${EVAL_ARGS[@]}" \
    ${LM_EVAL_ARGS[@]+"${LM_EVAL_ARGS[@]}"}
}

bf16_eval() {
  local gpu="$1"
  if [[ "${BF16_EVAL}" != "1" ]]; then
    return 0
  fi
  if is_completed "${BF16_NAME}"; then
    log "skip completed ${BF16_NAME}"
    return 0
  fi
  with_attempts "${BF16_NAME}" bf16_eval_once "${gpu}"
}

# The work that does not need the main run's GPU: the BF16 reference and the
# Stages 1-2 evaluation. With two GPUs it starts together with the main run
# and waits for the final transforms; with one GPU it runs after it.
side_lane() {
  local gpu="$1" failed=0 bf16_done=0
  if [[ "${DRY_RUN}" == "1" || ! -f "${TRANSFORMS}" ]]; then
    bf16_eval "${gpu}" || failed=1
    bf16_done=1
    refresh_summary
  fi
  if [[ "${DRY_RUN}" != "1" && "${LM_EVAL}" == "1" ]]; then
    local announced=0
    while [[ ! -f "${TRANSFORMS}" && ! -f "${MAIN_FINISHED}" ]]; do
      if (( announced == 0 )); then
        log "waiting for the final Stages 1-2 transforms (${TRANSFORMS})"
        announced=1
      fi
      sleep 30
    done
  fi
  stages12_eval "${gpu}" || failed=1
  refresh_summary
  # After a resume the transforms exist from the start and the Stages 1-2
  # evaluation goes first.
  if (( bf16_done == 0 )); then
    bf16_eval "${gpu}" || failed=1
    refresh_summary
  fi
  return "${failed}"
}

# FlatQuant on one layer for one epoch: seconds per optimizer step and peak
# GPU memory, with the projected Stage A and Stage B time.
probe_flatquant() {
  local log_path="${LOG_ROOT}/${RUN_NAME}_probe.log"
  local output_dir="${RUN_DIR}/probe"
  if [[ "${DRY_RUN}" != "1" ]]; then
    mkdir -p "${output_dir}"
  fi
  run_step "${RUN_NAME}_probe (layer ${PROBE_LAYER}, ${fq_epochs} epoch)" "${GPU_A}" "${log_path}" \
    "${PYTHON_BIN}" -m ADC.llama.runs.llama_smooth_quant_adc_ptq \
    --model_name "${MODEL_ID}" \
    --torch_dtype "${TORCH_DTYPE}" \
    --output_dir "${output_dir}" \
    --no_date_suffix \
    --wandb_run_name "${RUN_NAME}_probe" \
    "${FQ_ARGS[@]}" \
    "${HW_ARGS[@]}" \
    "${EVAL_ARGS[@]}" \
    "${STAGE3_ARGS[@]}" \
    "${SEED_ARGS[@]}" \
    --skip_model_save \
    ${CONVENTION_ARGS[@]+"${CONVENTION_ARGS[@]}"} \
    --fq_test_layers "${PROBE_LAYER}" || return 1
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  "${PYTHON_BIN}" - "${log_path}" "${NUM_LAYERS}" "${HIDDEN_SIZE}" "${fq_nsamples}" \
    "${fq_cali_bsz}" "${calibration_length}" "${TWO_GPUS}" "${fq_micro:-${fq_cali_bsz}}" <<'PY'
import re
import sys

log_path = sys.argv[1]
layers, hidden, nsamples, batch, length, two_gpus, micro = (int(v) for v in sys.argv[2:9])
with open(log_path, encoding="utf-8", errors="replace") as handle:
    text = handle.read()
match = None
for match in re.finditer(
    r"layer (\d+): (\d+) optimizer steps in [\d.]+ min \(([\d.]+) s/step\)"
    r"(?:, peak GPU memory ([\d.]+) GiB allocated / ([\d.]+) GiB reserved)?",
    text,
):
    pass
if match is None:
    raise SystemExit("PROBE: no timing line in the log; see " + log_path)
seconds = float(match.group(3))
steps_per_epoch = nsamples // batch
stage_a = seconds * steps_per_epoch * 30 * layers / 3600.0
if two_gpus:
    stage_a /= 2.0
# Stage B forwards and backpropagates every batch twice (clean and propagated input).
stage_b = 2.0 * seconds * steps_per_epoch * 10 * layers / 3600.0
print(f"PROBE layer {match.group(1)}: {seconds:.2f} s per optimizer step "
      f"(batch {batch} in microbatches of {micro})")
if match.group(4) is not None:
    cache = nsamples * length * hidden * 4 / 2 ** 30
    print(f"PROBE peak GPU memory in Stage A: {float(match.group(4)):.1f} GiB allocated, "
          f"{float(match.group(5)):.1f} GiB reserved; Stage B adds about {cache:.1f} GiB "
          f"for the propagated inputs")
print(f"PROBE projected Stage A: {stage_a:.1f} h on {'two GPUs' if two_gpus else 'one GPU'}; "
      f"Stage B: {stage_b:.1f} h on one GPU (training steps only)")
PY
}

# Stage 3 for four optimizer steps on the uncalibrated converter-on model
# (the residual's graph does not depend on the transforms): peak GPU memory
# of the full-length microbatch, read from nvidia-smi while it runs.
probe_stage3() {
  local log_path="${LOG_ROOT}/${RUN_NAME}_probe_stage3.log"
  local memory_path="${LOG_ROOT}/${RUN_NAME}_probe_stage3.gpu_memory.txt"
  local output_dir="${RUN_DIR}/probe_stage3"
  local watcher="" status=0
  if [[ "${DRY_RUN}" != "1" ]]; then
    mkdir -p "${output_dir}"
    : > "${memory_path}"
    if command -v nvidia-smi >/dev/null 2>&1; then
      (
        # The watcher gives up the launcher's run lock (fd 9): its last sleep
        # outlives the probe by a few seconds and would otherwise make a run
        # started right after the probe stop with "another run already runs".
        exec 9>&-
        # $$ is the launcher; the loop ends with it even if it is killed.
        while kill -0 $$ 2>/dev/null; do
          nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits \
            -i "${GPU_A}" >> "${memory_path}" 2>/dev/null || true
          sleep 5
        done
      ) &
      watcher=$!
    fi
  fi
  run_step "${RUN_NAME}_probe_stage3 (4 optimizer steps)" "${GPU_A}" "${log_path}" \
    "${PYTHON_BIN}" -m ADC.llama.runs.llama_smooth_quant_adc_ptq \
    --model_name "${MODEL_ID}" \
    --torch_dtype "${TORCH_DTYPE}" \
    --output_dir "${output_dir}" \
    --no_date_suffix \
    --wandb_run_name "${RUN_NAME}_probe_stage3" \
    --preprocess_method none \
    --fq_nsamples "${fq_nsamples}" \
    --fq_cali_bsz "${fq_cali_bsz}" \
    "${HW_ARGS[@]}" \
    --eval_datasets wikitext2 \
    --eval_split test \
    --max_eval_samples "${max_eval_samples}" \
    --max_length "${max_length}" \
    --stride "${stride}" \
    --max_eval_windows 2 \
    --disable_visualizations \
    --disable_wandb \
    "${STAGE3_ARGS[@]}" \
    --lora_epochs 1 \
    --lora_nsamples $(( 4 * fq_cali_bsz )) \
    "${SEED_ARGS[@]}" \
    --skip_model_save \
    ${CONVENTION_ARGS[@]+"${CONVENTION_ARGS[@]}"} || status=$?
  if [[ -n "${watcher}" ]]; then
    kill "${watcher}" 2>/dev/null || true
    wait "${watcher}" 2>/dev/null || true
  fi
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  local settings="LoRA microbatch ${lora_micro} x ${lora_accum}, teacher on ${LORA_TEACHER_DEVICE}, gradient checkpointing ${LORA_GRADIENT_CHECKPOINTING}"
  # The runner's own measurement, printed after the last optimizer step.
  local measured
  measured="$(grep -E '\[ADC-LoRA\] [0-9]+ optimizer steps in' "${log_path}" | tail -n 1 || true)"
  if [[ -n "${measured}" ]]; then
    echo "PROBE Stage 3 (${settings}): ${measured#*\[ADC-LoRA\] }"
    "${PYTHON_BIN}" - "${measured}" "${lora_nsamples}" "${fq_cali_bsz}" "${lora_epochs}" <<'PY'
import re
import sys

line, nsamples, batch, epochs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
match = re.search(r"\(([\d.]+) s/step\)", line)
if match:
    steps = (nsamples // batch) * epochs
    print(f"PROBE projected Stage 3: {float(match.group(1)) * steps / 3600.0:.1f} h "
          f"({steps} optimizer steps)")
PY
  fi
  if [[ -s "${memory_path}" ]]; then
    local peak
    peak="$(sort -t, -k1,1n "${memory_path}" | tail -n 1)"
    echo "PROBE Stage 3 nvidia-smi (sampled every 5 s, may miss the peak): ${peak%%,*} MiB of${peak##*,} MiB"
  fi
  if (( status != 0 )); then
    echo "PROBE Stage 3 FAILED; the end of its log is printed above. For an out-of-memory error use LORA_GRADIENT_CHECKPOINTING=1 or a smaller LORA_MICROBATCH_SIZE"
  fi
  return "${status}"
}

probe() {
  local failed=0
  if [[ "${PROBE}" == "1" || "${PROBE}" == "flatquant" ]]; then
    probe_flatquant || failed=1
  fi
  if [[ "${PROBE}" == "1" || "${PROBE}" == "stage3" ]]; then
    probe_stage3 || failed=1
  fi
  return "${failed}"
}

# ---------------------------------------------------------------------------

if [[ "${DRY_RUN}" != "1" ]]; then
  mkdir -p "${TABLE2_ROOT}"
  if command -v flock >/dev/null 2>&1; then
    exec 9>"${TABLE2_ROOT}/.run${RUN_SUFFIX}.lock"
    flock -n 9 || die "another run_table2_two_gpu.sh already runs in ${OUTPUT_ROOT}"
  fi
  if [[ "${SMOKE}" == "1" && "${OUTPUT_ROOT}" == */smoke ]]; then
    # A smoke run always starts from scratch so that every phase is exercised.
    rm -rf "${OUTPUT_ROOT}"
  fi
  mkdir -p "${RESULTS_DIR}" "${LOG_ROOT}" "${RUN_DIR}"
fi

log "MODEL=${MODEL} (${MODEL_ID}, ${NUM_LAYERS} layers) SEED=${SEED} CONVENTION=${CONVENTION} SMOKE=${SMOKE} DRY_RUN=${DRY_RUN} PROBE=${PROBE}"
if (( TWO_GPUS )); then
  log "GPU A=${GPU_A}: Stage A layers 0-$(( STAGE_A_SPLIT - 1 )), then Stage B, Stage 3 and the Stages 1-3 evaluation"
  log "GPU B=${GPU_B}: Stage A layers ${STAGE_A_SPLIT}-$(( NUM_LAYERS - 1 )), then the BF16 reference and the Stages 1-2 evaluation"
else
  log "One GPU (${GPU_A}): every step runs in sequence"
fi
log "FlatQuant batch ${fq_cali_bsz} in microbatches of ${fq_micro:-${fq_cali_bsz}}; LoRA microbatch ${lora_micro} x ${lora_accum}; teacher on ${LORA_TEACHER_DEVICE}; LoRA gradient checkpointing ${LORA_GRADIENT_CHECKPOINTING}"
log "TORCH_DTYPE=${TORCH_DTYPE} LORA_DTYPE=${LORA_DTYPE} LM_EVAL=${LM_EVAL} (batch size ${LM_EVAL_BATCH_SIZE}) BF16_EVAL=${BF16_EVAL} MAX_ATTEMPTS=${MAX_ATTEMPTS} PRE_LORA_PPL_THRESHOLD=${PRE_LORA_PPL_THRESHOLD:-off}"
log "Outputs: ${OUTPUT_ROOT}"

if [[ -z "${THREADS_PER_LANE:-}" ]]; then
  cpu_count="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)"
  THREADS_PER_LANE=$(( cpu_count / (TWO_GPUS + 1) ))
  (( THREADS_PER_LANE >= 1 )) || THREADS_PER_LANE=1
fi
export OMP_NUM_THREADS="${THREADS_PER_LANE}"
export MKL_NUM_THREADS="${THREADS_PER_LANE}"
log "CPU threads per lane: ${THREADS_PER_LANE}"

if [[ "${PROBE}" != "0" ]]; then
  probe
  exit $?
fi

any_failed=0

# Phase 1 and 2: Stage A in two parts, then the merge.
if [[ "${DRY_RUN}" != "1" && "${SKIP_COMPLETED}" == "1" && ( -f "${STAGE_A}" || -f "${TRANSFORMS}" ) ]]; then
  log "skip Stage A: the merged Stage A transforms or the final transforms exist"
elif is_completed "${RUN_NAME}"; then
  log "skip Stage A: ${RUN_NAME} is complete"
else
  stage_a_failed=0
  if (( TWO_GPUS )) && [[ "${DRY_RUN}" != "1" ]]; then
    ( LANE_LABEL="gpu${GPU_A}"; stage_a_part 0 "${GPU_A}" 0 "${STAGE_A_SPLIT}" ) &
    part0_pid=$!
    ( LANE_LABEL="gpu${GPU_B}"; stage_a_part 1 "${GPU_B}" "${STAGE_A_SPLIT}" "${NUM_LAYERS}" ) &
    part1_pid=$!
    wait "${part0_pid}" || stage_a_failed=1
    wait "${part1_pid}" || stage_a_failed=1
  else
    stage_a_part 0 "${GPU_A}" 0 "${STAGE_A_SPLIT}" || stage_a_failed=1
    stage_a_part 1 "${GPU_B}" "${STAGE_A_SPLIT}" "${NUM_LAYERS}" || stage_a_failed=1
  fi
  if (( stage_a_failed )); then
    log "Stage A FAILED; fix the cause and rerun the same command to resume"
    any_failed=1
  else
    merge_stage_a || any_failed=1
  fi
fi

# Phase 3: the main run, with the BF16 reference and the Stages 1-2
# evaluation on the other GPU.
if (( any_failed == 0 )); then
  if [[ "${DRY_RUN}" != "1" ]]; then
    rm -f "${MAIN_FINISHED}"
  fi
  if (( TWO_GPUS )) && [[ "${DRY_RUN}" != "1" ]]; then
    ( LANE_LABEL="gpu${GPU_B}"; side_lane "${GPU_B}" ) &
    side_pid=$!
    LANE_LABEL="gpu${GPU_A}" main_run "${GPU_A}" || any_failed=1
    touch "${MAIN_FINISHED}"
    refresh_summary
    wait "${side_pid}" || any_failed=1
  else
    main_run "${GPU_A}" || any_failed=1
    if [[ "${DRY_RUN}" != "1" ]]; then
      touch "${MAIN_FINISHED}"
    fi
    refresh_summary
    side_lane "${GPU_B}" || any_failed=1
  fi
fi

# Phase 4: the summary and the headline numbers.
if [[ "${DRY_RUN}" != "1" ]]; then
  refresh_summary
  if headline="$("${PYTHON_BIN}" "${SCRIPT_DIR}/summarize_table2_two_gpu.py" \
      --results-dir "${RESULTS_DIR}" --model "${MODEL}" --model-label "${MODEL_LABEL}" \
      --convention "${CONVENTION}" --seed "${SEED}" --run-suffix "${RUN_SUFFIX}" --headline)"; then
    while IFS= read -r line; do
      [[ -n "${line}" ]] || continue
      log "RESULT ${line}"
      printf '%s %s\n' "$(date '+%F %T')" "${line}" >> "${RESULTS_LOG}"
    done <<< "${headline}"
  else
    log "could not read the final numbers; see ${RESULTS_DIR}"
  fi
  if [[ -f "${OUTPUT_ROOT}/summary.md" ]]; then
    cat "${OUTPUT_ROOT}/summary.md"
  fi
  printf 'finished %s; failed=%d\nsummary: %s\nlatex rows: %s\nheadlines: %s\n' \
    "$(date '+%F %T')" "${any_failed}" "${OUTPUT_ROOT}/summary.md" \
    "${OUTPUT_ROOT}/table_rows.tex" "${RESULTS_LOG}" > "${OUTPUT_ROOT}/status.txt"
fi
if (( any_failed )); then
  log "Some steps FAILED; see the FAIL lines above. Rerun the same command to resume."
fi
log "All steps finished. Summary: ${OUTPUT_ROOT}/summary.md; LaTeX rows: ${OUTPUT_ROOT}/table_rows.tex; headlines: ${RESULTS_LOG}"
exit "${any_failed}"
