#!/usr/bin/env bash
# The paper's Table 2 (floor reading) with seeds: every row that depends on a
# seed, for every model, trained from scratch.
#
# Two jobs per (model, seed):
#
#   adcquant   "ADC-Quant, Stages 1-2" and "ADC-Quant, Stages 1-3". The job
#              calls run_table2_seeds.sh with ADC_MIDPOINT=0, so it is the
#              protocol of the seeds run under the paper's floor reading:
#              FlatQuant Stage A, the converter-aware Stage B, ADC scale
#              calibration, converter-on perplexity and the eight downstream
#              tasks, the Stage 3 residual, perplexity and downstream again.
#   flatquant  "FlatQuant, no ADC" and "ADC, no calib.". FlatQuant is
#              calibrated without the converter in the loss
#              (--fq_bypass_adc_floor, Stage A only, the calibration of
#              run_matched_lora_control.sh). The saved transforms are then
#              evaluated with the converter bypassed (perplexity and the eight
#              tasks) and with the converter enabled (perplexity only).
#
# The BF16 row has no seed (nothing in it is random) and is not rerun.
#
# dtype per model, as in the paper's rows: Llama-3.2-1B float16, SmolLM2 and
# TinyLlama bfloat16. DTYPE_<KEY> overrides it, e.g. DTYPE_LLAMA32_1B=bfloat16;
# every dtype has its own output directories.
#
# Every GPU in GPUS takes the next job from one queue. The queue is
# seed-major (all jobs of the first seed, then the second, ...), so a
# complete one-seed table exists early and no GPU waits for the other.
# Rerunning the same command skips finished jobs and resumes the others from
# their checkpoints. A job is finished when its result record holds every
# number of its rows; a record that lost a corpus is evaluated again. After
# every job summary.md and table_rows.tex are rebuilt.
#
# See ADC/llama/TABLE2_FLOOR_SEEDS.md.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
SMOKE="${SMOKE:-0}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_COMPLETED="${SKIP_COMPLETED:-1}"
# A smoke run uses two seeds, enough for a mean and a std.
if [[ -z "${SEEDS+x}" ]]; then
  if [[ "${SMOKE}" == "1" ]]; then
    SEEDS="42 43"
  else
    SEEDS="42 43 44"
  fi
fi
# Slowest model first, so the queue keeps the GPUs balanced.
MODELS="${MODELS:-smollm2_17b tinyllama_11b llama32_1b}"
ROWS="${ROWS:-adcquant flatquant}"
# An explicit "row:key:seed ..." order instead of the seed-major product.
JOBS="${JOBS-}"
# One or two of the GPU indices 0 and 1.
GPUS="${GPUS:-0 1}"
# 1: --lora_data_seed <seed> permutes the residual's calibration pool, so the
# 256 training sequences change with the seed, as in the midpoint seeds run.
DATA_SEED="${DATA_SEED:-1}"
# 1: --lora_init_seed <seed> reseeds the generators right before the adapters
# are created, so their initialization follows the seed. 0: the adapters
# follow the global generator, which the downstream pass before Stage 3
# leaves at the fixed seed of lm-evaluation-harness; every uninterrupted seed
# then starts from the same adapters (the midpoint seeds run was made so).
LORA_INIT_SEED="${LORA_INIT_SEED:-1}"
LORA_DTYPE="${LORA_DTYPE:-float32}"
LM_EVAL="${LM_EVAL:-1}"
LM_EVAL_BATCH_SIZE="${LM_EVAL_BATCH_SIZE:-16}"
LORA_TEACHER_DEVICE="${LORA_TEACHER_DEVICE:-cuda}"
# Physical microbatch x accumulation, product 4 as in every Table 2 run.
LORA_MICROBATCH_SIZE="${LORA_MICROBATCH_SIZE:-2}"
LORA_GRADIENT_ACCUMULATION_STEPS="${LORA_GRADIENT_ACCUMULATION_STEPS:-2}"
# The ADC-Quant job stops before the downstream tasks and Stage 3 when the
# calibrated backbone's converter-on perplexity exceeds this; empty disables.
PRE_LORA_PPL_THRESHOLD="${PRE_LORA_PPL_THRESHOLD-500}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-2}"
SAVE_MODEL="${SAVE_MODEL:-0}"
# When this many jobs in a row fail on a GPU, each within
# FAST_FAILURE_SECONDS, the GPU is checked. If CUDA does not start on it or
# another process holds more than GPU_BUSY_MIB of its memory, the GPU stops
# taking jobs and returns those jobs to the queue: a GPU that cannot run
# anything must not use up the jobs of the other one.
MAX_FAST_FAILURES="${MAX_FAST_FAILURES:-2}"
FAST_FAILURE_SECONDS="${FAST_FAILURE_SECONDS:-900}"
GPU_BUSY_MIB="${GPU_BUSY_MIB:-2048}"
# Seconds the failed processes get to release the GPU before the check.
GPU_CHECK_DELAY_SECONDS="${GPU_CHECK_DELAY_SECONDS:-10}"
TABLE2_ROOT="${TABLE2_ROOT:-${SCRIPT_DIR}/table2_floor_seeds_results}"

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

model_id_for() {
  case "$1" in
    llama32_1b) echo "meta-llama/Llama-3.2-1B" ;;
    smollm2_17b) echo "HuggingFaceTB/SmolLM2-1.7B" ;;
    tinyllama_11b) echo "TinyLlama/TinyLlama_v1.1" ;;
    *) return 1 ;;
  esac
}

# dtype of the paper's rows of this model, unless DTYPE_<KEY> is set.
dtype_for() {
  local key="$1" name value
  name="DTYPE_$(printf '%s' "${key}" | tr '[:lower:]' '[:upper:]')"
  value="${!name:-}"
  if [[ -z "${value}" ]]; then
    case "${key}" in
      llama32_1b) value="float16" ;;
      *) value="bfloat16" ;;
    esac
  fi
  printf '%s' "${value}"
}

# ---------------------------------------------------------------------------
# Validation

for flag in SMOKE DRY_RUN SKIP_COMPLETED DATA_SEED LORA_INIT_SEED LM_EVAL SAVE_MODEL; do
  [[ "${!flag}" =~ ^[01]$ ]] || die "${flag} must be 0 or 1, got '${!flag}'"
done
for count in MAX_ATTEMPTS MAX_FAST_FAILURES FAST_FAILURE_SECONDS GPU_BUSY_MIB; do
  [[ "${!count}" =~ ^[1-9][0-9]*$ ]] || die "${count} must be a positive integer, got '${!count}'"
done
[[ "${GPU_CHECK_DELAY_SECONDS}" =~ ^[0-9]+$ ]] \
  || die "GPU_CHECK_DELAY_SECONDS must be a non-negative integer, got '${GPU_CHECK_DELAY_SECONDS}'"
[[ "${LM_EVAL_BATCH_SIZE}" =~ ^(auto|[1-9][0-9]*)$ ]] \
  || die "LM_EVAL_BATCH_SIZE must be a positive integer or auto, got '${LM_EVAL_BATCH_SIZE}'"
[[ "${LORA_DTYPE}" =~ ^(float32|bfloat16|float16)$ ]] \
  || die "LORA_DTYPE must be float32, bfloat16 or float16, got '${LORA_DTYPE}'"
[[ -z "${PRE_LORA_PPL_THRESHOLD}" || "${PRE_LORA_PPL_THRESHOLD}" =~ ^[0-9]+(\.[0-9]+)?$ ]] \
  || die "PRE_LORA_PPL_THRESHOLD must be empty or a number, got '${PRE_LORA_PPL_THRESHOLD}'"
[[ "${LORA_TEACHER_DEVICE}" =~ ^(cpu|cuda)$ ]] \
  || die "LORA_TEACHER_DEVICE must be cpu or cuda, got '${LORA_TEACHER_DEVICE}'"
[[ "${LORA_MICROBATCH_SIZE}" =~ ^[1-9][0-9]*$ && "${LORA_GRADIENT_ACCUMULATION_STEPS}" =~ ^[1-9][0-9]*$ ]] \
  || die "LORA_MICROBATCH_SIZE and LORA_GRADIENT_ACCUMULATION_STEPS must be positive integers"
if [[ "${SMOKE}" != "1" ]]; then
  (( LORA_MICROBATCH_SIZE * LORA_GRADIENT_ACCUMULATION_STEPS == 4 )) \
    || die "LORA_MICROBATCH_SIZE x LORA_GRADIENT_ACCUMULATION_STEPS must equal the effective batch 4"
fi
# The paper's table reads the converter with the floor; the midpoint table is
# run_table2_seeds.sh.
if [[ "${ADC_MIDPOINT:-0}" != "0" ]]; then
  die "this script runs the floor reading only; unset ADC_MIDPOINT (the midpoint table is run_table2_seeds.sh)"
fi

read -r -a GPU_LIST <<< "${GPUS}"
(( ${#GPU_LIST[@]} == 1 || ${#GPU_LIST[@]} == 2 )) \
  || die "GPUS must hold one or two GPU indices, got '${GPUS}'"
for gpu in "${GPU_LIST[@]}"; do
  # run_table2_seeds.sh maps its two lanes to the GPUs 0 and 1.
  [[ "${gpu}" =~ ^[01]$ ]] || die "GPUS must hold the indices 0 and/or 1, got '${GPUS}'"
done
if (( ${#GPU_LIST[@]} == 2 )) && [[ "${GPU_LIST[0]}" == "${GPU_LIST[1]}" ]]; then
  die "GPUS lists the same GPU twice: '${GPUS}'"
fi

for seed in ${SEEDS}; do
  [[ "${seed}" =~ ^[0-9]+$ ]] || die "seeds must be non-negative integers, got '${seed}'"
done
for key in ${MODELS}; do
  model_id_for "${key}" >/dev/null || die "unknown model key '${key}'"
done
for row in ${ROWS}; do
  [[ "${row}" =~ ^(adcquant|flatquant)$ ]] || die "ROWS must hold adcquant and/or flatquant, got '${row}'"
done

JOB_LIST=()
if [[ -n "${JOBS// /}" ]]; then
  for job in ${JOBS}; do
    JOB_LIST+=("${job}")
  done
else
  for seed in ${SEEDS}; do
    for row in ${ROWS}; do
      for key in ${MODELS}; do
        JOB_LIST+=("${row}:${key}:${seed}")
      done
    done
  done
fi
(( ${#JOB_LIST[@]} > 0 )) || die "nothing to run: the job list is empty"
JOB_KEYS=""
for job in "${JOB_LIST[@]}"; do
  [[ "${job}" =~ ^(adcquant|flatquant):([a-z0-9_]+):([0-9]+)$ ]] \
    || die "jobs must be row:key:seed with row adcquant or flatquant, got '${job}'"
  model_id_for "${BASH_REMATCH[2]}" >/dev/null \
    || die "unknown model key '${BASH_REMATCH[2]}' in job '${job}'"
  case " ${JOB_KEYS} " in
    *" ${BASH_REMATCH[2]} "*) ;;
    *) JOB_KEYS="${JOB_KEYS} ${BASH_REMATCH[2]}" ;;
  esac
done
for key in ${JOB_KEYS}; do
  [[ "$(dtype_for "${key}")" =~ ^(float16|bfloat16|float32)$ ]] \
    || die "the dtype of ${key} must be float16, bfloat16 or float32, got '$(dtype_for "${key}")'"
done

# ---------------------------------------------------------------------------
# Output layout

OUTPUT_ROOT="${TABLE2_ROOT}"
RUN_SUFFIX=""
if [[ "${SMOKE}" == "1" ]]; then
  OUTPUT_ROOT="${TABLE2_ROOT}/smoke"
  RUN_SUFFIX="_smoke"
fi
LOG_ROOT="${OUTPUT_ROOT}/logs"
RESULTS_LOG="${OUTPUT_ROOT}/results.log"
QUEUE_DIR="${OUTPUT_ROOT}/.queue"
# TABLE2_ROOT handed to run_table2_seeds.sh; that script appends _floor, the
# dtype when it is not bfloat16, and /smoke.
ADCQUANT_BASE="${OUTPUT_ROOT}/adcquant"

# The output directory run_table2_seeds.sh derives for one dtype.
adcquant_root_for() {
  local dtype="$1" root="${ADCQUANT_BASE}_floor"
  if [[ "${dtype}" != "bfloat16" ]]; then
    root="${root}_${dtype}"
  fi
  if [[ "${LORA_DTYPE}" != "float32" ]]; then
    root="${root}_lora_${LORA_DTYPE}"
  fi
  if [[ "${SMOKE}" == "1" ]]; then
    root="${root}/smoke"
  fi
  printf '%s' "${root}"
}

# The output directory of the FlatQuant jobs of one dtype, named the same way.
flatquant_root_for() {
  local dtype="$1" root="${OUTPUT_ROOT}/flatquant"
  if [[ "${dtype}" != "bfloat16" ]]; then
    root="${root}_${dtype}"
  fi
  printf '%s' "${root}"
}

# The results/ directories the summary reads, one per dtype in use.
ADCQUANT_RESULTS_DIRS=()
FLATQUANT_RESULTS_DIRS=()
FLATQUANT_ROOTS=()
for key in llama32_1b smollm2_17b tinyllama_11b; do
  results_dir="$(adcquant_root_for "$(dtype_for "${key}")")/results"
  known=0
  for existing in ${ADCQUANT_RESULTS_DIRS[@]+"${ADCQUANT_RESULTS_DIRS[@]}"}; do
    if [[ "${existing}" == "${results_dir}" ]]; then
      known=1
    fi
  done
  if (( known == 0 )); then
    ADCQUANT_RESULTS_DIRS+=("${results_dir}")
  fi
  flatquant_root="$(flatquant_root_for "$(dtype_for "${key}")")"
  known=0
  for existing in ${FLATQUANT_ROOTS[@]+"${FLATQUANT_ROOTS[@]}"}; do
    if [[ "${existing}" == "${flatquant_root}" ]]; then
      known=1
    fi
  done
  if (( known == 0 )); then
    FLATQUANT_ROOTS+=("${flatquant_root}")
    FLATQUANT_RESULTS_DIRS+=("${flatquant_root}/results")
  fi
done

# ---------------------------------------------------------------------------
# Runner arguments of the FlatQuant jobs: the calibration of
# run_matched_lora_control.sh (BACKBONE=flatquant) and the evaluation of
# run_flatquant_noadc_downstream.sh, with the hardware and evaluation
# settings of run_table2_seeds.sh.

calibration_batches=100
adc_calibration_batch_size=4
calibration_length=512
max_eval_samples=1000
max_length=2048
stride=1024
fq_nsamples=1024
fq_cali_bsz=16
fq_epochs=30
smoke_args=()
if [[ "${SMOKE}" == "1" ]]; then
  calibration_batches=1
  adc_calibration_batch_size=1
  calibration_length=64
  max_eval_samples=2
  max_length=64
  stride=32
  fq_nsamples=2
  fq_cali_bsz=1
  fq_epochs=1
  smoke_args=(--max_eval_windows 8)
fi

FLATQUANT_ARGS=(
  --preprocess_method flat_quant
  --fq_w_bits 4
  --fq_a_bits 4
  --fq_nsamples "${fq_nsamples}"
  --fq_cali_bsz "${fq_cali_bsz}"
  --fq_epochs "${fq_epochs}"
  --fq_diag_mlp
  --fq_bypass_adc_floor
  --fq_stage_b_epochs 0
)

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

summary_command() {
  "${PYTHON_BIN}" "${SCRIPT_DIR}/summarize_table2_floor_seeds.py" \
    --adcquant-results-dir "${ADCQUANT_RESULTS_DIRS[@]}" \
    --flatquant-results-dir "${FLATQUANT_RESULTS_DIRS[@]}" \
    --run-suffix "${RUN_SUFFIX}" \
    "$@"
}

# run_is_complete <adcquant|flatquant|adcon> <key> <seed>: true when the run's
# result record holds every number of its rows; otherwise prints what is
# missing. A corpus the runner could not load leaves a successful record
# without its perplexity.
run_is_complete() {
  local -a downstream_args=()
  if [[ "${LM_EVAL}" != "1" ]]; then
    downstream_args=(--no-downstream)
  fi
  summary_command --missing "$1:$2:$3" ${downstream_args[@]+"${downstream_args[@]}"}
}

is_completed() {
  [[ "${DRY_RUN}" != "1" && "${SKIP_COMPLETED}" == "1" ]] && run_is_complete "$@" >/dev/null
}

# run_step <label> <log> <command...>: one command with its output in <log>.
# On failure the console shows the end of <log>, or of the caller's
# failure_log when that file exists (the log that holds the Python error).
run_step() {
  local label="$1" log_path="$2"
  shift 2
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run] %s\n ' "${label}"
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi

  local started="${SECONDS}" status=0
  if [[ -f "${log_path}" ]]; then
    mv "${log_path}" "${log_path}.$(date '+%Y%m%d_%H%M%S')"
  fi
  log "START ${label} (log: ${log_path})"
  {
    printf 'Running:'
    printf ' %q' "$@"
    printf '\n'
  } > "${log_path}"
  "$@" >> "${log_path}" 2>&1 || status=$?
  local minutes=$(( (SECONDS - started) / 60 ))
  if (( status == 0 )); then
    log "DONE  ${label} (${minutes} min)"
  else
    local shown="${failure_log:-${log_path}}"
    if [[ ! -s "${shown}" ]]; then
      shown="${log_path}"
    fi
    log "FAIL  ${label} (exit ${status} after ${minutes} min); see ${shown}"
    # The end of the log, so the console shows why the step failed.
    tail -n 15 "${shown}" 2>/dev/null | cut -c1-400 | sed 's/^/    | /' || true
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

# with_lock <lock directory> <command...>: mkdir is atomic, so only one
# process at a time runs the command. Messages go to stderr because callers
# read the command's stdout.
with_lock() {
  local lock="$1" waited=0 status=0
  shift
  until mkdir "${lock}" 2>/dev/null; do
    sleep 1
    waited=$(( waited + 1 ))
    if (( waited >= 300 )); then
      log "the lock ${lock} is older than five minutes; removing it" >&2
      rmdir "${lock}" 2>/dev/null || true
      waited=0
    fi
  done
  "$@" || status=$?
  rmdir "${lock}" 2>/dev/null || true
  return "${status}"
}

pop_job() {
  local pending="${QUEUE_DIR}/pending" job=""
  if [[ -s "${pending}" ]]; then
    job="$(head -n 1 "${pending}")"
    tail -n +2 "${pending}" > "${pending}.next"
    mv "${pending}.next" "${pending}"
  fi
  printf '%s' "${job}"
}

# The next job of the queue, empty when none is left.
claim_job() {
  with_lock "${QUEUE_DIR}/lock" pop_job
}

push_jobs() {
  printf '%s\n' "$@" >> "${QUEUE_DIR}/pending"
}

# Put jobs back at the end of the queue.
return_jobs() {
  with_lock "${QUEUE_DIR}/lock" push_jobs "$@"
}

write_summary() {
  local expected=0 seed
  for seed in ${SEEDS}; do
    expected=$(( expected + 1 ))
  done
  summary_command \
    --expected-seeds "${expected}" \
    --markdown-output "${OUTPUT_ROOT}/summary.md" \
    --latex-output "${OUTPUT_ROOT}/table_rows.tex" >/dev/null
}

# Rebuild summary.md and table_rows.tex from whatever has finished.
refresh_summary() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  with_lock "${OUTPUT_ROOT}/.summary.lock.d" write_summary \
    || log "summary failed; rerun summarize_table2_floor_seeds.py manually"
}

# One line with the job's numbers, on the console and in results.log.
print_headline() {
  local job="$1" line
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  if line="$(summary_command --headline "${job}")"; then
    log "RESULT ${line}"
    printf '%s %s\n' "$(date '+%F %T')" "${line}" >> "${RESULTS_LOG}"
  else
    log "could not read the numbers of ${job}"
  fi
}

# ---------------------------------------------------------------------------
# Jobs

# The two ADC-Quant rows of one (model, seed): run_table2_seeds.sh with the
# floor reading, one job on one GPU. That script retries, resumes from its
# checkpoints and writes results/<run>.json under its own output directory.
adcquant_job() {
  local key="$1" seed="$2" gpu="$3"
  local dtype root
  dtype="$(dtype_for "${key}")"
  root="$(adcquant_root_for "${dtype}")"
  local run_name="${key}_floor_seed${seed}${RUN_SUFFIX}"
  local json_path="${root}/results/${run_name}.json"
  if is_completed adcquant "${key}" "${seed}"; then
    log "skip completed ${run_name}"
    return 0
  fi

  local gpu0_jobs="" gpu1_jobs=""
  if [[ "${gpu}" == "0" ]]; then
    gpu0_jobs="${key}:${seed}"
  else
    gpu1_jobs="${key}:${seed}"
  fi
  # Every knob of run_table2_seeds.sh is set here, so nothing leaks in from
  # the caller's environment; ADC_MIDPOINT=0 is the floor reading.
  local -a cmd=(
    env
    "ADC_MIDPOINT=0"
    "NO_ADC_EVAL=0"
    "TORCH_DTYPE=${dtype}"
    "LORA_DTYPE=${LORA_DTYPE}"
    "SMOKE=${SMOKE}"
    "DRY_RUN=${DRY_RUN}"
    "SKIP_COMPLETED=${SKIP_COMPLETED}"
    "SEEDS=${seed}"
    "GPU0_MODELS="
    "GPU1_MODELS="
    "GPU0_SEEDS=${seed}"
    "GPU1_SEEDS=${seed}"
    "GPU0_JOBS=${gpu0_jobs}"
    "GPU1_JOBS=${gpu1_jobs}"
    "DATA_SEED=${DATA_SEED}"
    "LORA_INIT_SEED=${LORA_INIT_SEED}"
    "LM_EVAL=${LM_EVAL}"
    "LM_EVAL_BATCH_SIZE=${LM_EVAL_BATCH_SIZE}"
    "LORA_TEACHER_DEVICE=${LORA_TEACHER_DEVICE}"
    "LORA_MICROBATCH_SIZE=${LORA_MICROBATCH_SIZE}"
    "LORA_GRADIENT_ACCUMULATION_STEPS=${LORA_GRADIENT_ACCUMULATION_STEPS}"
    "PRE_LORA_PPL_THRESHOLD=${PRE_LORA_PPL_THRESHOLD}"
    "MAX_ATTEMPTS=${MAX_ATTEMPTS}"
    "SAVE_MODEL=${SAVE_MODEL}"
    "TABLE2_ROOT=${ADCQUANT_BASE}"
    "PYTHON_BIN=${PYTHON_BIN}"
    "THREADS_PER_LANE=${THREADS_PER_LANE}"
    bash "${SCRIPT_DIR}/run_table2_seeds.sh"
  )
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run] %s (%s, GPU %s): run_table2_seeds.sh with ADC_MIDPOINT=0; result expected in %s\n' \
      "${run_name}" "${dtype}" "${gpu}" "${json_path}"
    "${cmd[@]}"
    return 0
  fi

  # The runner's own log of this run, written by run_table2_seeds.sh.
  local failure_log="${root}/logs/${run_name}.log"
  local attempt problem
  for (( attempt = 1; attempt <= MAX_ATTEMPTS; attempt++ )); do
    if [[ -f "${json_path}" ]] && ! run_is_complete adcquant "${key}" "${seed}" >/dev/null; then
      # run_table2_seeds.sh skips a run that has a record. Set an incomplete
      # one aside, so the evaluation is repeated from the saved transforms
      # and adapters.
      mv "${json_path}" "${json_path}.incomplete.$(date '+%Y%m%d_%H%M%S')"
      log "${run_name}: set the incomplete result record aside; the evaluation is repeated"
    fi
    # That script has made its own MAX_ATTEMPTS attempts when it fails.
    run_step "${run_name} (ADC-Quant, ${dtype}, GPU ${gpu})" \
      "${LOG_ROOT}/${run_name}.console.log" "${cmd[@]}" || return 1
    if problem="$(run_is_complete adcquant "${key}" "${seed}")"; then
      print_headline "adcquant:${key}:${seed}"
      return 0
    fi
    log "FAIL  ${run_name}: the result record is incomplete (${problem}); see ${failure_log}"
  done
  log "GIVING UP on ${run_name} after ${MAX_ATTEMPTS} attempt(s)"
  return 1
}

# FlatQuant without the converter in the loss, then the evaluation with the
# converter bypassed: the "FlatQuant, no ADC" row. One attempt; it reuses
# saved transforms and resumes an interrupted calibration.
flatquant_once() {
  local key="$1" seed="$2" gpu="$3" dtype="$4" run_name="$5" root="$6"
  local output_dir="${root}/checkpoints/${run_name}"
  local transforms="${output_dir}/flat_quant_transforms.pt"
  local progress="${output_dir}/flat_quant_stage_a_progress.pt"
  local problem
  local -a source_args
  if [[ "${DRY_RUN}" != "1" && -f "${transforms}" ]]; then
    log "${run_name}: reusing the saved FlatQuant transforms"
    source_args=(--fq_reload_path "${transforms}" --fq_skip_stage_b_on_reload)
  else
    source_args=(--fq_save_transforms --fq_layer_checkpoint_path "${progress}")
    if [[ "${DRY_RUN}" != "1" && -f "${progress}" ]]; then
      log "${run_name}: resuming FlatQuant from its layer checkpoint"
      source_args+=(--fq_resume_layer_checkpoint)
    fi
  fi
  if [[ "${DRY_RUN}" != "1" ]]; then
    mkdir -p "${output_dir}"
  fi

  run_step "${run_name} (FlatQuant, no ADC, ${dtype}, GPU ${gpu})" \
    "${root}/logs/${run_name}.log" \
    env "CUDA_VISIBLE_DEVICES=${gpu}" \
    "${PYTHON_BIN}" -m ADC.llama.runs.llama_smooth_quant_adc_ptq \
    --model_name "$(model_id_for "${key}")" \
    --torch_dtype "${dtype}" \
    --output_dir "${output_dir}" \
    --no_date_suffix \
    --wandb_run_name "${run_name}" \
    --results_json_path "${root}/results/${run_name}.json" \
    "${FLATQUANT_ARGS[@]}" \
    "${source_args[@]}" \
    "${HW_ARGS[@]}" \
    "${EVAL_ARGS[@]}" \
    --seed "${seed}" \
    --lora_rank 0 \
    --adc_off_eval_only \
    --skip_model_save \
    ${LM_EVAL_ARGS[@]+"${LM_EVAL_ARGS[@]}"} || return 1
  if [[ "${DRY_RUN}" != "1" ]] && ! problem="$(run_is_complete flatquant "${key}" "${seed}")"; then
    log "FAIL  ${run_name}: the result record is incomplete (${problem})"
    return 1
  fi
}

# The same transforms with the converter enabled, perplexity only: the
# "ADC, no calib." row. --run_no_adc_eval also measures the bypassed
# perplexity again, which must reproduce the FlatQuant row.
adc_on_once() {
  local key="$1" seed="$2" gpu="$3" dtype="$4" run_name="$5" root="$6" transforms="$7"
  local output_dir="${root}/checkpoints/${run_name}"
  local problem
  if [[ "${DRY_RUN}" != "1" ]]; then
    if [[ ! -f "${transforms}" ]]; then
      log "FAIL  ${run_name}: ${transforms} not found"
      return 1
    fi
    mkdir -p "${output_dir}"
  fi

  run_step "${run_name} (ADC, no calib., ${dtype}, GPU ${gpu})" \
    "${root}/logs/${run_name}.log" \
    env "CUDA_VISIBLE_DEVICES=${gpu}" \
    "${PYTHON_BIN}" -m ADC.llama.runs.llama_smooth_quant_adc_ptq \
    --model_name "$(model_id_for "${key}")" \
    --torch_dtype "${dtype}" \
    --output_dir "${output_dir}" \
    --no_date_suffix \
    --wandb_run_name "${run_name}" \
    --results_json_path "${root}/results/${run_name}.json" \
    "${FLATQUANT_ARGS[@]}" \
    --fq_reload_path "${transforms}" \
    --fq_skip_stage_b_on_reload \
    "${HW_ARGS[@]}" \
    "${EVAL_ARGS[@]}" \
    --seed "${seed}" \
    --lora_rank 0 \
    --run_no_adc_eval \
    --skip_model_save || return 1
  if [[ "${DRY_RUN}" != "1" ]] && ! problem="$(run_is_complete adcon "${key}" "${seed}")"; then
    log "FAIL  ${run_name}: the result record is incomplete (${problem})"
    return 1
  fi
}

flatquant_job() {
  local key="$1" seed="$2" gpu="$3"
  local dtype root
  dtype="$(dtype_for "${key}")"
  root="$(flatquant_root_for "${dtype}")"
  local run_name="${key}_flatquant_seed${seed}${RUN_SUFFIX}"
  local adc_name="${key}_flatquant_seed${seed}_adcon${RUN_SUFFIX}"
  local transforms="${root}/checkpoints/${run_name}/flat_quant_transforms.pt"
  local ran=0

  if is_completed flatquant "${key}" "${seed}"; then
    log "skip completed ${run_name}"
  else
    with_attempts "${run_name}" \
      flatquant_once "${key}" "${seed}" "${gpu}" "${dtype}" "${run_name}" "${root}" \
      || return 1
    ran=1
  fi

  # Transforms evaluated again in this invocation get a new converter-enabled
  # evaluation too, whatever record an earlier one left.
  if (( ran == 0 )) && is_completed adcon "${key}" "${seed}"; then
    log "skip completed ${adc_name}"
  else
    with_attempts "${adc_name}" \
      adc_on_once "${key}" "${seed}" "${gpu}" "${dtype}" "${adc_name}" "${root}" "${transforms}" \
      || return 1
    ran=1
  fi
  # A rerun that only skips finished steps does not repeat the headline.
  if (( ran )); then
    print_headline "flatquant:${key}:${seed}"
  fi
}

run_job() {
  local job="$1" gpu="$2"
  local row key seed
  IFS=':' read -r row key seed <<< "${job}"
  case "${row}" in
    adcquant) adcquant_job "${key}" "${seed}" "${gpu}" ;;
    flatquant) flatquant_job "${key}" "${seed}" "${gpu}" ;;
  esac
}

# gpu_is_usable <gpu>: false when the GPU cannot run a job now, because
# nvidia-smi does not report it, another process holds its memory, or CUDA
# does not start on it.
gpu_is_usable() {
  local gpu="$1" used
  if command -v nvidia-smi >/dev/null 2>&1; then
    used="$(nvidia-smi -i "${gpu}" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
      | head -n 1 | tr -d ' ' || true)"
    if [[ ! "${used}" =~ ^[0-9]+$ ]]; then
      log "GPU ${gpu}: nvidia-smi does not report its memory"
      return 1
    fi
    if (( used > GPU_BUSY_MIB )); then
      log "GPU ${gpu}: ${used} MiB are held by another process"
      return 1
    fi
  fi
  if ! env "CUDA_VISIBLE_DEVICES=${gpu}" "${PYTHON_BIN}" -c \
      'import torch; torch.zeros(1, device="cuda")' >/dev/null 2>&1; then
    log "GPU ${gpu}: CUDA does not start on it"
    return 1
  fi
}

# One GPU: take jobs from the queue until it is empty. Jobs that fail are
# listed in ${QUEUE_DIR}/failed. After MAX_FAST_FAILURES jobs in a row that
# failed within FAST_FAILURE_SECONDS the GPU is checked: when it cannot run
# anything the worker puts those jobs back for the other GPU and stops; when
# it is usable the failures belong to the jobs and the worker goes on.
run_worker() {
  local gpu="$1" job started failed=0
  local -a fast_failed=()
  while true; do
    if ! job="$(claim_job)"; then
      log "ERROR: could not read the job queue"
      failed=1
      break
    fi
    if [[ -z "${job}" ]]; then
      break
    fi
    started="${SECONDS}"
    if run_job "${job}" "${gpu}"; then
      if (( ${#fast_failed[@]} > 0 )); then
        printf '%s\n' "${fast_failed[@]}" >> "${QUEUE_DIR}/failed"
        fast_failed=()
      fi
    else
      failed=1
      if (( SECONDS - started < FAST_FAILURE_SECONDS )); then
        fast_failed+=("${job}")
      else
        if (( ${#fast_failed[@]} > 0 )); then
          printf '%s\n' "${fast_failed[@]}" >> "${QUEUE_DIR}/failed"
          fast_failed=()
        fi
        printf '%s\n' "${job}" >> "${QUEUE_DIR}/failed"
      fi
    fi
    refresh_summary
    if (( ${#fast_failed[@]} >= MAX_FAST_FAILURES )); then
      log "${#fast_failed[@]} jobs in a row failed within ${FAST_FAILURE_SECONDS} s on GPU ${gpu} (${fast_failed[*]}); checking the GPU"
      sleep "${GPU_CHECK_DELAY_SECONDS}"
      if gpu_is_usable "${gpu}"; then
        log "GPU ${gpu} is usable, so the failures belong to these jobs; the GPU goes on"
        printf '%s\n' "${fast_failed[@]}" >> "${QUEUE_DIR}/failed"
        fast_failed=()
      else
        log "GPU ${gpu} STOPS; its last ${#fast_failed[@]} jobs go back to the queue"
        return_jobs "${fast_failed[@]}" || log "ERROR: could not return the jobs to the queue"
        printf '%s\n' "${gpu}" >> "${QUEUE_DIR}/stopped"
        return 1
      fi
    fi
  done
  if (( ${#fast_failed[@]} > 0 )); then
    printf '%s\n' "${fast_failed[@]}" >> "${QUEUE_DIR}/failed"
  fi
  log "no more jobs for GPU ${gpu}"
  return "${failed}"
}

# ---------------------------------------------------------------------------

if [[ -z "${THREADS_PER_LANE:-}" ]]; then
  cpu_count="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)"
  THREADS_PER_LANE=$(( cpu_count / ${#GPU_LIST[@]} ))
  (( THREADS_PER_LANE >= 1 )) || THREADS_PER_LANE=1
fi
export OMP_NUM_THREADS="${THREADS_PER_LANE}"
export MKL_NUM_THREADS="${THREADS_PER_LANE}"

if [[ "${DRY_RUN}" != "1" ]]; then
  mkdir -p "${TABLE2_ROOT}"
  if command -v flock >/dev/null 2>&1; then
    exec 9>"${TABLE2_ROOT}/.run${RUN_SUFFIX}.lock"
    flock -n 9 || die "another run_table2_floor_seeds.sh already runs in ${OUTPUT_ROOT}"
  fi
  if [[ "${SMOKE}" == "1" && "${OUTPUT_ROOT}" == */smoke ]]; then
    # A smoke run always starts from scratch so that every step is exercised.
    rm -rf "${OUTPUT_ROOT}"
  fi
  mkdir -p "${LOG_ROOT}"
  for flatquant_root in "${FLATQUANT_ROOTS[@]}"; do
    mkdir -p "${flatquant_root}/results" "${flatquant_root}/logs"
  done
  # Nothing else runs in this directory now, so what an interrupted run left
  # of the queue and of the summary lock is stale.
  rm -rf "${QUEUE_DIR}"
  rmdir "${OUTPUT_ROOT}/.summary.lock.d" 2>/dev/null || true
  mkdir -p "${QUEUE_DIR}"
  printf '%s\n' "${JOB_LIST[@]}" > "${QUEUE_DIR}/pending"
fi

log "Table 2 with seeds, floor reading. SMOKE=${SMOKE} DRY_RUN=${DRY_RUN} SKIP_COMPLETED=${SKIP_COMPLETED} MAX_ATTEMPTS=${MAX_ATTEMPTS} DATA_SEED=${DATA_SEED} LORA_INIT_SEED=${LORA_INIT_SEED} PRE_LORA_PPL_THRESHOLD=${PRE_LORA_PPL_THRESHOLD:-off}"
dtype_line=""
for key in ${JOB_KEYS}; do
  dtype_line="${dtype_line} ${key}=$(dtype_for "${key}")"
done
log "dtype per model:${dtype_line}; LORA_DTYPE=${LORA_DTYPE}"
log "LoRA microbatch ${LORA_MICROBATCH_SIZE} x ${LORA_GRADIENT_ACCUMULATION_STEPS}; teacher on ${LORA_TEACHER_DEVICE}; LM_EVAL=${LM_EVAL} (batch size ${LM_EVAL_BATCH_SIZE})"
log "GPUs: ${GPU_LIST[*]}; CPU threads per GPU: ${THREADS_PER_LANE}"
log "${#JOB_LIST[@]} jobs in queue order: ${JOB_LIST[*]}"
log "Outputs: ${OUTPUT_ROOT}"

any_failed=0
if [[ "${DRY_RUN}" == "1" ]]; then
  # The GPU of a job is decided at run time; the dry run shows the first one.
  for job in "${JOB_LIST[@]}"; do
    run_job "${job}" "${GPU_LIST[0]}" || any_failed=1
  done
else
  worker_pids=()
  for gpu in "${GPU_LIST[@]}"; do
    (
      LANE_LABEL="gpu${gpu}"
      run_worker "${gpu}"
    ) &
    worker_pids+=("$!")
  done
  for pid in "${worker_pids[@]}"; do
    wait "${pid}" || any_failed=1
  done

  refresh_summary
  if [[ -f "${OUTPUT_ROOT}/summary.md" ]]; then
    cat "${OUTPUT_ROOT}/summary.md"
  fi
  if [[ -s "${QUEUE_DIR}/stopped" ]]; then
    log "GPUs that STOPPED because they could not run a job: $(tr '\n' ' ' < "${QUEUE_DIR}/stopped"); check them with nvidia-smi before the next run"
  fi
  if [[ -s "${QUEUE_DIR}/failed" ]]; then
    log "Failed jobs: $(tr '\n' ' ' < "${QUEUE_DIR}/failed")"
  fi
  if [[ -s "${QUEUE_DIR}/pending" ]]; then
    any_failed=1
    log "Jobs NOT RUN: $(tr '\n' ' ' < "${QUEUE_DIR}/pending")"
  fi
  printf 'finished %s; failed=%d\nsummary: %s\nlatex rows: %s\nheadlines: %s\n' \
    "$(date '+%F %T')" "${any_failed}" "${OUTPUT_ROOT}/summary.md" \
    "${OUTPUT_ROOT}/table_rows.tex" "${RESULTS_LOG}" > "${OUTPUT_ROOT}/status.txt"
fi
if (( any_failed )); then
  log "NOT everything ran cleanly; see the FAIL and STOPS lines above. Rerun the same command to resume what is left."
fi
log "The queue is done. Summary: ${OUTPUT_ROOT}/summary.md; LaTeX rows: ${OUTPUT_ROOT}/table_rows.tex; headlines: ${RESULTS_LOG}"
exit "${any_failed}"
