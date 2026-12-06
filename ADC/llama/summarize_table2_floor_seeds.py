#!/usr/bin/env python3
"""The paper's Table 2 (floor reading) with seeds.

Reads the per-run JSON files written by run_table2_floor_seeds.sh and
reports, per model, every row of Table 2 that depends on a seed:

  FlatQuant, no ADC      FlatQuant calibrated without the converter in the
                         loss, evaluated with the converter bypassed
  ADC, no calib.         the same transforms with the converter enabled
                         (perplexity only)
  ADC-Quant, Stages 1-2  converter-aware calibration, converter on
  ADC-Quant, Stages 1-3  the same after the Stage 3 residual

for every seed, with the mean and the sample standard deviation, next to the
single-run rows printed in the paper. The BF16 row has no seed and is copied
from the paper. Unfinished seeds are shown as "—".

--latex-output writes the rows of Table 2 with mean ± std cells written as
\\pmcell{mean}{std}; define the macro in the paper, for example
\\newcommand{\\pmcell}[2]{#1\\,{\\scriptsize$\\pm$#2}}.

--headline <row>:<key>:<seed> prints one line with the numbers of a finished
job (row is adcquant or flatquant) and exits non-zero when it is not there.

--missing <run>:<key>:<seed> exits 0 when the record of one run (adcquant,
flatquant, or adcon for the converter-enabled evaluation) holds every number
its rows need, and otherwise prints what is missing and exits 1. The
launcher uses it to decide whether a run is finished; a corpus the runner
could not load leaves a record without its perplexity.
"""

import argparse
import json
import math
import re
from pathlib import Path
from typing import NamedTuple

try:
    from ADC.llama.summarize_stage3_ablation import MODELS, TASKS
    from ADC.llama.summarize_stage3_seeds import (
        avg,
        confidence_interval,
        fmt_pm,
        mean_std,
    )
except ImportError:  # run as a script from ADC/llama
    from summarize_stage3_ablation import MODELS, TASKS
    from summarize_stage3_seeds import (
        avg,
        confidence_interval,
        fmt_pm,
        mean_std,
    )


class Row(NamedTuple):
    id: str
    label: str
    latex: str
    # Which runs hold the row: "flatquant" (converter bypassed), "adcon" (the
    # same transforms, converter enabled) or "adcquant" (the full protocol).
    source: str
    perplexity_key: str
    downstream_key: str | None


ROWS = (
    Row("flatquant", "FlatQuant, no ADC", "FlatQuant, no ADC",
        "flatquant", "ppl_int4_ptq_{ds}", "downstream_int4_ptq"),
    Row("nocalib", "ADC, no calib.", "ADC, no calib.\\",
        "adcon", "ppl_adc_{ds}", None),
    Row("12", "ADC-Quant, Stages 1–2", "ADC-Quant, Stages 1--2",
        "adcquant", "ppl_adc_prelora_{ds}", "downstream_adc_ptq"),
    Row("13", "ADC-Quant, Stages 1–3", "ADC-Quant, Stages 1--3",
        "adcquant", "ppl_adc_{ds}", "downstream_adc_lora"),
)
ROWS_BY_ID = {row.id: row for row in ROWS}
SOURCES = (
    ("flatquant", "FlatQuant, no ADC"),
    ("adcon", "ADC, no calib."),
    ("adcquant", "ADC-Quant"),
)
# Rows evaluated with the converter enabled; bold marks the best of them.
CONVERTER_ROWS = ("nocalib", "12", "13")
COLUMNS = ["Wiki", "C4", *[short for _, short in TASKS], "Avg"]
LATEX_LABEL_WIDTH = 26

# Table 2 as printed in the paper (adc_aware_llm_aaai2027.tex): floor
# reading, one run per row. (Wiki, C4, accuracies in TASKS order, Avg); the
# collapsed "ADC, no calib." rows have no downstream numbers.
PAPER_TABLE2 = {
    "llama32_1b": {
        "bf16": (8.68, 13.13, (64.19, 32.15, 63.06, 61.83, 36.77, 74.70, 37.40, 63.91), 54.25),
        "flatquant": (14.13, 22.83, (51.98, 24.86, 55.25, 60.44, 33.02, 69.48, 32.00, 62.11), 48.64),
        "nocalib": (2402.19, 2614.93, None, None),
        "12": (26.66, 45.62, (40.03, 24.41, 53.43, 42.63, 26.02, 61.70, 27.00, 60.67), 41.99),
        "13": (14.03, 23.20, (49.96, 25.72, 53.67, 54.63, 29.27, 68.06, 34.60, 60.67), 47.07),
    },
    "smollm2_17b": {
        "bf16": (7.23, 11.82, (71.44, 49.99, 65.75, 73.36, 47.27, 77.42, 43.80, 72.39), 62.68),
        "flatquant": (15.94, 24.52, (56.90, 28.95, 56.43, 56.94, 34.64, 69.75, 35.00, 61.74), 50.05),
        "nocalib": (15073.82, 11190.46, None, None),
        "12": (14.70, 23.37, (53.24, 26.86, 54.70, 58.75, 32.25, 68.23, 36.20, 55.23), 48.18),
        "13": (10.73, 17.64, (60.12, 31.23, 60.06, 64.31, 38.57, 71.27, 38.60, 66.09), 53.78),
    },
    "tinyllama_11b": {
        "bf16": (7.01, 10.72, (55.57, 26.16, 49.17, 42.59, 30.12, 70.46, 23.80, 54.77), 44.08),
        "flatquant": (10.11, 16.27, (48.97, 25.47, 52.01, 40.45, 25.43, 66.65, 26.20, 61.99), 43.40),
        "nocalib": (113.20, 336.00, None, None),
        "12": (11.62, 20.23, (46.74, 25.48, 52.25, 39.56, 26.45, 62.89, 25.60, 55.54), 41.81),
        "13": (10.90, 18.69, (46.68, 25.42, 51.07, 41.50, 25.43, 63.55, 27.80, 56.15), 42.20),
    },
}
# dtype of the paper's rows: the Llama rows ran in float16, the SmolLM2 and
# TinyLlama rows (run_multi_arch_transfer.sh) in bfloat16.
PAPER_DTYPE = {
    "llama32_1b": "float16",
    "smollm2_17b": "bfloat16",
    "tinyllama_11b": "bfloat16",
}
ADCQUANT_RUN = re.compile(r"^(?P<key>.+)_floor_seed(?P<seed>\d+)(?P<suffix>.*)$")
FLATQUANT_RUN = re.compile(
    r"^(?P<key>.+)_flatquant_seed(?P<seed>\d+)(?P<adcon>_adcon)?(?P<suffix>.*)$"
)
# Relative difference above which two evaluations of the same transforms with
# the converter bypassed are reported as inconsistent.
CONSISTENCY_TOLERANCE = 0.005
JOB = re.compile(r"^(?P<row>adcquant|flatquant):(?P<key>[a-z0-9_]+):(?P<seed>\d+)$")
RUN = re.compile(r"^(?P<source>adcquant|flatquant|adcon):(?P<key>[a-z0-9_]+):(?P<seed>\d+)$")
# Rows of the table held by one run of each kind.
RUN_ROWS = {"adcquant": ("12", "13"), "flatquant": ("flatquant",), "adcon": ("nocalib",)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--adcquant-results-dir", type=Path, nargs="*", default=[],
                        help="results/ directories of run_table2_seeds.sh (floor)")
    parser.add_argument("--flatquant-results-dir", type=Path, nargs="*", default=[],
                        help="results/ directories of the FlatQuant runs")
    parser.add_argument("--run-suffix", default="",
                        help="Run-name suffix, e.g. _smoke for smoke runs")
    parser.add_argument("--expected-seeds", type=int, default=3,
                        help="Seeds per row the checks expect (default 3)")
    parser.add_argument("--markdown-output", type=Path, default=None)
    parser.add_argument("--latex-output", type=Path, default=None)
    parser.add_argument("--headline", default=None, metavar="ROW:KEY:SEED",
                        help="Print one line for a finished job instead of the report")
    parser.add_argument("--missing", default=None, metavar="RUN:KEY:SEED",
                        help="Exit 0 when the run's record is complete, else print what "
                             "is missing and exit 1; RUN is adcquant, flatquant or adcon")
    parser.add_argument("--no-downstream", action="store_true",
                        help="With --missing: the run was made without the downstream tasks")
    return parser.parse_args()


def load_records(directories: list[Path]) -> dict[str, dict]:
    """run_name -> its successful record (results and config)."""
    records = {}
    for directory in directories:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.json")):
            try:
                with path.open(encoding="utf-8") as handle:
                    data = json.load(handle)
            except json.JSONDecodeError:
                continue
            for record in data if isinstance(data, list) else [data]:
                if isinstance(record, dict) and record.get("status") == "success":
                    records[record.get("run_name")] = record
    return records


def gather(adcquant: dict[str, dict], flatquant: dict[str, dict],
           suffix: str) -> dict[str, dict[str, dict[int, dict]]]:
    """model key -> source -> seed -> record, for the runs with this suffix."""
    keys = {key for key, _ in MODELS}
    data: dict[str, dict[str, dict[int, dict]]] = {
        key: {source: {} for source, _ in SOURCES} for key in keys
    }
    for run_name, record in adcquant.items():
        match = ADCQUANT_RUN.match(run_name or "")
        if match and match["key"] in keys and match["suffix"] == suffix:
            data[match["key"]]["adcquant"][int(match["seed"])] = record
    for run_name, record in flatquant.items():
        match = FLATQUANT_RUN.match(run_name or "")
        if match and match["key"] in keys and match["suffix"] == suffix:
            source = "adcon" if match["adcon"] else "flatquant"
            data[match["key"]][source][int(match["seed"])] = record
    return data


def _number(value) -> float | None:
    """A finite number, or None for an absent, NaN or infinite value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def row_cells(record: dict, row: Row) -> list[float | None]:
    """Wiki, C4, the eight accuracies and their mean of one row of one run."""
    results = record.get("results") or {}
    if row.downstream_key is None:
        tasks: list[float | None] = [None] * len(TASKS)
    else:
        downstream = results.get(row.downstream_key) or {}
        tasks = [_number((downstream.get(task) or {}).get("accuracy_pct")) for task, _ in TASKS]
    return [
        _number(results.get(row.perplexity_key.format(ds="wikitext2"))),
        _number(results.get(row.perplexity_key.format(ds="c4"))),
        *tasks,
        avg(tasks),
    ]


def missing_numbers(data: dict[str, dict[str, dict[int, dict]]], source: str, key: str,
                    seed: int, downstream: bool = True) -> list[str] | None:
    """What the record of one run lacks; None when there is no record.

    A run is complete when its rows have both perplexities and, with
    downstream, every task accuracy. The converter-enabled evaluation must
    also hold the bypassed perplexities it is checked against.
    """
    record = data.get(key, {}).get(source, {}).get(seed)
    if record is None:
        return None
    missing = []
    for row_id in RUN_ROWS[source]:
        row = ROWS_BY_ID[row_id]
        cells = row_cells(record, row)
        missing += [f"{row.label}: {name} perplexity"
                    for name, value in zip(COLUMNS[:2], cells[:2]) if value is None]
        if downstream and row.downstream_key is not None:
            absent = [short for (_, short), value in zip(TASKS, cells[2:-1]) if value is None]
            if absent:
                missing.append(f"{row.label}: downstream {', '.join(absent)}")
    if source == "adcon":
        results = record.get("results") or {}
        missing += [f"bypassed {name} perplexity"
                    for dataset, name in (("wikitext2", "Wiki"), ("c4", "C4"))
                    if _number(results.get(f"ppl_bypass_{dataset}")) is None]
    return missing


def column_values(runs: dict[int, dict], row: Row) -> list[list[float]]:
    """Per column of COLUMNS, the values present over the seeds."""
    columns: list[list[float]] = [[] for _ in COLUMNS]
    for seed in sorted(runs):
        for index, value in enumerate(row_cells(runs[seed], row)):
            if value is not None:
                columns[index].append(value)
    return columns


def n_label(runs: dict[int, dict], row: Row, columns: list[list[float]]) -> str:
    """Number of seeds, with the columns that average over fewer of them."""
    total = len(runs)
    short = [f"{name}: {len(values)}"
             for name, values in zip(COLUMNS[:2], columns[:2]) if len(values) < total]
    if row.downstream_key is not None:
        fewest = min(len(values) for values in columns[2:])
        if fewest < total:
            short.append(f"downstream: {fewest}")
    return str(total) if not short else f"{total} ({', '.join(short)})"


def paper_cells(key: str, row_id: str) -> list[float | None]:
    wiki, c4, tasks, mean = PAPER_TABLE2[key][row_id]
    return [wiki, c4, *(tasks if tasks is not None else [None] * len(TASKS)), mean]


def fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def model_dtypes(sources: dict[str, dict[int, dict]]) -> list[str]:
    found = {
        (record.get("config") or {}).get("torch_dtype")
        for runs in sources.values() for record in runs.values()
    }
    return sorted(dtype for dtype in found if dtype)


def build_model_section(key: str, label: str, sources: dict[str, dict[int, dict]]) -> list[str]:
    dtypes = model_dtypes(sources)
    lines = [f"## {label}", ""]
    if not any(sources.values()):
        return lines + ["- no finished runs yet", ""]
    seeds_done = "; ".join(
        f"{title}: {', '.join(str(seed) for seed in sorted(sources[source])) or 'none'}"
        for source, title in SOURCES
    )
    lines += [f"dtype {', '.join(dtypes) or 'unknown'}. Finished seeds: {seeds_done}.", ""]

    header = "| Row | " + " | ".join(COLUMNS) + " | n |"
    rule = "| :-- | " + " | ".join("--:" for _ in COLUMNS) + " | --: |"
    lines += [
        "Mean ± sample std over the finished seeds:",
        "",
        header,
        rule,
        "| BF16 reference (paper, no seed) | "
        + " | ".join(fmt(value) for value in paper_cells(key, "bf16")) + " | 1 |",
    ]
    for row in ROWS:
        runs = sources[row.source]
        columns = column_values(runs, row)
        lines.append(f"| {row.label} | " + " | ".join(fmt_pm(values) for values in columns)
                     + f" | {n_label(runs, row, columns)} |")
    lines.append("")

    lines += [
        "Per seed, with the single run printed in the paper:",
        "",
        "| Row | Seed | " + " | ".join(COLUMNS) + " |",
        "| :-- | :-- | " + " | ".join("--:" for _ in COLUMNS) + " |",
    ]
    for row in ROWS:
        runs = sources[row.source]
        for seed in sorted(runs):
            lines.append(f"| {row.label} | {seed} | "
                         + " | ".join(fmt(value) for value in row_cells(runs[seed], row)) + " |")
        lines.append(f"| {row.label} | paper | "
                     + " | ".join(fmt(value) for value in paper_cells(key, row.id)) + " |")
    lines.append("")

    extra = build_gains(sources["adcquant"])
    if extra:
        lines += extra + [""]
    return lines


def build_gains(runs: dict[int, dict]) -> list[str]:
    """Stages 1-3 minus Stages 1-2, paired per seed."""
    pairs = [(row_cells(runs[seed], ROWS_BY_ID["12"]), row_cells(runs[seed], ROWS_BY_ID["13"]))
             for seed in sorted(runs)]
    lines = []
    for name, index in (("Wiki", 0), ("C4", 1)):
        complete = [(before[index], after[index]) for before, after in pairs
                    if before[index] is not None and after[index] is not None]
        if complete:
            deltas = [after - before for before, after in complete]
            relative = [100.0 * (after - before) / before for before, after in complete]
            lines.append(f"- Stage 3 on {name}: {fmt_pm(deltas, signed=True)} "
                         f"({fmt_pm(relative, signed=True)}%; n = {len(deltas)})")
    gains = [after[-1] - before[-1] for before, after in pairs
             if before[-1] is not None and after[-1] is not None]
    if gains:
        mean, half = confidence_interval(gains)
        interval = "" if half is None else f", 95% CI [{mean - half:+.2f}, {mean + half:+.2f}]"
        lines.append(f"- Stage 3 on the downstream mean: {fmt_pm(gains, signed=True)} points"
                     f"{interval} (n = {len(gains)})")
    return lines


def _relative_difference(first: float, second: float) -> float:
    return abs(first - second) / max(abs(first), abs(second), 1e-12)


def build_checks(data: dict[str, dict[str, dict[int, dict]]], expected_seeds: int) -> list[str]:
    checks = []
    for key, label in MODELS:
        sources = data[key]
        for source, title in SOURCES:
            runs = sources[source]
            if len(runs) < expected_seeds:
                done = ", ".join(str(seed) for seed in sorted(runs)) or "none"
                checks.append(f"- {label}, {title}: {len(runs)} of {expected_seeds} seeds "
                              f"finished ({done})")
            for seed in sorted(runs):
                where = f"{label}, {title}, seed {seed}"
                config = runs[seed].get("config") or {}
                if config.get("adc_midpoint"):
                    checks.append(f"- {where}: ran with the midpoint reading, not floor")
                if config.get("seed") is not None and config.get("seed") != seed:
                    checks.append(f"- {where}: the record holds --seed {config.get('seed')}")
                converter_free = source != "adcquant"
                if "fq_bypass_adc_floor" in config \
                        and bool(config["fq_bypass_adc_floor"]) != converter_free:
                    checks.append(
                        f"- {where}: FlatQuant was calibrated "
                        f"{'with' if converter_free else 'without'} the converter in the loss"
                    )
                if "adc_off_eval_only" in config \
                        and bool(config["adc_off_eval_only"]) != (source == "flatquant"):
                    checks.append(f"- {where}: the converter was "
                                  f"{'enabled' if source == 'flatquant' else 'bypassed'} "
                                  "in the evaluation")
        adapter_seeds = {
            seed: (record.get("config") or {}).get("lora_init_seed")
            for seed, record in sources["adcquant"].items()
        }
        reseeded = sorted(seed for seed, value in adapter_seeds.items() if value is not None)
        if reseeded and len(reseeded) < len(adapter_seeds):
            checks.append(f"- {label}, ADC-Quant: the adapter initialization follows the seed "
                          f"only for the seeds {', '.join(str(seed) for seed in reseeded)}")
        for seed in reseeded:
            if adapter_seeds[seed] != seed:
                checks.append(f"- {label}, ADC-Quant, seed {seed}: the adapters were "
                              f"initialized with --lora_init_seed {adapter_seeds[seed]}")
        dtypes = model_dtypes(sources)
        if len(dtypes) > 1:
            checks.append(f"- {label}: the runs use different dtypes ({', '.join(dtypes)})")
        elif dtypes and dtypes[0] != PAPER_DTYPE[key]:
            checks.append(f"- {label}: the runs use {dtypes[0]}, the paper's rows "
                          f"{PAPER_DTYPE[key]}")

        for row in ROWS:
            runs = sources[row.source]
            for seed in sorted(runs):
                cells = row_cells(runs[seed], row)
                if cells[0] is None or cells[1] is None:
                    checks.append(f"- {label}, {row.label}, seed {seed}: no perplexity for "
                                  + " and ".join(name for name, value
                                                 in zip(COLUMNS[:2], cells[:2]) if value is None))
                if row.downstream_key is not None and any(value is None for value in cells[2:-1]):
                    checks.append(f"- {label}, {row.label}, seed {seed}: no downstream results")

        # The converter-enabled evaluation also measures the bypassed
        # perplexity; it must reproduce the FlatQuant row of the same seed.
        for seed in sorted(set(sources["flatquant"]) & set(sources["adcon"])):
            bypassed = sources["flatquant"][seed].get("results") or {}
            enabled = sources["adcon"][seed].get("results") or {}
            for dataset, name in (("wikitext2", "Wiki"), ("c4", "C4")):
                first = bypassed.get(f"ppl_int4_ptq_{dataset}")
                second = enabled.get(f"ppl_bypass_{dataset}")
                converter_on = enabled.get(f"ppl_adc_{dataset}")
                if first is not None and second is not None \
                        and _relative_difference(first, second) > CONSISTENCY_TOLERANCE:
                    checks.append(f"- {label}, seed {seed}: two evaluations of the same "
                                  f"FlatQuant transforms without the converter disagree on "
                                  f"{name} ({first:.2f} and {second:.2f})")
                if second is not None and converter_on is not None \
                        and _relative_difference(second, converter_on) < 1e-9:
                    checks.append(f"- {label}, seed {seed}: the converter-enabled {name} "
                                  "perplexity equals the bypassed one, so the converter was "
                                  "not applied")

        for seed in sorted(sources["adcquant"]):
            before = row_cells(sources["adcquant"][seed], ROWS_BY_ID["12"])
            after = row_cells(sources["adcquant"][seed], ROWS_BY_ID["13"])
            worse = [name for index, name in ((0, "Wiki"), (1, "C4"))
                     if before[index] is not None and after[index] is not None
                     and after[index] > before[index]]
            if worse:
                checks.append(f"- {label}, seed {seed}: Stage 3 raised the "
                              f"{' and '.join(worse)} perplexity")
    return checks or ["- none"]


def adapter_seed_statement(data: dict[str, dict[str, dict[int, dict]]]) -> str:
    """Whether the adapter initialization follows the seed, from the records."""
    reseeded = {
        (record.get("config") or {}).get("lora_init_seed") is not None
        for key, _ in MODELS for record in data[key]["adcquant"].values()
    }
    if reseeded == {True}:
        return ("The adapters are initialized from the seed as well: the generator is "
                "reseeded right before they are created (--lora_init_seed).")
    if reseeded == {False}:
        return ("The adapter initialization is the same for every seed: the downstream pass "
                "before Stage 3 resets the generator to the fixed seed of "
                "lm-evaluation-harness, and these runs were made without --lora_init_seed.")
    if not reseeded:
        return ""
    return ("The adapter initialization follows the seed only in the runs made with "
            "--lora_init_seed; see the checks.")


def build_report(data: dict[str, dict[str, dict[int, dict]]], suffix: str = "",
                 expected_seeds: int = 3) -> str:
    lines = [
        "# Table 2 with seeds, floor reading",
        "",
        "Every seed trains each row from scratch. FlatQuant, no ADC: FlatQuant Stage A "
        "without the converter in the calibration loss, evaluated with the converter "
        "bypassed. ADC, no calib.: the same transforms with the converter enabled, "
        "perplexity only. ADC-Quant, Stages 1–2: FlatQuant Stage A and the converter-aware "
        "Stage B with the converter in the loss, converter on. ADC-Quant, Stages 1–3: the "
        "same after the Stage 3 residual (rank 4, all seven projections, CE + 0.5 KL, "
        "5 epochs). Every converter reads codes with the floor, q·Δ. The seed sets the "
        "initialization of the transforms and, with DATA_SEED=1, the residual's 256 "
        "calibration sequences. " + adapter_seed_statement(data),
        "",
        "Perplexity on WikiText-2 and C4, accuracy (%) from lm-evaluation-harness (MMLU "
        "5-shot, the rest 0-shot). std is the sample standard deviation.",
        "",
        "The rows marked paper are the single runs printed in Table 2. They were produced "
        "with older code and settings, so a seed is not expected to reproduce them exactly: "
        "the paper's FlatQuant rows of SmolLM2 and TinyLlama are ADC-Quant transforms with "
        "the converter bypassed, its ADC, no calib. rows come from earlier runs, and its "
        "Llama rows used a 4 × 1 residual microbatch with the teacher on the CPU.",
        "",
    ]
    if suffix == "_smoke":
        lines += ["**Smoke run:** truncated corpora, one epoch on two sequences and four "
                  "examples per task. The numbers only show that the pipeline runs; they are "
                  "not comparable with Table 2.", ""]
    for key, label in MODELS:
        lines += build_model_section(key, label, data[key])
    lines += ["## Checks", "", *build_checks(data, expected_seeds), ""]
    return "\n".join(lines)


def latex_number(values: list[float], bold: bool = False) -> str:
    if not values:
        return "---"
    mean, std = mean_std(values)
    cell = f"{mean:.2f}" if std is None else f"\\pmcell{{{mean:.2f}}}{{{std:.2f}}}"
    return f"\\textbf{{{cell}}}" if bold else cell


def _latex_row(label: str, cells: list[str], comment: str = "") -> str:
    row = " & ".join([f"{label:<{LATEX_LABEL_WIDTH}}", *cells]) + r" \\"
    return f"{row}  % {comment}" if comment else row


def best_converter_rows(columns: dict[str, list[list[float]]]) -> dict[int, str]:
    """Column index -> id of the converter-enabled row with the best mean."""
    best = {}
    for index, lower_is_better in ((0, True), (1, True), (len(COLUMNS) - 1, False)):
        means = {row_id: mean_std(columns[row_id][index])[0]
                 for row_id in CONVERTER_ROWS if columns[row_id][index]}
        if len(means) < 2:
            continue
        ordered = sorted(means.items(), key=lambda item: item[1], reverse=not lower_is_better)
        if ordered[0][1] != ordered[1][1]:
            best[index] = ordered[0][0]
    return best


def build_latex(data: dict[str, dict[str, dict[int, dict]]]) -> str:
    """Rows of Table 2, floor reading, mean ± std over the finished seeds."""
    lines = [
        "% Table 2 rows, floor reading, mean ± sample std over seeds; the BF16 row has no "
        "seed and is copied from the paper.",
        r"% \newcommand{\pmcell}[2]{#1\,{\scriptsize$\pm$#2}}",
    ]
    for position, (key, label) in enumerate(MODELS):
        sources = data[key]
        if position:
            lines.append(r"\midrule")
        lines.append(f"\\multicolumn{{12}}{{@{{}}l}}{{\\emph{{{label}}}}}\\\\")
        lines.append(_latex_row("BF16 reference",
                                [f"{value:.2f}" for value in paper_cells(key, "bf16")]))
        columns = {row.id: column_values(sources[row.source], row) for row in ROWS}
        best = best_converter_rows(columns)
        for row in ROWS:
            if row.id == "nocalib":
                lines.append(r"\addlinespace[3pt]")
            cells = [latex_number(values, bold=(best.get(index) == row.id))
                     for index, values in enumerate(columns[row.id])]
            lines.append(_latex_row(
                row.latex, cells,
                f"n = {n_label(sources[row.source], row, columns[row.id])}",
            ))
    return "\n".join(lines) + "\n"


def build_headline(data: dict[str, dict[str, dict[int, dict]]], job: str) -> str | None:
    """One line with the numbers of a finished job, None when it is not there."""
    match = JOB.match(job)
    if not match or match["key"] not in data:
        return None
    sources, seed = data[match["key"]], int(match["seed"])

    def part(row_id: str) -> str | None:
        row = ROWS_BY_ID[row_id]
        record = sources[row.source].get(seed)
        if record is None:
            return None
        cells = row_cells(record, row)
        text = f"{row.label} Wiki {fmt(cells[0])} C4 {fmt(cells[1])}"
        if row.downstream_key is not None:
            text += f" Avg {fmt(cells[-1])}"
        return text

    row_ids = ("12", "13") if match["row"] == "adcquant" else ("flatquant", "nocalib")
    parts = [part(row_id) for row_id in row_ids]
    if parts[0] is None:
        return None
    return f"{match['key']} seed {seed}: " + " | ".join(text for text in parts if text)


def main() -> None:
    args = parse_args()
    data = gather(
        load_records(args.adcquant_results_dir),
        load_records(args.flatquant_results_dir),
        args.run_suffix,
    )
    if args.missing is not None:
        match = RUN.match(args.missing)
        if not match:
            raise SystemExit("--missing expects adcquant|flatquant|adcon:<key>:<seed>, "
                             f"got '{args.missing}'")
        missing = missing_numbers(data, match["source"], match["key"], int(match["seed"]),
                                  downstream=not args.no_downstream)
        if missing is None:
            print("no result record")
            raise SystemExit(1)
        if missing:
            print("; ".join(missing))
            raise SystemExit(1)
        return
    if args.headline is not None:
        line = build_headline(data, args.headline)
        if line is None:
            raise SystemExit(1)
        print(line)
        return
    report = build_report(data, args.run_suffix, args.expected_seeds)
    if args.markdown_output is not None:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(report, encoding="utf-8")
    if args.latex_output is not None:
        args.latex_output.parent.mkdir(parents=True, exist_ok=True)
        args.latex_output.write_text(build_latex(data), encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
