#!/usr/bin/env python3
"""Table 2 rows of one (model, seed) run of run_table2_two_gpu.sh.

The run leaves up to three records in the results directory:

  <key>_<convention>_seed<seed>            Stage B, Stage 3 and the Stages 1-3
                                           evaluation (perplexity before and
                                           after the residual, downstream after)
  <key>_<convention>_seed<seed>_stages12   the Stages 1-2 backbone evaluated on
                                           the saved transforms (perplexity and
                                           downstream), run on the other GPU
  <key>_bf16                               the BF16 reference

This script combines them into the three rows of Table 2 (BF16 reference,
ADC-Quant Stages 1-2, ADC-Quant Stages 1-3): WikiText-2 and C4 perplexity
and the eight downstream accuracies. The Stages 1-2 perplexity is measured
twice, by the main run before Stage 3 and by the Stages 1-2 evaluation on
the reloaded transforms; the report shows both and flags a difference.
Unfinished parts are shown as "—".

--latex-output writes the rows in the format of Table 2; --headline prints
one line with the perplexities and downstream means and nothing else.
"""

import argparse
from pathlib import Path

try:
    from ADC.llama.summarize_stage3_ablation import (
        CONSISTENCY_TOLERANCE,
        TASKS,
        downstream_values,
        load_results,
    )
    from ADC.llama.summarize_stage3_seeds import avg, fmt
except ImportError:  # run as a script from ADC/llama
    from summarize_stage3_ablation import (
        CONSISTENCY_TOLERANCE,
        TASKS,
        downstream_values,
        load_results,
    )
    from summarize_stage3_seeds import avg, fmt

CONVENTIONS = {
    "midpoint": "midpoint reading, (q + 0.5)·Δ",
    "floor": "floor reading, q·Δ",
}
COLUMNS = ["Wiki", "C4", *[short for _, short in TASKS], "Avg"]
ROW_LABELS = (
    ("bf16", "BF16 reference", "BF16 reference"),
    ("stages12", "ADC-Quant, Stages 1–2", "ADC-Quant, Stages 1--2"),
    ("stages13", "ADC-Quant, Stages 1–3", "ADC-Quant, Stages 1--3"),
)
LATEX_LABEL_WIDTH = 26


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results-dir", type=Path, nargs="+", required=True,
                        help="Directories with the per-run JSON files")
    parser.add_argument("--model", required=True, help="Model key, e.g. llama32_3b")
    parser.add_argument("--model-label", default=None,
                        help="Model name for the report (default: the key)")
    parser.add_argument("--convention", choices=sorted(CONVENTIONS), default="midpoint")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-suffix", default="",
                        help="Run-name suffix, e.g. _smoke for smoke runs")
    parser.add_argument("--markdown-output", type=Path, default=None)
    parser.add_argument("--latex-output", type=Path, default=None)
    parser.add_argument("--headline", action="store_true",
                        help="Print one line with the final numbers and exit")
    return parser.parse_args()


def run_names(model: str, convention: str, seed: int, suffix: str) -> dict[str, str]:
    main = f"{model}_{convention}_seed{seed}{suffix}"
    return {"main": main, "stages12": f"{main}_stages12", "bf16": f"{model}_bf16{suffix}"}


def _row(wiki: float | None, c4: float | None, tasks: list[float | None] | None) -> dict:
    tasks = tasks or [None] * len(TASKS)
    return {"wiki": wiki, "c4": c4, "tasks": tasks, "avg": avg(tasks)}


def build_rows(runs: dict[str, dict], names: dict[str, str]) -> dict[str, dict]:
    """The three Table 2 rows; missing records give empty cells."""
    main = runs.get(names["main"]) or {}
    stages12 = runs.get(names["stages12"]) or {}
    bf16 = runs.get(names["bf16"]) or {}

    # Stages 1-2 perplexity: the main run's measurement before Stage 3, else
    # the Stages 1-2 evaluation. Downstream: the Stages 1-2 evaluation, else
    # the main run when it measured the tasks before Stage 3 itself.
    def stages12_ppl(dataset: str) -> float | None:
        value = main.get(f"ppl_adc_prelora_{dataset}")
        return value if value is not None else stages12.get(f"ppl_adc_{dataset}")

    stages12_tasks = (downstream_values(stages12, "downstream_adc_ptq")
                      or downstream_values(main, "downstream_adc_ptq"))
    # A record of a run without the residual stores its only evaluation under
    # ppl_adc_*; only a record with pre-Stage 3 perplexity has a Stages 1-3 row.
    has_stage3 = any(main.get(f"ppl_adc_prelora_{dataset}") is not None
                     for dataset in ("wikitext2", "c4"))
    return {
        "bf16": _row(bf16.get("ppl_bf16_wikitext2"), bf16.get("ppl_bf16_c4"),
                     downstream_values(bf16, "downstream_bf16")),
        "stages12": _row(stages12_ppl("wikitext2"), stages12_ppl("c4"), stages12_tasks),
        "stages13": _row(
            main.get("ppl_adc_wikitext2") if has_stage3 else None,
            main.get("ppl_adc_c4") if has_stage3 else None,
            downstream_values(main, "downstream_adc_lora") if has_stage3 else None,
        ),
    }


def row_cells(row: dict) -> list[float | None]:
    return [row["wiki"], row["c4"], *row["tasks"], row["avg"]]


def stages12_pairs(runs: dict[str, dict], names: dict[str, str]) -> list[tuple]:
    """(corpus, before Stage 3 in the main run, on the reloaded transforms)."""
    main = runs.get(names["main"]) or {}
    stages12 = runs.get(names["stages12"]) or {}
    return [
        (label, main.get(f"ppl_adc_prelora_{dataset}"), stages12.get(f"ppl_adc_{dataset}"))
        for dataset, label in (("wikitext2", "Wiki"), ("c4", "C4"))
    ]


def build_gains(rows: dict[str, dict]) -> list[str]:
    before, after = rows["stages12"], rows["stages13"]
    lines = []
    for name, field in (("Wiki", "wiki"), ("C4", "c4")):
        if before[field] is not None and after[field] is not None:
            delta = after[field] - before[field]
            lines.append(f"- Stage 3 on {name}: {delta:+.2f} "
                         f"({100.0 * delta / before[field]:+.2f}%)")
    if before["avg"] is not None and after["avg"] is not None:
        lines.append(f"- Stage 3 on the downstream mean: "
                     f"{after['avg'] - before['avg']:+.2f} points")
    if rows["bf16"]["avg"] is not None and after["avg"] is not None:
        lines.append(f"- Stages 1–3 against BF16 on the downstream mean: "
                     f"{after['avg'] - rows['bf16']['avg']:+.2f} points")
    return lines


def build_checks(runs: dict[str, dict], names: dict[str, str], rows: dict[str, dict]) -> list[str]:
    checks = []
    if names["main"] not in runs:
        checks.append("- the main run has not finished: no Stages 1–3 row")
    if names["stages12"] not in runs and all(v is None for v in rows["stages12"]["tasks"]):
        checks.append("- the Stages 1–2 evaluation has not finished: no Stages 1–2 downstream")
    if names["bf16"] not in runs:
        checks.append("- the BF16 reference has not finished")
    for key, label, _ in ROW_LABELS:
        row = rows[key]
        record = {"bf16": "bf16", "stages12": "stages12", "stages13": "main"}[key]
        if names[record] not in runs:
            continue
        if row["wiki"] is None or row["c4"] is None:
            checks.append(f"- {label}: no perplexity")
        if any(value is None for value in row["tasks"]):
            checks.append(f"- {label}: no downstream results")
    for corpus, in_main, reloaded in stages12_pairs(runs, names):
        if in_main is None or reloaded is None:
            continue
        if abs(in_main - reloaded) > CONSISTENCY_TOLERANCE * in_main:
            checks.append(
                f"- Stages 1–2 {corpus} perplexity differs between the main run "
                f"({in_main:.2f}) and the evaluation of the saved transforms ({reloaded:.2f})"
            )
    worse = [name for name, field in (("Wiki", "wiki"), ("C4", "c4"))
             if rows["stages12"][field] is not None and rows["stages13"][field] is not None
             and rows["stages13"][field] > rows["stages12"][field]]
    if worse:
        checks.append(f"- Stage 3 raised the {' and '.join(worse)} perplexity")
    return checks or ["- none"]


def build_report(runs: dict[str, dict], model: str, label: str, convention: str,
                 seed: int, suffix: str = "") -> str:
    names = run_names(model, convention, seed, suffix)
    rows = build_rows(runs, names)
    lines = [
        f"# Table 2 on two GPUs: {label}",
        "",
        f"ADC-Quant trained from scratch with the Table 2 protocol, {CONVENTIONS[convention]}, "
        f"seed {seed}: FlatQuant Stage A (two parts, one per GPU, merged), the converter-aware "
        "Stage B, ADC scale calibration, then the Stage 3 residual (rank 4, all seven "
        "projections, CE + 0.5 KL, 5 epochs). Perplexity on WikiText-2 and C4 with the "
        "converter on, accuracy (%) from lm-evaluation-harness (MMLU 5-shot, the rest 0-shot). "
        "One seed, so no standard deviation.",
        "",
    ]
    if suffix == "_smoke":
        lines += ["**Smoke run:** truncated corpora, one epoch on four sequences and four "
                  "examples per task. The numbers only show that the pipeline runs.", ""]
    lines += [
        "| Row | " + " | ".join(COLUMNS) + " |",
        "| :-- | " + " | ".join("--:" for _ in COLUMNS) + " |",
    ]
    for key, row_label, _ in ROW_LABELS:
        lines.append("| " + " | ".join([row_label, *[fmt(v) for v in row_cells(rows[key])]]) + " |")
    lines.append("")
    extra = build_gains(rows)
    pairs = [(corpus, a, b) for corpus, a, b in stages12_pairs(runs, names)
             if a is not None and b is not None]
    if pairs:
        extra.append(
            "- Stages 1–2 perplexity, main run before Stage 3 / saved transforms reloaded: "
            + "; ".join(f"{corpus} {a:.2f} / {b:.2f}" for corpus, a, b in pairs)
        )
    if extra:
        lines += extra + [""]
    lines += ["## Checks", "", *build_checks(runs, names, rows), ""]
    return "\n".join(lines)


def build_headline(runs: dict[str, dict], model: str, convention: str, seed: int,
                   suffix: str = "") -> str:
    names = run_names(model, convention, seed, suffix)
    rows = build_rows(runs, names)

    def part(label: str, row: dict) -> str:
        mean = "—" if row["avg"] is None else f"{row['avg']:.2f}%"
        return f"{label} Wiki {fmt(row['wiki'])} C4 {fmt(row['c4'])} Avg {mean}"

    return (f"{names['main']}: {part('BF16', rows['bf16'])} | "
            f"{part('Stages 1-2', rows['stages12'])} | {part('Stages 1-3', rows['stages13'])}")


def build_latex(runs: dict[str, dict], model: str, label: str, convention: str,
                seed: int, suffix: str = "") -> str:
    """The model's rows in the format of Table 2; bold on the better converter row."""
    rows = build_rows(runs, run_names(model, convention, seed, suffix))
    cells = {key: row_cells(rows[key]) for key, _, _ in ROW_LABELS}

    def best(index: int, lower_is_better: bool) -> str | None:
        first, second = cells["stages12"][index], cells["stages13"][index]
        if first is None or second is None or first == second:
            return None
        return "stages13" if (second < first) == lower_is_better else "stages12"

    bold = {0: best(0, True), 1: best(1, True), len(COLUMNS) - 1: best(len(COLUMNS) - 1, False)}

    def latex_row(key: str, latex_label: str) -> str:
        formatted = []
        for index, value in enumerate(cells[key]):
            if value is None:
                formatted.append("---")
            elif bold.get(index) == key:
                formatted.append(f"\\textbf{{{value:.2f}}}")
            else:
                formatted.append(f"{value:.2f}")
        return " & ".join([f"{latex_label:<{LATEX_LABEL_WIDTH}}", *formatted]) + r" \\"

    lines = [
        f"% Table 2 rows of {label}, {convention} reading, seed {seed} (one seed, no std).",
        f"\\multicolumn{{12}}{{@{{}}l}}{{\\emph{{{label}}}}}\\\\",
        latex_row("bf16", "BF16 reference"),
        r"\addlinespace[3pt]",
        latex_row("stages12", "ADC-Quant, Stages 1--2"),
        latex_row("stages13", "ADC-Quant, Stages 1--3"),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    runs = load_results(args.results_dir)
    label = args.model_label or args.model
    if args.headline:
        print(build_headline(runs, args.model, args.convention, args.seed, args.run_suffix))
        return
    report = build_report(runs, args.model, label, args.convention, args.seed, args.run_suffix)
    if args.markdown_output is not None:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(report, encoding="utf-8")
    if args.latex_output is not None:
        args.latex_output.parent.mkdir(parents=True, exist_ok=True)
        args.latex_output.write_text(
            build_latex(runs, args.model, label, args.convention, args.seed, args.run_suffix),
            encoding="utf-8",
        )
    print(report, end="")


if __name__ == "__main__":
    main()
