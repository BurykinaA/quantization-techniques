"""The paper's Table 2 (floor reading) with seeds: the summary, the launcher's
dry run, and the launcher executed with a stand-in for the training runner."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from ADC.llama import summarize_stage3_ablation as ablation
from ADC.llama import summarize_table2_floor_seeds as floor
from ADC.llama import summarize_table2_seeds as table2
from ADC.llama.runs import llama_smooth_quant_adc_ptq as runner

REPO_ROOT = Path(__file__).resolve().parents[3]
LAUNCHER = REPO_ROOT / "ADC" / "llama" / "run_table2_floor_seeds.sh"
SEEDS_SCRIPT = REPO_ROOT / "ADC" / "llama" / "run_table2_seeds.sh"
FAKE_RUNNER = Path(__file__).resolve().parent / "fake_table2_runner.py"
TASK_NAMES = [task for task, _ in floor.TASKS]
RUNNER = "ADC.llama.runs.llama_smooth_quant_adc_ptq"
KEYS = ("llama32_1b", "smollm2_17b", "tinyllama_11b")
PAPER_DTYPE = {"llama32_1b": "float16", "smollm2_17b": "bfloat16", "tinyllama_11b": "bfloat16"}


def _downstream(base: float) -> dict:
    return {task: {"accuracy_pct": base + index} for index, task in enumerate(TASK_NAMES)}


def _adcquant(key: str, seed: int, pre_wiki: float = 26.0, post_wiki: float = 14.0,
              dtype: str = "float16", suffix: str = "", **config) -> tuple[str, dict]:
    name = f"{key}_floor_seed{seed}{suffix}"
    return name, {
        "run_name": name,
        "status": "success",
        "config": {"torch_dtype": dtype, "adc_midpoint": False, "seed": seed,
                   "fq_bypass_adc_floor": False, "adc_off_eval_only": False,
                   "lora_init_seed": seed, **config},
        "results": {
            "ppl_adc_prelora_wikitext2": pre_wiki,
            "ppl_adc_prelora_c4": pre_wiki + 20.0,
            "ppl_adc_wikitext2": post_wiki,
            "ppl_adc_c4": post_wiki + 9.0,
            "downstream_adc_ptq": _downstream(40.0),
            "downstream_adc_lora": _downstream(46.0),
        },
    }


def _flatquant(key: str, seed: int, wiki: float = 13.5, dtype: str = "float16",
               suffix: str = "", **config) -> tuple[str, dict]:
    name = f"{key}_flatquant_seed{seed}{suffix}"
    return name, {
        "run_name": name,
        "status": "success",
        "config": {"torch_dtype": dtype, "adc_midpoint": False, "seed": seed,
                   "fq_bypass_adc_floor": True, "adc_off_eval_only": True, **config},
        "results": {
            "ppl_int4_ptq_wikitext2": wiki,
            "ppl_int4_ptq_c4": wiki + 9.0,
            "downstream_int4_ptq": _downstream(47.0),
        },
    }


def _adcon(key: str, seed: int, adc_wiki: float = 2400.0, bypass_wiki: float = 13.5,
           dtype: str = "float16", suffix: str = "", **config) -> tuple[str, dict]:
    name = f"{key}_flatquant_seed{seed}_adcon{suffix}"
    return name, {
        "run_name": name,
        "status": "success",
        "config": {"torch_dtype": dtype, "adc_midpoint": False, "seed": seed,
                   "fq_bypass_adc_floor": True, "adc_off_eval_only": False, **config},
        "results": {
            "ppl_adc_wikitext2": adc_wiki,
            "ppl_adc_c4": adc_wiki + 200.0,
            "ppl_bypass_wikitext2": bypass_wiki,
            "ppl_bypass_c4": bypass_wiki + 9.0,
        },
    }


def _data(adcquant=(), flatquant=(), suffix: str = "") -> dict:
    return floor.gather(dict(adcquant), dict(flatquant), suffix)


def _complete(key: str = "llama32_1b", dtype: str = "float16") -> dict:
    """Three finished seeds of every row of one model."""
    return _data(
        adcquant=[_adcquant(key, seed, 26.0 + index, 14.0 + index, dtype)
                  for index, seed in enumerate((42, 43, 44))],
        flatquant=[
            run
            for index, seed in enumerate((42, 43, 44))
            for run in (_flatquant(key, seed, 13.5 + index, dtype),
                        _adcon(key, seed, 2400.0 + 100.0 * index, 13.5 + index, dtype))
        ],
    )


# ---------------------------------------------------------------------------
# Summary


def test_paper_rows_agree_with_the_constants_of_the_other_summaries() -> None:
    for key, _ in floor.MODELS:
        paper = floor.PAPER_TABLE2[key]
        assert paper["bf16"] == table2.TABLE2_REFERENCE[key]["BF16 reference"]
        assert paper["flatquant"] == table2.TABLE2_REFERENCE[key]["FlatQuant, no ADC"]
        assert paper["nocalib"][:2] == table2.TABLE2_NO_CALIB[key]
        assert paper["nocalib"][2:] == (None, None)
        stages = ablation.TABLE2_STAGES12[key]
        assert (paper["12"][0], paper["13"][0]) == stages["wikitext2"]
        assert (paper["12"][1], paper["13"][1]) == stages["c4"]
        assert paper["12"][2] == ablation.TABLE2_DOWNSTREAM[key]["Stages 1–2, Table 2"]
        assert paper["13"][2] == ablation.TABLE2_DOWNSTREAM[key]["Stages 1–3, Table 2"]
        for row_id in ("bf16", "flatquant", "12", "13"):
            # Avg is the paper's value; it is the mean of the printed accuracies up to rounding.
            assert paper[row_id][3] == pytest.approx(sum(paper[row_id][2]) / 8, abs=0.011)
        assert floor.PAPER_DTYPE[key] == PAPER_DTYPE[key]


def test_gather_separates_rows_seeds_and_suffixes() -> None:
    data = _data(
        adcquant=[
            _adcquant("llama32_1b", 42),
            _adcquant("llama32_1b", 43, suffix="_smoke"),
            ("llama32_1b_floor_seed42_noadc", {"run_name": "llama32_1b_floor_seed42_noadc",
                                              "status": "success", "results": {}}),
            ("llama32_1b_midpoint_seed42", {"run_name": "llama32_1b_midpoint_seed42",
                                            "status": "success", "results": {}}),
            _adcquant("smollm2_17b", 44, dtype="bfloat16"),
        ],
        flatquant=[
            _flatquant("llama32_1b", 42),
            _adcon("llama32_1b", 42),
            _flatquant("tinyllama_11b", 43, dtype="bfloat16", suffix="_smoke"),
        ],
    )
    assert sorted(data["llama32_1b"]["adcquant"]) == [42]
    assert sorted(data["smollm2_17b"]["adcquant"]) == [44]
    assert sorted(data["llama32_1b"]["flatquant"]) == [42]
    assert sorted(data["llama32_1b"]["adcon"]) == [42]
    assert data["tinyllama_11b"] == {"flatquant": {}, "adcon": {}, "adcquant": {}}

    smoke = _data(
        adcquant=[_adcquant("llama32_1b", 42), _adcquant("llama32_1b", 43, suffix="_smoke")],
        flatquant=[_adcon("tinyllama_11b", 43, dtype="bfloat16", suffix="_smoke")],
        suffix="_smoke",
    )
    assert sorted(smoke["llama32_1b"]["adcquant"]) == [43]
    assert sorted(smoke["tinyllama_11b"]["adcon"]) == [43]


def test_every_row_reads_its_own_keys() -> None:
    _, adcquant = _adcquant("llama32_1b", 42, pre_wiki=26.0, post_wiki=14.0)
    _, flatquant = _flatquant("llama32_1b", 42, wiki=13.5)
    _, adcon = _adcon("llama32_1b", 42, adc_wiki=2400.0)
    rows = floor.ROWS_BY_ID

    stages12 = floor.row_cells(adcquant, rows["12"])
    assert stages12[:2] == [26.0, 46.0]
    assert stages12[2:-1] == [40.0 + index for index in range(8)]
    assert stages12[-1] == pytest.approx(43.5)

    stages13 = floor.row_cells(adcquant, rows["13"])
    assert stages13[:2] == [14.0, 23.0]
    assert stages13[-1] == pytest.approx(49.5)

    digital = floor.row_cells(flatquant, rows["flatquant"])
    assert digital[:2] == [13.5, 22.5]
    assert digital[-1] == pytest.approx(50.5)

    # The collapsed row has perplexity only, read with the converter enabled.
    collapsed = floor.row_cells(adcon, rows["nocalib"])
    assert collapsed[:2] == [2400.0, 2600.0]
    assert collapsed[2:] == [None] * 9


def test_a_number_that_is_not_finite_counts_as_absent() -> None:
    _, record = _adcon("llama32_1b", 42)
    record["results"]["ppl_adc_wikitext2"] = float("nan")
    record["results"]["ppl_adc_c4"] = float("inf")
    assert floor.row_cells(record, floor.ROWS_BY_ID["nocalib"])[:2] == [None, None]


def test_report_gives_mean_std_per_row_next_to_the_paper_rows() -> None:
    report = floor.build_report(_complete())
    section = report.split("## Llama-3.2-1B")[1].split("## SmolLM2-1.7B")[0]

    assert "dtype float16." in section
    assert "| BF16 reference (paper, no seed) | 8.68 | 13.13 |" in section
    assert "| FlatQuant, no ADC | 14.50 ± 1.00 | 23.50 ± 1.00 |" in section
    assert "| ADC, no calib. | 2500.00 ± 100.00 | 2700.00 ± 100.00 | — |" in section
    assert "| ADC-Quant, Stages 1–2 | 27.00 ± 1.00 | 47.00 ± 1.00 |" in section
    assert "| ADC-Quant, Stages 1–3 | 15.00 ± 1.00 | 24.00 ± 1.00 |" in section
    # Per seed and the single run of the paper.
    assert "| ADC-Quant, Stages 1–2 | 43 | 27.00 | 47.00 |" in section
    assert "| ADC-Quant, Stages 1–2 | paper | 26.66 | 45.62 |" in section
    assert "| FlatQuant, no ADC | paper | 14.13 | 22.83 |" in section
    assert "| ADC, no calib. | paper | 2402.19 | 2614.93 | — |" in section
    assert "- Stage 3 on Wiki: -12.00 ± 0.00" in section
    assert "- Stage 3 on the downstream mean: +6.00 ± 0.00 points" in section
    # The other models have nothing yet.
    assert "## SmolLM2-1.7B\n\n- no finished runs yet" in report


def test_report_states_whether_the_adapters_follow_the_seed() -> None:
    reseeded = floor.build_report(_complete())
    assert "The adapters are initialized from the seed as well" in reseeded

    plain = _data(adcquant=[_adcquant("llama32_1b", seed, lora_init_seed=None)
                            for seed in (42, 43)])
    assert "The adapter initialization is the same for every seed" in floor.build_report(plain)
    assert "follows the seed only" not in "\n".join(floor.build_checks(plain, 2))

    mixed = _data(adcquant=[_adcquant("llama32_1b", 42, lora_init_seed=None),
                            _adcquant("llama32_1b", 43),
                            _adcquant("llama32_1b", 44, lora_init_seed=7)])
    assert "follows the seed only in the runs made with" in floor.build_report(mixed)
    checks = "\n".join(floor.build_checks(mixed, 3))
    assert ("- Llama-3.2-1B, ADC-Quant: the adapter initialization follows the seed only "
            "for the seeds 43, 44") in checks
    assert ("- Llama-3.2-1B, ADC-Quant, seed 44: the adapters were initialized with "
            "--lora_init_seed 7") in checks


def test_complete_consistent_runs_pass_every_check() -> None:
    data = _complete()
    checks = floor.build_checks(data, expected_seeds=3)
    llama = [line for line in checks if "Llama-3.2-1B" in line]
    assert llama == []


def test_checks_flag_missing_seeds_and_missing_numbers() -> None:
    name, broken = _adcquant("llama32_1b", 43)
    del broken["results"]["ppl_adc_c4"]
    broken["results"]["downstream_adc_lora"] = {}
    data = _data(
        adcquant=[_adcquant("llama32_1b", 42), (name, broken)],
        flatquant=[_flatquant("llama32_1b", 42), _adcon("llama32_1b", 42)],
    )
    checks = "\n".join(floor.build_checks(data, expected_seeds=3))
    assert "- Llama-3.2-1B, ADC-Quant: 2 of 3 seeds finished (42, 43)" in checks
    assert "- Llama-3.2-1B, FlatQuant, no ADC: 1 of 3 seeds finished (42)" in checks
    assert "- Llama-3.2-1B, ADC, no calib.: 1 of 3 seeds finished (42)" in checks
    assert "- Llama-3.2-1B, ADC-Quant, Stages 1–3, seed 43: no perplexity for C4" in checks
    assert "- Llama-3.2-1B, ADC-Quant, Stages 1–3, seed 43: no downstream results" in checks
    assert "Stages 1–2, seed 43" not in checks
    assert "- SmolLM2-1.7B, ADC-Quant: 0 of 3 seeds finished (none)" in checks


def test_missing_numbers_say_what_a_record_lacks() -> None:
    name, broken = _adcquant("llama32_1b", 43)
    del broken["results"]["ppl_adc_c4"]
    broken["results"]["ppl_adc_prelora_wikitext2"] = float("nan")
    del broken["results"]["downstream_adc_lora"]["mmlu"]
    del broken["results"]["downstream_adc_lora"]["boolq"]
    adcon_name, adcon = _adcon("llama32_1b", 43)
    del adcon["results"]["ppl_bypass_c4"]
    data = _data(
        adcquant=[_adcquant("llama32_1b", 42), (name, broken)],
        flatquant=[_flatquant("llama32_1b", 42), _adcon("llama32_1b", 42),
                   (adcon_name, adcon)],
    )
    assert floor.missing_numbers(data, "adcquant", "llama32_1b", 42) == []
    assert floor.missing_numbers(data, "flatquant", "llama32_1b", 42) == []
    assert floor.missing_numbers(data, "adcon", "llama32_1b", 42) == []
    assert floor.missing_numbers(data, "adcquant", "llama32_1b", 43) == [
        "ADC-Quant, Stages 1–2: Wiki perplexity",
        "ADC-Quant, Stages 1–3: C4 perplexity",
        "ADC-Quant, Stages 1–3: downstream MMLU, BoolQ",
    ]
    # A run made without the downstream tasks is complete without them.
    assert floor.missing_numbers(data, "adcquant", "llama32_1b", 43, downstream=False) == [
        "ADC-Quant, Stages 1–2: Wiki perplexity",
        "ADC-Quant, Stages 1–3: C4 perplexity",
    ]
    assert floor.missing_numbers(data, "adcon", "llama32_1b", 43) == ["bypassed C4 perplexity"]
    # No record at all.
    assert floor.missing_numbers(data, "flatquant", "llama32_1b", 43) is None
    assert floor.missing_numbers(data, "adcquant", "smollm2_17b", 42) is None


def test_n_names_the_cells_that_average_fewer_seeds() -> None:
    data = _complete()
    record = data["llama32_1b"]["adcquant"][43]
    del record["results"]["ppl_adc_c4"]
    del record["results"]["downstream_adc_lora"]["piqa"]

    report = floor.build_report(data)
    stages13 = next(line for line in report.splitlines()
                    if line.startswith("| ADC-Quant, Stages 1–3 | ") and "±" in line)
    assert stages13.endswith("| 3 (C4: 2, downstream: 2) |")
    stages12 = next(line for line in report.splitlines()
                    if line.startswith("| ADC-Quant, Stages 1–2 | ") and "±" in line)
    assert stages12.endswith("| 3 |")

    latex = floor.build_latex(data)
    row = next(line for line in latex.splitlines() if line.startswith("ADC-Quant, Stages 1--3"))
    assert row.endswith("% n = 3 (C4: 2, downstream: 2)")


def test_checks_flag_a_midpoint_run_a_wrong_dtype_and_a_wrong_protocol() -> None:
    wrong_seed = _adcquant("llama32_1b", 44, fq_bypass_adc_floor=True)
    wrong_seed[1]["config"]["seed"] = 7
    data = _data(
        adcquant=[
            _adcquant("llama32_1b", 42, adc_midpoint=True),
            _adcquant("llama32_1b", 43, dtype="bfloat16"),
            wrong_seed,
            _adcquant("smollm2_17b", 42, dtype="float16"),
        ],
        flatquant=[
            _flatquant("llama32_1b", 42, fq_bypass_adc_floor=False),
            _flatquant("llama32_1b", 43, adc_off_eval_only=False),
            _adcon("llama32_1b", 42, adc_off_eval_only=True),
        ],
    )
    checks = "\n".join(floor.build_checks(data, expected_seeds=3))
    assert "- Llama-3.2-1B, ADC-Quant, seed 42: ran with the midpoint reading, not floor" in checks
    assert "- Llama-3.2-1B: the runs use different dtypes (bfloat16, float16)" in checks
    assert "- Llama-3.2-1B, ADC-Quant, seed 44: the record holds --seed 7" in checks
    assert ("- Llama-3.2-1B, ADC-Quant, seed 44: FlatQuant was calibrated without the "
            "converter in the loss") in checks
    assert ("- Llama-3.2-1B, FlatQuant, no ADC, seed 42: FlatQuant was calibrated with the "
            "converter in the loss") in checks
    assert ("- Llama-3.2-1B, FlatQuant, no ADC, seed 43: the converter was enabled in the "
            "evaluation") in checks
    assert ("- Llama-3.2-1B, ADC, no calib., seed 42: the converter was bypassed in the "
            "evaluation") in checks
    assert "- SmolLM2-1.7B: the runs use float16, the paper's rows bfloat16" in checks


def test_checks_compare_the_two_bypassed_evaluations_and_the_converter() -> None:
    data = _data(flatquant=[
        _flatquant("llama32_1b", 42, wiki=13.5),
        _adcon("llama32_1b", 42, bypass_wiki=13.5),
        _flatquant("llama32_1b", 43, wiki=13.5),
        _adcon("llama32_1b", 43, bypass_wiki=14.5),
        _flatquant("llama32_1b", 44, wiki=13.5),
        _adcon("llama32_1b", 44, adc_wiki=13.5, bypass_wiki=13.5),
    ])
    checks = [line for line in floor.build_checks(data, expected_seeds=3)
              if "transforms without the converter" in line or "not applied" in line]
    assert len(checks) == 3
    assert "seed 43" in checks[0] and "disagree on Wiki (13.50 and 14.50)" in checks[0]
    assert "seed 43" in checks[1] and "disagree on C4 (22.50 and 23.50)" in checks[1]
    assert "seed 44" in checks[2] and "converter-enabled Wiki" in checks[2]


def test_checks_flag_a_stage3_that_raises_perplexity() -> None:
    data = _data(adcquant=[_adcquant("llama32_1b", 42, pre_wiki=14.0, post_wiki=15.0)])
    checks = "\n".join(floor.build_checks(data, expected_seeds=1))
    assert "- Llama-3.2-1B, seed 42: Stage 3 raised the Wiki perplexity" in checks


def test_latex_rows_follow_the_paper_layout() -> None:
    latex = floor.build_latex(_complete())
    lines = latex.splitlines()
    start = lines.index("\\multicolumn{12}{@{}l}{\\emph{Llama-3.2-1B}}\\\\")
    block = lines[start + 1:start + 7]
    assert block[0].startswith("BF16 reference             & 8.68 & 13.13 &")
    assert block[1].startswith("FlatQuant, no ADC          & \\pmcell{14.50}{1.00} & ")
    assert block[2] == "\\addlinespace[3pt]"
    assert block[3].startswith("ADC, no calib.\\            & \\pmcell{2500.00}{100.00} & "
                               "\\pmcell{2700.00}{100.00} & --- & ")
    assert block[3].count("---") == 9
    assert block[4].startswith("ADC-Quant, Stages 1--2     & \\pmcell{27.00}{1.00} & ")
    # Bold marks the best converter-enabled row in Wiki, C4 and Avg.
    assert block[5].startswith("ADC-Quant, Stages 1--3     & \\textbf{\\pmcell{15.00}{1.00}} & "
                               "\\textbf{\\pmcell{24.00}{1.00}} & ")
    assert block[5].count("\\textbf") == 3
    assert "\\textbf" not in block[1] and "\\textbf" not in block[4]
    assert block[5].rstrip().endswith("% n = 3")
    # Eleven cells per row.
    for row in (block[0], block[1], block[3], block[4], block[5]):
        assert row.split("\\\\")[0].count("&") == 11
    assert latex.count("\\midrule") == 2


def test_latex_bolds_stages_12_when_the_residual_does_not_help() -> None:
    data = _data(adcquant=[_adcquant("tinyllama_11b", seed, pre_wiki=11.0, post_wiki=11.5,
                                     dtype="bfloat16") for seed in (42, 43)])
    latex = floor.build_latex(data)
    stages12 = next(line for line in latex.splitlines()
                    if line.startswith("ADC-Quant, Stages 1--2") and "11.00" in line)
    assert stages12.startswith("ADC-Quant, Stages 1--2     & \\textbf{\\pmcell{11.00}{0.00}} & ")


def test_headline_lists_both_rows_of_a_job() -> None:
    data = _complete()
    assert floor.build_headline(data, "adcquant:llama32_1b:43") == (
        "llama32_1b seed 43: ADC-Quant, Stages 1–2 Wiki 27.00 C4 47.00 Avg 43.50 | "
        "ADC-Quant, Stages 1–3 Wiki 15.00 C4 24.00 Avg 49.50"
    )
    assert floor.build_headline(data, "flatquant:llama32_1b:42") == (
        "llama32_1b seed 42: FlatQuant, no ADC Wiki 13.50 C4 22.50 Avg 50.50 | "
        "ADC, no calib. Wiki 2400.00 C4 2600.00"
    )
    assert floor.build_headline(data, "adcquant:llama32_1b:45") is None
    assert floor.build_headline(data, "adcquant:smollm2_17b:42") is None
    assert floor.build_headline(data, "nonsense") is None


def test_load_records_keeps_successful_records_of_existing_directories(tmp_path: Path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    name, record = _adcquant("llama32_1b", 42)
    (results / f"{name}.json").write_text(json.dumps([
        {"run_name": name, "status": "failed"},
        record,
    ]), encoding="utf-8")
    (results / "broken.json").write_text("{not json", encoding="utf-8")
    # A record set aside by the launcher does not end in .json and is ignored.
    (results / f"{name}.json.incomplete.20261204_000000").write_text("[]", encoding="utf-8")
    records = floor.load_records([results, tmp_path / "missing"])
    assert list(records) == [name]
    assert records[name]["config"]["torch_dtype"] == "float16"


# ---------------------------------------------------------------------------
# Runner: the adapter initialization


def _adapter_weight(seed: int | None) -> torch.Tensor:
    torch.manual_seed(1234)  # where a downstream pass before Stage 3 leaves the generator
    if seed is not None:
        runner.seed_adapter_initialization(seed)
    return nn.Linear(16, 4, bias=False).weight.detach().clone()


def test_adapter_initialization_follows_the_seed_after_a_downstream_pass() -> None:
    # Without reseeding every seed draws the same adapters.
    assert torch.equal(_adapter_weight(None), _adapter_weight(None))
    assert torch.equal(_adapter_weight(42), _adapter_weight(42))
    assert not torch.equal(_adapter_weight(42), _adapter_weight(43))
    assert not torch.equal(_adapter_weight(42), _adapter_weight(None))


def test_runner_rejects_an_adapter_seed_without_adapters(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["llama_smooth_quant_adc_ptq", "--lora_init_seed", "7"])
    with pytest.raises(SystemExit) as excinfo:
        runner.main()
    assert excinfo.value.code == 2
    assert "--lora_init_seed requires --lora_rank > 0" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Launcher: the commands of a dry run

LAUNCHER_KNOBS = (
    "ADC_MIDPOINT", "SMOKE", "DRY_RUN", "SEEDS", "MODELS", "ROWS", "JOBS", "GPUS", "DATA_SEED",
    "LORA_INIT_SEED", "LORA_DTYPE", "LM_EVAL", "LM_EVAL_BATCH_SIZE", "LORA_TEACHER_DEVICE",
    "LORA_MICROBATCH_SIZE", "LORA_GRADIENT_ACCUMULATION_STEPS", "PRE_LORA_PPL_THRESHOLD",
    "MAX_ATTEMPTS", "SAVE_MODEL", "SKIP_COMPLETED", "NO_ADC_EVAL", "TORCH_DTYPE",
    "DTYPE_LLAMA32_1B", "DTYPE_SMOLLM2_17B", "DTYPE_TINYLLAMA_11B",
    "GPU0_MODELS", "GPU1_MODELS", "GPU0_JOBS", "GPU1_JOBS", "GPU0_SEEDS", "GPU1_SEEDS",
    "MAX_FAST_FAILURES", "FAST_FAILURE_SECONDS", "GPU_BUSY_MIB", "GPU_CHECK_DELAY_SECONDS",
    "TABLE2_ROOT", "PYTHON_BIN", "THREADS_PER_LANE",
)


def _clean_environment() -> dict[str, str]:
    if shutil.which("bash") is None:
        pytest.skip("bash is not available")
    return {name: value for name, value in os.environ.items() if name not in LAUNCHER_KNOBS}


def _dry_run(tmp_path: Path, script: Path = LAUNCHER,
             **overrides: str) -> subprocess.CompletedProcess:
    env = _clean_environment()
    env.update({"DRY_RUN": "1", "TABLE2_ROOT": str(tmp_path / "out"), **overrides})
    return subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True,
                          check=False, timeout=300)


def _commands(output: str) -> list[str]:
    return [line for line in output.splitlines() if RUNNER in line]


def _run_name(command: str) -> str:
    return command.split("--wandb_run_name ")[1].split()[0]


def test_dry_run_covers_every_seeded_row_with_the_floor_reading(tmp_path: Path) -> None:
    result = _dry_run(tmp_path)
    assert result.returncode == 0, result.stderr
    commands = _commands(result.stdout)
    # Per model and seed: the ADC-Quant protocol, FlatQuant, and its converter-on evaluation.
    assert len(commands) == 27
    assert "--adc_midpoint" not in result.stdout
    assert result.stdout.count("CONVENTION=floor") == 9
    for key in KEYS:
        for seed in (42, 43, 44):
            for run in (f"{key}_floor_seed{seed}", f"{key}_flatquant_seed{seed}",
                        f"{key}_flatquant_seed{seed}_adcon"):
                matching = [line for line in commands if f"--wandb_run_name {run} " in line]
                assert len(matching) == 1, run
                assert f"--seed {seed} " in matching[0] + " "
    # Nothing is created by a dry run.
    assert not (tmp_path / "out").exists()


def test_dry_run_uses_the_dtype_of_the_papers_rows(tmp_path: Path) -> None:
    commands = _commands(_dry_run(tmp_path).stdout)
    assert len(commands) == 27
    for line in commands:
        if "meta-llama/Llama-3.2-1B" in line:
            assert "--torch_dtype float16 " in line
        else:
            assert "--torch_dtype bfloat16 " in line
    assert sum("--torch_dtype float16 " in line for line in commands) == 9

    overridden = _commands(_dry_run(tmp_path, DTYPE_LLAMA32_1B="bfloat16").stdout)
    assert len(overridden) == 27
    assert all("--torch_dtype bfloat16 " in line for line in overridden)


def test_dry_run_adcquant_jobs_run_the_full_protocol(tmp_path: Path) -> None:
    commands = [line for line in _commands(_dry_run(tmp_path).stdout) if "_floor_seed" in line]
    assert len(commands) == 9
    for line in commands:
        assert "--fq_bypass_adc_floor" not in line
        assert "--adc_off_eval_only" not in line
        for flags in (
            "--fq_nsamples 1024 --fq_cali_bsz 16 --fq_epochs 30 --fq_diag_mlp",
            "--fq_stage_b_epochs 10 --fq_stage_b_prop_alpha 0.5 --fq_stage_b_diag_attn",
            "--bx 4 --bw 4 --ba 8 --k 16 --mvm_limit 256 --activation_quant symmetric",
            "--lora_rank 4 --lora_alpha 8",
            "--lora_loss ce_kl --lora_kl_weight 0.5 --lora_kl_temperature 2.0",
            "--lora_microbatch_size 2 --lora_gradient_accumulation_steps 2",
            "--eval_pre_lora",
            "--run_lm_eval",
            "--lm_eval_batch_size 16",
        ):
            assert flags in line
        seed = line.split("--seed ")[1].split()[0]
        # The seed also sets the residual's data and the adapter initialization.
        assert f"--seed {seed} --lora_data_seed {seed} --lora_init_seed {seed} " in line + " "

    plain = [line for line in _commands(_dry_run(tmp_path, LORA_INIT_SEED="0",
                                                 DATA_SEED="0").stdout) if "_floor_seed" in line]
    assert len(plain) == 9
    assert all("--lora_init_seed" not in line and "--lora_data_seed" not in line
               for line in plain)


def test_dry_run_flatquant_jobs_calibrate_without_the_converter(tmp_path: Path) -> None:
    commands = _commands(_dry_run(tmp_path).stdout)
    bypassed = [line for line in commands if "_flatquant_seed" in line and "_adcon" not in line]
    enabled = [line for line in commands if "_adcon " in line]
    assert len(bypassed) == 9 and len(enabled) == 9
    for line in bypassed + enabled:
        assert ("--fq_nsamples 1024 --fq_cali_bsz 16 --fq_epochs 30 --fq_diag_mlp "
                "--fq_bypass_adc_floor --fq_stage_b_epochs 0") in line
        assert "--lora_rank 0" in line
        assert "--lora_init_seed" not in line
        assert "--eval_datasets wikitext2 c4" in line
        # Every dtype has its own directory.
        directory = "flatquant_float16" if "meta-llama/Llama-3.2-1B" in line else "flatquant"
        assert f"--output_dir {tmp_path}/out/{directory}/checkpoints/{_run_name(line)} " in line
        assert f"--results_json_path {tmp_path}/out/{directory}/results/{_run_name(line)}.json " \
            in line
    for line in bypassed:
        # Calibration from scratch, then the evaluation with the converter bypassed.
        assert "--fq_save_transforms --fq_layer_checkpoint_path" in line
        assert "--fq_reload_path" not in line
        assert "--adc_off_eval_only" in line
        assert "--run_lm_eval" in line and "--lm_eval_batch_size 16" in line
        assert "--run_no_adc_eval" not in line
    for line in enabled:
        # The saved transforms with the converter enabled: perplexity only.
        run = _run_name(line)
        directory = "flatquant_float16" if "meta-llama/Llama-3.2-1B" in line else "flatquant"
        transforms = (f"{tmp_path}/out/{directory}/checkpoints/{run[:-len('_adcon')]}"
                      "/flat_quant_transforms.pt")
        assert f"--fq_reload_path {transforms} " in line
        assert "--fq_skip_stage_b_on_reload" in line
        assert "--adc_off_eval_only" not in line
        assert "--run_lm_eval" not in line
        assert "--run_no_adc_eval" in line


@pytest.mark.parametrize("overrides", [
    {},
    {"SMOKE": "1"},
    {"DTYPE_LLAMA32_1B": "bfloat16", "DTYPE_TINYLLAMA_11B": "float32"},
    {"LORA_DTYPE": "bfloat16"},
])
def test_launcher_looks_for_results_where_the_seeds_script_writes_them(
    tmp_path: Path, overrides: dict,
) -> None:
    result = _dry_run(tmp_path, **overrides)
    assert result.returncode == 0, result.stderr
    expected = {}
    for line in result.stdout.splitlines():
        if line.startswith("[dry-run] ") and "result expected in " in line:
            expected[line.split()[1]] = line.split("result expected in ")[1].strip()
    written = {_run_name(line): line.split("--results_json_path ")[1].split()[0]
               for line in _commands(result.stdout) if "_floor_seed" in line}
    assert len(expected) == (6 if overrides.get("SMOKE") == "1" else 9)
    assert expected == written


def test_dry_run_queue_is_seed_major_and_configurable(tmp_path: Path) -> None:
    output = _dry_run(tmp_path).stdout
    queue = next(line for line in output.splitlines() if "jobs in queue order:" in line)
    assert queue.split("jobs in queue order: ")[1].split() == [
        f"{row}:{key}:{seed}"
        for seed in (42, 43, 44)
        for row in ("adcquant", "flatquant")
        for key in ("smollm2_17b", "tinyllama_11b", "llama32_1b")
    ]

    explicit = _dry_run(tmp_path, JOBS="flatquant:llama32_1b:7 adcquant:tinyllama_11b:8")
    assert explicit.returncode == 0, explicit.stderr
    assert [_run_name(line) for line in _commands(explicit.stdout)] == [
        "llama32_1b_flatquant_seed7", "llama32_1b_flatquant_seed7_adcon",
        "tinyllama_11b_floor_seed8",
    ]

    smoke = _dry_run(tmp_path, SMOKE="1")
    assert smoke.returncode == 0, smoke.stderr
    smoke_runs = [_run_name(line) for line in _commands(smoke.stdout)]
    # A smoke run uses two seeds and its own run names.
    assert len(smoke_runs) == 18
    assert all(run.endswith("_smoke") for run in smoke_runs)
    assert "--adc_midpoint" not in smoke.stdout


def test_launcher_refuses_the_midpoint_reading_and_unknown_jobs(tmp_path: Path) -> None:
    midpoint = _dry_run(tmp_path, ADC_MIDPOINT="1")
    assert midpoint.returncode != 0
    assert "floor reading only" in midpoint.stderr

    unknown = _dry_run(tmp_path, JOBS="adcquant:qwen25_15b:42")
    assert unknown.returncode != 0
    assert "unknown model key" in unknown.stderr

    bad_row = _dry_run(tmp_path, JOBS="midpoint:llama32_1b:42")
    assert bad_row.returncode != 0

    bad_gpu = _dry_run(tmp_path, GPUS="2 3")
    assert bad_gpu.returncode != 0
    assert "indices 0 and/or 1" in bad_gpu.stderr


def test_seeds_script_reseeds_the_adapters_only_on_request(tmp_path: Path) -> None:
    jobs = {"GPU0_MODELS": "", "GPU1_MODELS": "", "GPU0_JOBS": "llama32_1b:43",
            "ADC_MIDPOINT": "0"}
    default = _commands(_dry_run(tmp_path, script=SEEDS_SCRIPT, **jobs).stdout)
    assert len(default) == 1
    # The midpoint seeds run was made without it.
    assert "--lora_init_seed" not in default[0]
    assert "--seed 43 --lora_data_seed 43 " in default[0]

    reseeded = _commands(_dry_run(tmp_path, script=SEEDS_SCRIPT, LORA_INIT_SEED="1",
                                  **jobs).stdout)
    assert len(reseeded) == 1
    assert "--seed 43 --lora_data_seed 43 --lora_init_seed 43 " in reseeded[0]


# ---------------------------------------------------------------------------
# Launcher: executed with a stand-in for the training runner


def _launch(tmp_path: Path, **overrides: str) -> subprocess.CompletedProcess:
    """Run the launcher for real; only the training runner, the GPU check and
    nvidia-smi are replaced."""
    env = _clean_environment()
    python = tmp_path / "python_stand_in"
    python.write_text(
        "#!/usr/bin/env bash\n"
        f'if [[ "${{1:-}}" == "-m" && "${{2:-}}" == "{RUNNER}" ]]; then\n'
        f'  exec "{sys.executable}" "{FAKE_RUNNER}" "$@"\n'
        "fi\n"
        'if [[ "${1:-}" == "-c" && "${2:-}" == *"torch.zeros"* ]]; then\n'
        "  # The launcher's GPU check: CUDA starts unless this is the broken GPU.\n"
        '  [[ "${CUDA_VISIBLE_DEVICES:-}" != "${FAKE_FAIL_GPU:-none}" ]]\n'
        "  exit $?\n"
        "fi\n"
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    python.chmod(0o755)
    tools = tmp_path / "bin"
    tools.mkdir(exist_ok=True)
    nvidia_smi = tools / "nvidia-smi"
    nvidia_smi.write_text("#!/usr/bin/env bash\necho 0\n", encoding="utf-8")
    nvidia_smi.chmod(0o755)
    env.update({
        "PYTHON_BIN": str(python),
        "TABLE2_ROOT": str(tmp_path / "out"),
        "GPU_CHECK_DELAY_SECONDS": "0",
        "PATH": f"{tools}{os.pathsep}{env.get('PATH', '')}",
        **overrides,
    })
    return subprocess.run(["bash", str(LAUNCHER)], env=env, capture_output=True, text=True,
                          check=False, timeout=600)


def _records(root: Path) -> dict[str, dict]:
    found = {}
    for path in root.glob("*/results/*.json"):
        for record in json.loads(path.read_text(encoding="utf-8")):
            found[record["run_name"]] = record
    return found


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def test_launcher_runs_the_queue_and_a_rerun_skips_it(tmp_path: Path) -> None:
    result = _launch(tmp_path, SEEDS="42 43")
    assert result.returncode == 0, result.stdout + result.stderr
    out = tmp_path / "out"

    records = _records(out)
    assert len(records) == 18
    for key in KEYS:
        for seed in (42, 43):
            full = records[f"{key}_floor_seed{seed}"]["config"]
            assert full["torch_dtype"] == PAPER_DTYPE[key]
            assert full["adc_midpoint"] is False
            assert full["lora_init_seed"] == seed
            assert full["fq_bypass_adc_floor"] is False
            bypassed = records[f"{key}_flatquant_seed{seed}"]["config"]
            assert bypassed["torch_dtype"] == PAPER_DTYPE[key]
            assert bypassed["fq_bypass_adc_floor"] and bypassed["adc_off_eval_only"]
            assert not bypassed["reloaded"]
            enabled = records[f"{key}_flatquant_seed{seed}_adcon"]["config"]
            assert enabled["reloaded"] and not enabled["adc_off_eval_only"]
    assert {record["config"]["gpu"] for record in records.values()} <= {"0", "1"}

    assert len(_lines(out / "results.log")) == 12
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert summary.rstrip().endswith("## Checks\n\n- none")
    assert "\\pmcell" in (out / "table_rows.tex").read_text(encoding="utf-8")
    assert "failed=0" in (out / "status.txt").read_text(encoding="utf-8")

    again = _launch(tmp_path, SEEDS="42 43")
    assert again.returncode == 0, again.stdout + again.stderr
    assert " START " not in again.stdout
    assert again.stdout.count("skip completed") == 18
    assert len(_lines(out / "results.log")) == 12


def test_launcher_evaluates_a_run_again_when_it_lost_a_corpus(tmp_path: Path) -> None:
    result = _launch(
        tmp_path,
        JOBS="adcquant:llama32_1b:42 flatquant:smollm2_17b:42 flatquant:tinyllama_11b:42",
        FAKE_STATE_DIR=str(tmp_path / "state"),
        FAKE_DROP_C4_RUNS=("llama32_1b_floor_seed42,smollm2_17b_flatquant_seed42,"
                           "tinyllama_11b_flatquant_seed42_adcon"),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("set the incomplete result record aside") == 1
    assert result.stdout.count("the result record is incomplete") == 3
    out = tmp_path / "out"
    records = _records(out)
    assert len(records) == 5
    for record in records.values():
        assert [name for name in record["results"] if name.endswith("_c4")]
    # The repeated evaluations start from what the first attempt saved.
    assert records["llama32_1b_floor_seed42"]["config"]["reloaded"]
    assert records["smollm2_17b_flatquant_seed42"]["config"]["reloaded"]
    assert list((out / "adcquant_floor_float16" / "results").glob("*.json.incomplete.*"))
    assert "no perplexity" not in (out / "summary.md").read_text(encoding="utf-8")


def test_launcher_stops_a_gpu_that_cannot_run_and_keeps_its_jobs(tmp_path: Path) -> None:
    jobs = "adcquant:tinyllama_11b:42 flatquant:tinyllama_11b:42 adcquant:llama32_1b:42"
    result = _launch(tmp_path, GPUS="1", JOBS=jobs, FAKE_FAIL_GPU="1")
    assert result.returncode == 1
    assert "GPU 1: CUDA does not start on it" in result.stdout
    assert "GPU 1 STOPS" in result.stdout
    # The two jobs that failed went back behind the one that was not started.
    assert ("Jobs NOT RUN: adcquant:llama32_1b:42 adcquant:tinyllama_11b:42 "
            "flatquant:tinyllama_11b:42") in result.stdout
    assert "Failed jobs:" not in result.stdout
    out = tmp_path / "out"
    assert _records(out) == {}
    assert "failed=1" in (out / "status.txt").read_text(encoding="utf-8")

    repaired = _launch(tmp_path, GPUS="1", JOBS=jobs)
    assert repaired.returncode == 0, repaired.stdout + repaired.stderr
    assert len(_records(out)) == 4
    assert len(_lines(out / "results.log")) == 3


def test_launcher_keeps_a_usable_gpu_working_when_jobs_fail(tmp_path: Path) -> None:
    result = _launch(
        tmp_path, GPUS="0",
        JOBS="flatquant:llama32_1b:42 flatquant:smollm2_17b:42 adcquant:tinyllama_11b:42",
        FAKE_FAIL_RUNS="llama32_1b_flatquant_seed42,smollm2_17b_flatquant_seed42",
    )
    assert result.returncode == 1
    assert "GPU 0 is usable" in result.stdout
    assert "GPU 0 STOPS" not in result.stdout
    assert result.stdout.count("GIVING UP on") == 2
    assert "Failed jobs: flatquant:llama32_1b:42 flatquant:smollm2_17b:42" in result.stdout
    assert "Jobs NOT RUN" not in result.stdout
    headlines = _lines(tmp_path / "out" / "results.log")
    assert len(headlines) == 1
    assert "tinyllama_11b seed 42: ADC-Quant, Stages 1–2" in headlines[0]


def test_launcher_resumes_a_flatquant_job_from_its_saved_transforms(tmp_path: Path) -> None:
    job = {"GPUS": "0", "JOBS": "flatquant:tinyllama_11b:44"}
    failed = _launch(tmp_path, FAKE_NO_RECORD_RUNS="tinyllama_11b_flatquant_seed44", **job)
    assert failed.returncode == 1
    assert failed.stdout.count("the result record is incomplete (no result record)") == 2
    assert "GIVING UP on tinyllama_11b_flatquant_seed44" in failed.stdout
    # The second attempt already reuses what the first one saved.
    assert failed.stdout.count("reusing the saved FlatQuant transforms") == 1

    resumed = _launch(tmp_path, **job)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert resumed.stdout.count("reusing the saved FlatQuant transforms") == 1
    records = _records(tmp_path / "out")
    assert records["tinyllama_11b_flatquant_seed44"]["config"]["reloaded"]
    assert "tinyllama_11b_flatquant_seed44_adcon" in records


def test_launcher_repeats_the_converter_evaluation_with_the_flatquant_one(tmp_path: Path) -> None:
    job = {"GPUS": "0", "JOBS": "flatquant:llama32_1b:42"}
    first = _launch(tmp_path, **job)
    assert first.returncode == 0, first.stdout + first.stderr
    results = tmp_path / "out" / "flatquant_float16" / "results"
    (results / "llama32_1b_flatquant_seed42.json").unlink()

    again = _launch(tmp_path, **job)
    assert again.returncode == 0, again.stdout + again.stderr
    assert "skip completed" not in again.stdout
    assert again.stdout.count(" START ") == 2

    # Another dtype has its own directory and is not taken for finished.
    other = _launch(tmp_path, DTYPE_LLAMA32_1B="bfloat16", **job)
    assert other.returncode == 0, other.stdout + other.stderr
    assert other.stdout.count(" START ") == 2
    assert (tmp_path / "out" / "flatquant" / "results"
            / "llama32_1b_flatquant_seed42.json").exists()
