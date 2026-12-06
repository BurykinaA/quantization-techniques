"""Stand-in for the training runner in the launcher tests.

It takes the runner's command line and writes the result record a real run
would write, without a model or a GPU, so the tests can execute
run_table2_floor_seeds.sh for real: the queue, both workers, retries, resume
and the summary. Environment:

  FAKE_FAIL_RUNS       comma list of run names that exit non-zero
  FAKE_NO_RECORD_RUNS  run names that exit 0 without a record
  FAKE_FAIL_GPU        every run on this GPU index fails
  FAKE_DROP_C4_RUNS    the first record of these runs lacks C4, as when the
                       corpus failed to load; needs FAKE_STATE_DIR
  FAKE_SLEEP           seconds a run takes (default 0)
"""

import json
import os
import sys
import time
from pathlib import Path

TASKS = ["hellaswag", "mmlu", "winogrande", "arc_easy", "arc_challenge", "piqa",
         "openbookqa", "boolq"]


def main() -> None:
    argv = sys.argv[1:]

    def value(flag: str, default: str | None = None) -> str | None:
        return argv[argv.index(flag) + 1] if flag in argv else default

    def listed(name: str) -> list[str]:
        return [item for item in os.environ.get(name, "").split(",") if item]

    run_name = value("--wandb_run_name")
    output_dir = Path(value("--output_dir"))
    json_path = Path(value("--results_json_path"))
    seed = int(value("--seed", "42"))
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
    print(f"stand-in runner: {run_name} on GPU {gpu}")
    if run_name in listed("FAKE_FAIL_RUNS") or gpu == os.environ.get("FAKE_FAIL_GPU"):
        print("Traceback: injected failure")
        raise SystemExit(3)
    output_dir.mkdir(parents=True, exist_ok=True)
    if "--fq_save_transforms" in argv:
        (output_dir / "flat_quant_transforms.pt").write_text("transforms", encoding="utf-8")
    if "--fq_reload_path" in argv and not Path(value("--fq_reload_path")).is_file():
        raise SystemExit("reload path missing: " + value("--fq_reload_path"))
    if run_name in listed("FAKE_NO_RECORD_RUNS"):
        raise SystemExit(0)

    drop_c4 = False
    if run_name in listed("FAKE_DROP_C4_RUNS"):
        marker = Path(os.environ["FAKE_STATE_DIR"]) / f"{run_name}.dropped"
        if not marker.exists():
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("once", encoding="utf-8")
            drop_c4 = True

    shift = (seed - 42) * 0.3
    with_downstream = "--run_lm_eval" in argv

    def downstream(base: float) -> dict:
        if not with_downstream:
            return {}
        return {task: {"accuracy_pct": base + index + shift} for index, task in enumerate(TASKS)}

    if "--adc_off_eval_only" in argv:
        results = {"ppl_int4_ptq_wikitext2": 13.5 + shift, "ppl_int4_ptq_c4": 22.5 + shift,
                   "downstream_int4_ptq": downstream(47.0)}
    elif value("--lora_rank") == "0":
        results = {"ppl_adc_wikitext2": 2400.0 + 100 * shift, "ppl_adc_c4": 2600.0 + 100 * shift,
                   "ppl_bypass_wikitext2": 13.5 + shift, "ppl_bypass_c4": 22.5 + shift}
    else:
        results = {"ppl_adc_prelora_wikitext2": 26.0 + shift, "ppl_adc_prelora_c4": 45.0 + shift,
                   "ppl_adc_wikitext2": 14.0 + shift, "ppl_adc_c4": 23.0 + shift,
                   "downstream_adc_ptq": downstream(40.0),
                   "downstream_adc_lora": downstream(46.0)}
    if drop_c4:
        results = {name: number for name, number in results.items() if not name.endswith("_c4")}
    record = {
        "run_name": run_name,
        "status": "success",
        "config": {
            "torch_dtype": value("--torch_dtype"),
            "adc_midpoint": "--adc_midpoint" in argv,
            "seed": seed,
            "fq_bypass_adc_floor": "--fq_bypass_adc_floor" in argv,
            "adc_off_eval_only": "--adc_off_eval_only" in argv,
            "lora_init_seed": (int(value("--lora_init_seed"))
                               if "--lora_init_seed" in argv else None),
            "reloaded": "--fq_reload_path" in argv,
            "gpu": gpu,
        },
        "results": results,
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps([record]), encoding="utf-8")


if __name__ == "__main__":
    main()
