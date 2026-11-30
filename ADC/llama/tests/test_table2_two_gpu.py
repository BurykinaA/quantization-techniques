"""Tests for the two-GPU Table 2 run: FlatQuant microbatches, Stage A parts
and their merge, Stage 3 gradient checkpointing, the runner flags and the
summary of run_table2_two_gpu.sh."""

import sys
from contextlib import nullcontext

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ADC.llama import summarize_table2_two_gpu as two_gpu
from ADC.llama.core.adc_layers import TiledLinearADC
from ADC.llama.core.adc_lora import apply_adc_lora, calibrate_adc_lora
from ADC.llama.core.flat_quant import (
    STAGE_A_PART_STAGE,
    _backward_in_microbatches,
    apply_flatquant_to_model,
    calibrate_flat_quant,
    load_flat_transform_metadata,
    load_flat_transforms,
    merge_flat_transform_parts,
    save_flat_transforms,
)
from ADC.llama.runs import llama_smooth_quant_adc_ptq as runner


# ---------------------------------------------------------------------------
# Microbatch gradients


class _ToyLayer(nn.Module):
    """A layer with the calling convention of a decoder block."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(6, 6)
        self.gain = nn.Parameter(torch.linspace(0.5, 1.5, 6))
        self.batch_sizes: list[int] = []

    def forward(self, hidden: torch.Tensor, **kwargs) -> tuple[torch.Tensor]:
        assert kwargs["size"] == hidden.shape[0]
        self.batch_sizes.append(hidden.shape[0])
        return (torch.tanh(self.linear(hidden)) * self.gain,)


class _ScaleLayer(nn.Module):
    """Returns its input times a weight of one, so a loss can be exactly zero."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))

    def forward(self, hidden: torch.Tensor, **kwargs) -> torch.Tensor:
        return hidden * self.weight


def _normalized_gradients(layer, terms, references, start, batch):
    """Loss and gradient of loss / loss.detach(), the single-pass path."""
    layer.zero_grad()
    loss = 0.0
    for weight, inputs in terms:
        output = layer(inputs[start:start + batch], size=batch)
        hidden = output[0] if isinstance(output, tuple) else output
        loss = loss + weight * F.mse_loss(references[start:start + batch], hidden)
    (loss / loss.detach()).backward()
    return loss.detach(), [parameter.grad.clone() for parameter in layer.parameters()]


def _microbatch_gradients(layer, terms, references, start, batch, microbatch):
    layer.zero_grad()
    total = _backward_in_microbatches(
        layer, terms, references, start, batch, microbatch,
        lambda size: {"size": size}, nn.MSELoss(), nullcontext, list(layer.parameters()),
    )
    return total, [parameter.grad for parameter in layer.parameters()]


@pytest.mark.parametrize("microbatch", [1, 3, 4, 8])
@pytest.mark.parametrize("dual", [False, True])
def test_microbatch_gradient_equals_the_normalized_full_batch_gradient(
    microbatch: int, dual: bool,
) -> None:
    torch.manual_seed(0)
    layer = _ToyLayer()
    clean = torch.randn(12, 5, 6)
    propagated = clean + 0.3 * torch.randn(12, 5, 6)
    references = torch.randn(12, 5, 6)
    terms = [(0.5, clean), (0.5, propagated)] if dual else [(1.0, clean)]
    start, batch = 4, 8

    loss, expected = _normalized_gradients(layer, terms, references, start, batch)
    layer.batch_sizes.clear()
    total, actual = _microbatch_gradients(layer, terms, references, start, batch, microbatch)

    torch.testing.assert_close(total, loss, rtol=1e-5, atol=1e-8)
    for gradient, reference in zip(actual, expected):
        torch.testing.assert_close(gradient, reference, rtol=1e-4, atol=1e-6)
    chunks = [min(microbatch, batch - offset) for offset in range(0, batch, microbatch)]
    assert layer.batch_sizes == [size for size in chunks for _ in terms]


def test_microbatch_gradient_weights_unequal_terms() -> None:
    torch.manual_seed(1)
    layer = _ToyLayer()
    clean = torch.randn(4, 3, 6)
    propagated = torch.randn(4, 3, 6)
    references = torch.randn(4, 3, 6)
    terms = [(0.25, clean), (0.75, propagated)]

    loss, expected = _normalized_gradients(layer, terms, references, 0, 4)
    total, actual = _microbatch_gradients(layer, terms, references, 0, 4, 1)

    torch.testing.assert_close(total, loss, rtol=1e-5, atol=1e-8)
    for gradient, reference in zip(actual, expected):
        torch.testing.assert_close(gradient, reference, rtol=1e-4, atol=1e-6)


def test_microbatch_gradient_skips_a_microbatch_with_zero_loss() -> None:
    torch.manual_seed(2)
    layer = _ScaleLayer()
    inputs = torch.randn(4, 3, 6)
    references = inputs.clone()
    references[2:] += torch.randn(2, 3, 6)  # the first microbatch has zero loss

    loss, expected = _normalized_gradients(layer, [(1.0, inputs)], references, 0, 4)
    total, actual = _microbatch_gradients(layer, [(1.0, inputs)], references, 0, 4, 2)

    torch.testing.assert_close(total, loss, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(actual[0], expected[0], rtol=1e-4, atol=1e-6)


def test_microbatch_gradient_reports_an_invalid_batch() -> None:
    torch.manual_seed(3)
    inputs = torch.randn(4, 3, 6)

    # Zero batch loss: loss / loss.detach() is undefined.
    total, _ = _microbatch_gradients(_ScaleLayer(), [(1.0, inputs)], inputs.clone(), 0, 4, 2)
    assert total is None

    # A non-finite microbatch.
    references = torch.randn(4, 3, 6)
    references[3, 0, 0] = float("nan")
    total, _ = _microbatch_gradients(_ToyLayer(), [(1.0, inputs)], references, 0, 4, 2)
    assert total is None


# ---------------------------------------------------------------------------
# Calibration on a tiny decoder


def _tiny_llama(seed: int = 3):
    """A two-layer Llama with FlatQuant wrappers; the same model for a seed."""
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(seed)
    config = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
        attention_dropout=0.0,
    )
    model = transformers.LlamaForCausalLM(config).eval()
    apply_flatquant_to_model(
        model,
        w_bits=4,
        a_bits=4,
        add_diag=True,
        lwc=False,
        lac=False,
        # k=1 keeps most codes inside the converter range, so the loss has a gradient.
        adc_config={"bx": 4, "bw": 4, "ba": 8, "k": 1, "mvm_limit": 8,
                    "signed_activations": True, "midpoint": True},
    )
    return model


def _batches() -> list[tuple[torch.Tensor]]:
    generator = torch.Generator().manual_seed(7)
    return [(torch.randint(0, 64, (4, 12), generator=generator),) for _ in range(2)]


def _calibrate(model, **overrides):
    settings = dict(
        nsamples=8, cali_bsz=4, epochs=2, add_diag=True, lwc=False, lac=False,
        diag_attn=False, diag_mlp=True, amp_dtype=torch.float32,
    )
    settings.update(overrides)
    torch.manual_seed(11)
    return calibrate_flat_quant(model, _batches(), torch.device("cpu"), **settings)


def _transforms(model) -> dict[str, torch.Tensor]:
    state = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if "trans." in name
    }
    assert state, "the model has no FlatQuant transform parameters"
    return state


def _assert_same_transforms(actual: dict, expected: dict, rtol: float, atol: float) -> None:
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=rtol, atol=atol, msg=name)


@pytest.mark.parametrize("propagate", [False, True])
def test_calibration_in_microbatches_matches_the_full_batch(propagate: bool) -> None:
    settings = dict(propagate_quant_inputs=propagate, propagate_quant_alpha=0.5)
    if propagate:
        settings.update(diag_attn=True, diag_mlp=False)  # the Stage B setting

    full = _transforms(_calibrate(_tiny_llama(), **settings))
    for microbatch in (1, 3):
        micro = _transforms(_calibrate(_tiny_llama(), microbatch_size=microbatch, **settings))
        _assert_same_transforms(micro, full, rtol=1e-3, atol=1e-4)


def test_calibration_rejects_microbatches_it_cannot_honour() -> None:
    with pytest.raises(ValueError, match="microbatch size must be in"):
        _calibrate(_tiny_llama(), microbatch_size=5)
    with pytest.raises(ValueError, match="do not support the ADC penalty"):
        _calibrate(_tiny_llama(), microbatch_size=2, lambda_dead=0.1)


def test_stage_a_parts_merge_into_the_sequential_stage_a(tmp_path) -> None:
    sequential = _transforms(_calibrate(_tiny_llama()))

    part_paths = []
    for index in (0, 1):
        progress = tmp_path / f"progress{index}.pt"
        model = _calibrate(
            _tiny_llama(),
            calibration_layer_indices={index},
            progress_checkpoint_path=str(progress),
        )
        metadata = load_flat_transform_metadata(str(progress))
        assert metadata["last_completed_layer"] == index
        assert metadata["calibration_layer_indices"] == [index]

        path = tmp_path / f"part{index}.pt"
        save_flat_transforms(model, str(path), metadata={
            "stage": STAGE_A_PART_STAGE,
            "layer_indices": [index],
            "num_layers": 2,
            "amp_dtype": "torch.float32",
            "signature": {"seed": 3},
        })
        part_paths.append(str(path))

    merged_path = tmp_path / "run" / "flat_quant_transforms_stage_a.pt"
    metadata = merge_flat_transform_parts(part_paths, str(merged_path))
    assert metadata["stage"] == "stage_a_merged"
    assert [part["layer_indices"] for part in metadata["parts"]] == [[0], [1]]

    merged = _transforms(load_flat_transforms(_tiny_llama(), str(merged_path)))
    _assert_same_transforms(merged, sequential, rtol=1e-5, atol=1e-6)
    # Each part alone is not the full Stage A: its other layer is untrained.
    first_only = _transforms(load_flat_transforms(_tiny_llama(), part_paths[0]))
    assert any(not torch.equal(first_only[name], sequential[name]) for name in sequential)


# ---------------------------------------------------------------------------
# Stage 3 gradient checkpointing


def _tiled_copy(linear: nn.Linear) -> TiledLinearADC:
    tiled = TiledLinearADC(
        in_features=linear.in_features,
        out_features=linear.out_features,
        bias=False,
        bx=4,
        bw=4,
        ba=8,
        k=1,
        signed_activations=True,
        mvm_limit=8,
    )
    tiled.load_weights(linear)
    for tile in tiled.tiles:
        scales = tile.weight.detach().abs().amax(dim=1).clamp(min=1e-8) / 7.0
        tile.weight_quantizer.scale.data = scales.clone()
        tile.weight_quantizer._scale_initialized = True
    return tiled


def _tiny_llama_with_adapters(seed: int = 5):
    """A two-layer Llama whose down projections run through the converter
    and carry residual adapters; the same model for a seed."""
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(seed)
    config = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
        attention_dropout=0.0,
    )
    model = transformers.LlamaForCausalLM(config).eval()
    for layer in model.model.layers:
        layer.mlp.down_proj = _tiled_copy(layer.mlp.down_proj)
    apply_adc_lora(model, target_modules=["down_proj"], rank=2, lora_alpha=4.0)
    return model


def _train_adapters(gradient_checkpointing: bool):
    model = _tiny_llama_with_adapters()
    generator = torch.Generator().manual_seed(9)
    batches = [
        {"input_ids": torch.randint(0, 64, (2, 10), generator=generator),
         "attention_mask": torch.ones(2, 10, dtype=torch.long)}
        for _ in range(3)
    ]
    calibrate_adc_lora(
        model,
        batches,
        device=torch.device("cpu"),
        nsamples=6,
        cali_bsz=2,
        epochs=2,
        lora_lr=1e-2,
        lora_loss="ce",
        microbatch_size=1,
        gradient_accumulation_steps=2,
        gradient_checkpointing=gradient_checkpointing,
    )
    adapters = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if "lora_" in name
    }
    return adapters, model


def test_stage3_gradient_checkpointing_trains_the_same_adapters() -> None:
    plain, _ = _train_adapters(gradient_checkpointing=False)
    checkpointed, model = _train_adapters(gradient_checkpointing=True)

    assert plain.keys() == checkpointed.keys() and len(plain) == 4
    for name in plain:
        torch.testing.assert_close(checkpointed[name], plain[name], rtol=1e-4, atol=1e-6, msg=name)
    # The first block reads embeddings that require no gradient; its adapters
    # must be trained all the same.
    first_block = [name for name in plain if ".layers.0." in name and "lora_B" in name]
    assert first_block
    for name in first_block:
        assert plain[name].abs().sum() > 0
        assert checkpointed[name].abs().sum() > 0
    assert not model.is_gradient_checkpointing
    assert not model.training


def test_stage3_gradient_checkpointing_needs_a_transformers_model() -> None:
    with pytest.raises(ValueError, match="needs a transformers model"):
        calibrate_adc_lora(
            nn.Linear(4, 4), [], device=torch.device("cpu"), gradient_checkpointing=True,
        )


# ---------------------------------------------------------------------------
# Merge and checkpoint validation


def _write_part(path, indices, tag: float, num_layers: int = 4, **metadata) -> str:
    payload = {"_metadata": {
        "stage": STAGE_A_PART_STAGE,
        "layer_indices": indices,
        "num_layers": num_layers,
        "amp_dtype": "torch.bfloat16",
        "signature": {"seed": 42},
        **metadata,
    }}
    for index in range(num_layers):
        payload[index] = {"value": torch.full((2,), tag + index)}
    torch.save(payload, str(path))
    return str(path)


def test_merge_takes_every_layer_from_the_part_that_trained_it(tmp_path) -> None:
    first = _write_part(tmp_path / "a.pt", [0, 1], tag=100.0)
    second = _write_part(tmp_path / "b.pt", [2, 3], tag=200.0)
    output = tmp_path / "merged.pt"

    metadata = merge_flat_transform_parts([second, first], str(output))

    merged = torch.load(str(output), map_location="cpu")
    assert [merged[index]["value"][0].item() for index in range(4)] == [100.0, 101.0, 202.0, 203.0]
    assert merged["_metadata"] == metadata
    assert metadata["num_layers"] == 4 and metadata["amp_dtype"] == "torch.bfloat16"
    assert metadata["signature"] == {"seed": 42}


def test_merge_rejects_parts_that_do_not_form_one_run(tmp_path) -> None:
    first = _write_part(tmp_path / "a.pt", [0, 1], tag=100.0)

    with pytest.raises(ValueError, match="do not cover the 4 decoder layers"):
        merge_flat_transform_parts([first], str(tmp_path / "out.pt"))
    with pytest.raises(ValueError, match="is in two FlatQuant Stage A parts"):
        merge_flat_transform_parts(
            [first, _write_part(tmp_path / "b.pt", [1, 2, 3], tag=200.0)],
            str(tmp_path / "out.pt"),
        )
    with pytest.raises(ValueError, match="come from different runs"):
        merge_flat_transform_parts(
            [first, _write_part(tmp_path / "c.pt", [2, 3], tag=200.0, signature={"seed": 43})],
            str(tmp_path / "out.pt"),
        )
    with pytest.raises(ValueError, match="Not a FlatQuant Stage A part"):
        merge_flat_transform_parts(
            [first, _write_part(tmp_path / "d.pt", [2, 3], tag=200.0, stage="stage_a")],
            str(tmp_path / "out.pt"),
        )
    assert not (tmp_path / "out.pt").exists()


def _write_progress(path, **metadata) -> str:
    torch.save({"_metadata": {
        "stage": "stage_a",
        "last_completed_layer": 5,
        "num_layers": 8,
        "amp_dtype": "torch.bfloat16",
        "propagate_quant_inputs": False,
        **metadata,
    }}, str(path))
    return str(path)


def _validate(path, layer_indices):
    return runner.validate_flat_quant_layer_checkpoint(
        path,
        expected_stage="stage_a",
        expected_num_layers=8,
        expected_dtype=torch.bfloat16,
        expected_propagation=False,
        expected_layer_indices=layer_indices,
    )


def test_progress_checkpoint_belongs_to_one_layer_subset(tmp_path) -> None:
    part = _write_progress(tmp_path / "part.pt", calibration_layer_indices=[4, 5, 6, 7])
    full = _write_progress(tmp_path / "full.pt")  # written before layer subsets existed

    assert _validate(part, [7, 6, 5, 4]) == 5
    assert _validate(full, None) == 5
    with pytest.raises(ValueError, match="layer subset mismatch"):
        _validate(part, None)
    with pytest.raises(ValueError, match="layer subset mismatch"):
        _validate(part, [0, 1, 2, 3])
    with pytest.raises(ValueError, match="layer subset mismatch"):
        _validate(full, [4, 5, 6, 7])


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--fq_stage_a_layers", "0"], "requires --preprocess_method flat_quant"),
        (
            ["--preprocess_method", "flat_quant", "--fq_stage_a_layers", "0",
             "--fq_test_layers", "1"],
            "mutually exclusive",
        ),
        (
            ["--preprocess_method", "flat_quant", "--fq_stage_a_layers", "0",
             "--fq_reload_path", "transforms.pt"],
            "cannot reload FlatQuant transforms",
        ),
        (
            ["--preprocess_method", "flat_quant", "--fq_stage_a_layers", "0",
             "--fq_propagate_quant"],
            "cannot be combined with --fq_propagate_quant",
        ),
        (
            ["--preprocess_method", "flat_quant", "--fq_stage_a_layers", "1", "1"],
            "must be unique",
        ),
        (
            ["--preprocess_method", "flat_quant", "--fq_cali_bsz", "4",
             "--fq_microbatch_size", "8"],
            "must be between 1 and --fq_cali_bsz",
        ),
        (["--fq_microbatch_size", "2"], "requires --preprocess_method flat_quant"),
        (["--lora_gradient_checkpointing"], "requires --lora_rank > 0"),
    ],
)
def test_runner_rejects_invalid_part_and_microbatch_flags(
    monkeypatch, capsys, argv, message,
) -> None:
    monkeypatch.setattr(sys, "argv", ["llama_smooth_quant_adc_ptq", *argv])

    with pytest.raises(SystemExit) as excinfo:
        runner.main()

    assert excinfo.value.code == 2
    assert message in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Summary


def _downstream(accuracy: float) -> dict:
    return {task: {"accuracy_pct": accuracy} for task, _ in two_gpu.TASKS}


RUNS = {
    "llama32_3b_midpoint_seed42": {
        "ppl_adc_prelora_wikitext2": 9.80, "ppl_adc_prelora_c4": 15.40,
        "ppl_adc_wikitext2": 9.10, "ppl_adc_c4": 14.60,
        "downstream_adc_ptq": {}, "downstream_adc_lora": _downstream(63.5),
    },
    "llama32_3b_midpoint_seed42_stages12": {
        "ppl_adc_wikitext2": 9.81, "ppl_adc_c4": 15.39,
        "downstream_adc_ptq": _downstream(61.5),
    },
    "llama32_3b_bf16": {
        "ppl_bf16_wikitext2": 6.98, "ppl_bf16_c4": 10.58,
        "downstream_bf16": _downstream(69.5),
    },
    # Other runs in the same directory are ignored.
    "llama32_3b_midpoint_seed43": {"ppl_adc_prelora_wikitext2": 99.0, "ppl_adc_wikitext2": 98.0},
    "llama32_3b_midpoint_seed42_smoke": {"ppl_adc_prelora_wikitext2": 1.0, "ppl_adc_wikitext2": 1.0},
}


def _report(runs: dict, suffix: str = "") -> str:
    return two_gpu.build_report(runs, "llama32_3b", "Llama-3.2-3B", "midpoint", 42, suffix)


def test_report_combines_the_three_records_into_table2_rows() -> None:
    report = _report(RUNS)

    assert "# Table 2 on two GPUs: Llama-3.2-3B" in report
    assert "| BF16 reference | 6.98 | 10.58 | 69.50 |" in report
    assert "| ADC-Quant, Stages 1–2 | 9.80 | 15.40 | 61.50 |" in report
    assert "| ADC-Quant, Stages 1–3 | 9.10 | 14.60 | 63.50 |" in report
    assert "- Stage 3 on Wiki: -0.70 (-7.14%)" in report
    assert "- Stage 3 on the downstream mean: +2.00 points" in report
    assert "- Stages 1–3 against BF16 on the downstream mean: -6.00 points" in report
    assert ("- Stages 1–2 perplexity, main run before Stage 3 / saved transforms reloaded: "
            "Wiki 9.80 / 9.81; C4 15.40 / 15.39") in report
    assert report.rstrip().endswith("## Checks\n\n- none")
    assert "99.00" not in report and "| 1.00 |" not in report


def test_report_shows_unfinished_parts_and_flags_inconsistencies() -> None:
    report = _report({})
    assert "| ADC-Quant, Stages 1–3 | — | — |" in report
    assert "- the main run has not finished: no Stages 1–3 row" in report
    assert "- the Stages 1–2 evaluation has not finished: no Stages 1–2 downstream" in report
    assert "- the BF16 reference has not finished" in report

    # Only the Stages 1-2 evaluation has finished: its perplexity fills the row.
    partial = {name: RUNS[name] for name in ("llama32_3b_midpoint_seed42_stages12",)}
    assert "| ADC-Quant, Stages 1–2 | 9.81 | 15.39 | 61.50 |" in _report(partial)

    drifted = dict(RUNS)
    drifted["llama32_3b_midpoint_seed42"] = {
        **RUNS["llama32_3b_midpoint_seed42"],
        "ppl_adc_prelora_wikitext2": 10.50, "ppl_adc_wikitext2": 10.90,
    }
    report = _report(drifted)
    assert ("- Stages 1–2 Wiki perplexity differs between the main run (10.50) and the "
            "evaluation of the saved transforms (9.81)") in report
    assert "- Stage 3 raised the Wiki perplexity" in report

    assert "**Smoke run:**" in _report(RUNS, suffix="_smoke")


def test_headline_and_latex_rows() -> None:
    headline = two_gpu.build_headline(RUNS, "llama32_3b", "midpoint", 42)
    assert headline == (
        "llama32_3b_midpoint_seed42: BF16 Wiki 6.98 C4 10.58 Avg 69.50% | "
        "Stages 1-2 Wiki 9.80 C4 15.40 Avg 61.50% | Stages 1-3 Wiki 9.10 C4 14.60 Avg 63.50%"
    )
    assert two_gpu.build_headline({}, "llama32_3b", "midpoint", 42).endswith(
        "Stages 1-3 Wiki — C4 — Avg —"
    )

    latex = two_gpu.build_latex(RUNS, "llama32_3b", "Llama-3.2-3B", "midpoint", 42)
    assert r"\multicolumn{12}{@{}l}{\emph{Llama-3.2-3B}}\\" in latex
    assert f"{'BF16 reference':<26} & 6.98 & 10.58 & 69.50" in latex
    assert f"{'ADC-Quant, Stages 1--2':<26} & 9.80 & 15.40 & 61.50" in latex
    assert (f"{'ADC-Quant, Stages 1--3':<26} & " + r"\textbf{9.10} & \textbf{14.60} & 63.50") in latex
    assert latex.rstrip().endswith(r"& \textbf{63.50} \\")
    assert "---" in two_gpu.build_latex({}, "llama32_3b", "Llama-3.2-3B", "midpoint", 42)
