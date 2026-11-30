#!/usr/bin/env python3
"""Combine FlatQuant Stage A parts trained on disjoint layer subsets.

The runner's --fq_stage_a_layers trains Stage A for a subset of the decoder
layers and saves flat_quant_transforms_stage_a_part.pt. Without propagated
inputs a layer's Stage A depends on full-precision activations only, so the
parts can be trained by separate processes (one per GPU) and merged:

    python3 -m ADC.llama.merge_flatquant_stage_a \\
        --parts part0/flat_quant_transforms_stage_a_part.pt \\
                part1/flat_quant_transforms_stage_a_part.pt \\
        --output run/flat_quant_transforms_stage_a.pt

The output is a regular Stage A transforms file for --fq_start_stage_b_from.
The parts must come from the same run settings and cover every layer once.
"""

import argparse

from ADC.llama.core.flat_quant import merge_flat_transform_parts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--parts", nargs="+", required=True,
                        help="Stage A part files (flat_quant_transforms_stage_a_part.pt)")
    parser.add_argument("--output", required=True,
                        help="Merged Stage A transforms file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = merge_flat_transform_parts(args.parts, args.output)
    for part in metadata["parts"]:
        indices = part["layer_indices"]
        print(f"layers {indices[0]}-{indices[-1]} ({len(indices)}) from {part['path']}")
    print(f"merged {metadata['num_layers']} layers into {args.output}")


if __name__ == "__main__":
    main()
