# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "onnx==1.23.2",
#   "onnxruntime==1.32.0",
#   "numpy",
# ]
# ///
"""Rewrites the large-kernel convolutions of the RTMW-m head so the Unity Inference Engine runs them about 5 ms faster on the GPU.

The head has three 7x7 convolutions on 8x6 and 16x12 maps with up to 768 input channels. They have few outputs and a reduction of up to
768 x 49 values per output, so the GPUCompute backend runs long serial loops on few threads (5.7 of RTMW's 8 ms for any batch size on
an RTX 5090, MirageModelBenchmark). This script splits the reduction over the input channels (split-K): a grouped convolution with
G groups computes G partial sums per output channel in one dispatch, a ReduceSum adds them and an Add applies the bias. The result is
the same convolution up to the order of the float additions.

Usage (from the repository root; uv installs the pinned dependencies):
    uv run Models/Pose/split_rtmw_convs.py [--model PATH] [--groups 16] [--min-reduction 4096]

The model is rewritten in place (fetch_rtmw_onnx.py restores the original). Running it again changes nothing: split convolutions are
grouped and no longer match. The script checks the rewritten graph with onnxruntime against the original on random crops (largest
absolute SimCC difference and equal keypoint maxima).
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper, shape_inference

DEFAULT_MODEL = (
    Path(__file__).resolve().parents[2]
    / "MIRAGE Unity/Assets/Resources/Models/Pose/rtmw-m_wholebody_256x192.onnx"
)


def split_convolutions(
    model: onnx.ModelProto, groups: int, min_reduction: int
) -> list[str]:
    graph = model.graph
    inferred = shape_inference.infer_shapes(model)
    shapes = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in list(inferred.graph.value_info) + list(inferred.graph.output)
    }
    initializers = {i.name: i for i in graph.initializer}
    split = []
    for index, node in reversed(list(enumerate(graph.node))):
        if node.op_type != "Conv" or node.input[1] not in initializers:
            continue
        attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        weight = numpy_helper.to_array(initializers[node.input[1]])
        out_channels, in_channels, kernel_h, kernel_w = weight.shape
        if (
            attributes.get("group", 1) != 1
            or in_channels * kernel_h * kernel_w < min_reduction
            or in_channels % groups
        ):
            continue
        output_shape = shapes.get(node.output[0])
        if not output_shape or 0 in output_shape[1:]:
            raise SystemExit(f"{node.name}: unknown output shape")
        channels = in_channels // groups
        # Group g: input channels [g * channels, (g + 1) * channels) -> output channels [g * out, (g + 1) * out)
        grouped = np.concatenate(
            [weight[:, g * channels : (g + 1) * channels] for g in range(groups)],
            axis=0,
        )
        prefix = f"{node.name}_split{groups}"
        graph.initializer.append(
            numpy_helper.from_array(grouped.astype(weight.dtype), f"{prefix}_weight")
        )
        graph.initializer.append(
            numpy_helper.from_array(
                np.array(
                    [0, groups, out_channels, output_shape[2], output_shape[3]],
                    dtype=np.int64,
                ),
                f"{prefix}_shape",
            )
        )
        new_attributes = dict(attributes, group=groups)
        nodes = [
            helper.make_node(
                "Conv",
                [node.input[0], f"{prefix}_weight"],
                [f"{prefix}_partial"],
                name=prefix,
                **new_attributes,
            ),
            helper.make_node(
                "Reshape",
                [f"{prefix}_partial", f"{prefix}_shape"],
                [f"{prefix}_parts"],
                name=f"{prefix}_reshape",
            ),
            helper.make_node(
                "ReduceSum",
                [f"{prefix}_parts"],
                [f"{prefix}_sum" if len(node.input) > 2 else node.output[0]],
                name=f"{prefix}_sum",
                axes=[1],
                keepdims=0,
            ),
        ]
        if len(node.input) > 2:
            bias = numpy_helper.to_array(initializers[node.input[2]]).reshape(
                1, out_channels, 1, 1
            )
            graph.initializer.append(numpy_helper.from_array(bias, f"{prefix}_bias"))
            nodes.append(
                helper.make_node(
                    "Add",
                    [f"{prefix}_sum", f"{prefix}_bias"],
                    [node.output[0]],
                    name=f"{prefix}_bias",
                )
            )
        del graph.node[index]
        for offset, new_node in enumerate(nodes):
            graph.node.insert(index + offset, new_node)
        split.append(
            f"{node.name} ({in_channels}x{kernel_h}x{kernel_w} -> {out_channels}, map {output_shape[2]}x{output_shape[3]})"
        )
    used = {name for n in graph.node for name in n.input}
    for initializer in [i for i in graph.initializer if i.name not in used]:
        graph.initializer.remove(initializer)
    return split


def compare(original: bytes, rewritten: bytes) -> None:
    rng = np.random.default_rng(0)
    crops = rng.standard_normal((4, 3, 256, 192)).astype(np.float32)
    a = ort.InferenceSession(original, providers=["CPUExecutionProvider"]).run(
        None, {"input": crops}
    )
    b = ort.InferenceSession(rewritten, providers=["CPUExecutionProvider"]).run(
        None, {"input": crops}
    )
    for name, x, y in zip(("simcc_x", "simcc_y"), a, b, strict=True):
        diff = float(np.abs(x - y).max())
        same = float((x.argmax(-1) == y.argmax(-1)).mean())
        print(
            f"{name}: largest difference {diff:.2e} (values up to {float(np.abs(x).max()):.2f}), equal maxima {100 * same:.2f}%"
        )
        if diff > 1e-3 * max(1.0, float(np.abs(x).max())) or same < 0.999:
            raise SystemExit("the rewritten model differs from the original")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--groups", type=int, default=16)
    parser.add_argument(
        "--min-reduction",
        type=int,
        default=4096,
        help="split convolutions with at least this many inputs per output",
    )
    args = parser.parse_args()
    original = args.model.read_bytes()
    model = onnx.load_from_string(original)
    split = split_convolutions(model, args.groups, args.min_reduction)
    if not split:
        print(f"{args.model.name}: no convolution to split (already split?)")
        return
    onnx.checker.check_model(model)
    rewritten = model.SerializeToString()
    compare(original, rewritten)
    args.model.write_bytes(rewritten)
    print(
        f"{args.model.name}: split {len(split)} convolutions into {args.groups} groups: "
        + "; ".join(split)
    )


if __name__ == "__main__":
    main()
