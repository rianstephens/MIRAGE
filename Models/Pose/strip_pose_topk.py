"""Remove the TopK tail of an end-to-end YOLO26 pose ONNX, in place.

The end-to-end export (output0: 1 x 300 x 57) ends in TopK and GatherElements nodes that rank the 8400 anchors of the
one-to-one head. Inference Engine's GPU TopK takes about 15 of the 19 ms the whole model needs on an RTX 5090
(MirageModelBenchmark). This script keeps the graph up to the one-to-one rows (1 x 8400 x 56: x1, y1, x2, y2, score,
17 x (x, y, visibility)) and names that output "one2one_rows". PoseRunner then reads all rows back and ranks them on
the CPU (CandidateSelector). Running it again on a cut model does nothing.

Usage: uv run --with onnx python Models/Pose/strip_pose_topk.py [path]
Default path: MIRAGE Unity/Assets/Resources/Models/Pose/yolo26n-pose.onnx
"""

import sys
from pathlib import Path

import onnx
from onnx.utils import Extractor

OUTPUT = "one2one_rows"
ROWS = 5 + 17 * 3


def find_rows_tensor(model: onnx.ModelProto) -> str:
    """The input of the first TopK's score branch: the (1, anchors, 56) transpose of the one-to-one head."""
    producers = {out: node for node in model.graph.node for out in node.output}
    topk = next(node for node in model.graph.node if node.op_type == "TopK")
    node = producers[topk.input[0]]
    while node.op_type != "Transpose":
        node = producers[node.input[0]]
    return node.output[0]


def main() -> None:
    default = (
        Path(__file__).resolve().parents[2]
        / "MIRAGE Unity/Assets/Resources/Models/Pose/yolo26n-pose.onnx"
    )
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    model = onnx.load(path)
    if model.graph.output[0].name == OUTPUT:
        print(f"{path.name}: already cut ({OUTPUT})")
        return
    if not any(node.op_type == "TopK" for node in model.graph.node):
        sys.exit(f"{path.name}: no TopK node; this is not an end-to-end export")
    rows = find_rows_tensor(model)
    cut = Extractor(model).extract_model([i.name for i in model.graph.input], [rows])
    for node in cut.graph.node:
        node.output[:] = [OUTPUT if o == rows else o for o in node.output]
    cut.graph.output[0].name = OUTPUT
    dims = [d.dim_value for d in cut.graph.output[0].type.tensor_type.shape.dim]
    if dims[-1] != ROWS:
        sys.exit(f"{path.name}: unexpected rows {dims}, expected (1, anchors, {ROWS})")
    cut.metadata_props.extend(model.metadata_props)
    onnx.checker.check_model(cut)
    onnx.save(cut, path)
    print(f"{path.name}: cut before TopK, output {OUTPUT} {dims}")


if __name__ == "__main__":
    main()
