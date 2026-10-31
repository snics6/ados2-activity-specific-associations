"""ONNX helpers for gen3: FP16 conversion and fusing image pre/post-processing into a network.

Fusing moves the per-crop work off the CPU: the fused network takes uint8 BGR crops (N, H, W, 3)
and does BGR -> RGB, (pixel - mean) / std and NHWC -> NCHW on the GPU; for SimCC pose networks
it also returns only argmax and max over the bins of each output instead of the full vectors
(a 64-crop RTMW batch would otherwise copy 45 MB back to the host).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def toposort(graph: onnx.GraphProto) -> None:
    """Reorder graph.node so that every node comes after the producers of its inputs."""
    known = {i.name for i in graph.input} | {i.name for i in graph.initializer} | {""}
    nodes, ordered = list(graph.node), []
    while nodes:
        rest = []
        for n in nodes:
            if all(i in known for i in n.input):
                ordered.append(n)
                known.update(n.output)
            else:
                rest.append(n)
        if len(rest) == len(nodes):
            raise ValueError("graph has a cycle or an undefined input")
        nodes = rest
    del graph.node[:]
    graph.node.extend(ordered)


def prepend_image_preprocessing(model: onnx.ModelProto, mean, std, bgr_to_rgb: bool = True) -> None:
    """Replace the float NCHW input by a uint8 NHWC BGR input named 'image'."""
    g = model.graph
    old = g.input[0]
    h, w = (d.dim_value for d in old.type.tensor_type.shape.dim[2:])
    g.input.remove(old)
    g.input.insert(0, helper.make_tensor_value_info("image", TensorProto.UINT8, ["batch", h, w, 3]))
    g.initializer.extend([
        numpy_helper.from_array(np.array([2, 1, 0], np.int64), "pp_bgr2rgb"),
        numpy_helper.from_array(np.asarray(mean, np.float32).reshape(1, 1, 1, 3), "pp_mean"),
        numpy_helper.from_array(np.asarray(std, np.float32).reshape(1, 1, 1, 3), "pp_std"),
    ])
    x = "pp_f"
    nodes = [helper.make_node("Cast", ["image"], [x], to=TensorProto.FLOAT)]
    if bgr_to_rgb:
        nodes.append(helper.make_node("Gather", [x, "pp_bgr2rgb"], ["pp_rgb"], axis=3))
        x = "pp_rgb"
    nodes += [helper.make_node("Sub", [x, "pp_mean"], ["pp_c"]),
              helper.make_node("Div", ["pp_c", "pp_std"], ["pp_n"]),
              helper.make_node("Transpose", ["pp_n"], [old.name], perm=[0, 3, 1, 2])]
    g.node.extend(nodes)


def fuse_simcc_model(src: str | Path, dst: str | Path, mean, std, fp16: bool = True) -> Path:
    """RTMPose/RTMW SimCC network -> uint8 image input; outputs <name>_argmax (int64) and <name>_max (float)."""
    m = onnx.load(str(src))
    if fp16:
        from onnxruntime.transformers import float16
        m = float16.convert_float_to_float16(m, keep_io_types=True)
    prepend_image_preprocessing(m, mean, std)
    g = m.graph
    outs = [(o.name, [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim]) for o in g.output]
    del g.output[:]
    for name, shape in outs:
        g.node.extend([helper.make_node("ArgMax", [name], [name + "_argmax"], axis=2, keepdims=0),
                       helper.make_node("ReduceMax", [name], [name + "_max"], axes=[2], keepdims=0)])
        g.output.extend([helper.make_tensor_value_info(name + "_argmax", TensorProto.INT64, ["batch", shape[1]]),
                         helper.make_tensor_value_info(name + "_max", TensorProto.FLOAT, ["batch", shape[1]])])
    toposort(g)
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))
    return Path(dst)
