"""Fuse learned voice banks, two-head controller and acoustic graph into one ONNX file."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh
from safetensors.numpy import load_file

from sopro.acoustic import VOICES
from train.assets import RUN, prepare
from train.style import SOURCES, table


def patch(weights, banks, strength, *, fused):
    model = onnx.load(RUN / "kokoro-v1.0.onnx")
    graph = model.graph
    prefix = []

    def const(k, value):
        k = "sopro/" + k
        a = np.asarray(value)
        if a.dtype.kind == "f":
            a = a.astype(np.float32)
        graph.initializer.append(nh.from_array(a, name=k))
        return k

    def op(kind, out, *inputs, **kwargs):
        out = "sopro/" + out
        prefix.append(h.make_node(kind, list(inputs), [out], name=out, **kwargs))
        return out

    if fused:
        graph.input.remove(next(x for x in graph.input if x.name == "style"))
        graph.input.extend(
            [
                h.make_tensor_value_info("speaker", T.INT64, [1]),
                h.make_tensor_value_info("features", T.FLOAT, [8, 15]),
            ]
        )
        seq = op("Shape", "length", "tokens", start=1)
        index = op("Sub", "style_index", seq, const("offset", [3]))
        chosen = op("Gather", "bank", const("voices", banks), "speaker", axis=0)
        style = op("Gather", "row", chosen, index, axis=1)
        prefix.append(
            h.make_node("Reshape", [style, const("style_shape", [1, 256])], ["style"])
        )
        for k, v in weights.items():
            if k != "center":
                const(k, v)
        x = op(
            "Div",
            "normalized",
            op("Sub", "centered", "features", "sopro/mean"),
            "sopro/scale",
        )
        x = op("Clip", "input", x, const("low", -3.0), const("high", 3.0))

        def layer(x, key):
            return op(
                "Add",
                "layer" + key,
                op("MatMul", "project" + key, x, "sopro/w" + key),
                "sopro/b" + key,
            )

        first = op("Tanh", "first", layer(x, "0"))
        zero = const("pad", np.zeros((1, 32)))
        left = op("Gather", "left", first, const("prev", np.arange(7)), axis=0)
        right = op("Gather", "right", first, const("next", np.arange(1, 8)), axis=0)
        context = op(
            "Concat",
            "window",
            op("Concat", "prev_ctx", zero, left, axis=0),
            first,
            op("Concat", "next_ctx", right, zero, axis=0),
            axis=1,
        )
        hidden = op("Add", "hidden", first, op("Tanh", "second", layer(context, "1")))
        axis = const("time", [0])
        pitch = layer(hidden, "p")
        pitch = op(
            "Sub",
            "relative",
            pitch,
            op("ReduceMean", "mean_pitch", pitch, axis, keepdims=1),
        )
        s = op("Gather", "strength", const("mix", strength), "speaker", axis=0)

        def scaled(value, name, scale, limit):
            v = op(
                "Mul",
                name + "_delta",
                op("Mul", name + "_weighted", value, s),
                const(name + "_scale", scale),
            )
            return op(
                "Clip",
                name + "_safe",
                v,
                const(name + "_min", -limit),
                const(name + "_max", limit),
            )

        graph.input.append(h.make_tensor_value_info("performance", T.FLOAT, [8, 1]))
        delta = op("Add", "expressive", scaled(pitch, "pitch", 3.0, 1.5), "performance")
        delta = op(
            "Clip", "limited", delta, const("floor", -3.0), const("ceiling", 3.0)
        )
        gain = op(
            "Exp",
            "pitch_mult",
            op("Mul", "st_to_ln", delta, const("factor", np.log(2) / 12)),
        )
        gain = op("Reshape", "gain", gain, const("grid", [1, 1, 8]))
        rate = layer(op("ReduceMean", "pool", hidden, axis, keepdims=0), "d")
        speed = op(
            "Mul",
            "speed",
            "speed",
            op("Exp", "tempo", scaled(rate, "pace", -0.2, 0.07)),
        )
        for node in graph.node:
            for i, key in enumerate(node.input):
                if key == "speed":
                    node.input[i] = speed
        for node in reversed(prefix):
            graph.node.insert(0, node)
    else:
        graph.input.append(h.make_tensor_value_info("pitch_gain", T.FLOAT, [1, 1, 8]))
        gain = "pitch_gain"

    # Hook the predictor before its two consumers, excitation and decoder.
    i = next(i for i, n in enumerate(graph.node) if n.name == "/encoder/F0_proj/Conv")
    src = graph.node[i].output[0]
    graph.node[i].output[0] = "sopro/raw_f0"
    for j, n in enumerate(
        [
            h.make_node("Shape", ["sopro/raw_f0"], ["sopro/pitch_shape"]),
            h.make_node(
                "Resize",
                [gain, "", "", "sopro/pitch_shape"],
                ["sopro/curve"],
                mode="linear",
                coordinate_transformation_mode="half_pixel",
            ),
            h.make_node("Mul", ["sopro/raw_f0", "sopro/curve"], [src]),
        ]
    ):
        graph.node.insert(i + j + 1, n)
    model.producer_name = "Vogal Lab / Sopro"
    model.doc_string = "Adapted from the Kokoro-82M v1 ONNX graph. See NOTICE."
    onnx.checker.check_model(model)
    return model


def export():
    prepare()
    selections = json.loads((RUN / "selected.json").read_text())
    weights = load_file(RUN / "contour.safetensors")
    source = np.load(RUN / "voices-v1.0.bin")
    banks = []
    for v in VOICES:
        matrix = np.stack([source[n].squeeze(1) for n in SOURCES[v]])
        banks.append(table(matrix, np.array(selections[v]["weights"])))
    model = patch(
        weights,
        np.stack(banks),
        np.array([selections[v]["strength"] for v in VOICES]),
        fused=True,
    )
    out = Path("artifacts/sopro.onnx")
    out.parent.mkdir(exist_ok=True)
    onnx.save(model, out)
    with out.open("rb") as f:
        print("sha256", hashlib.file_digest(f, "sha256").hexdigest())


if __name__ == "__main__":
    export()
