"""Write the speech model for the C++ core, the browser and phones as one ONNX file.

    python scripts/export_model.py --out models          # models/pronunciada.onnx

Python runs two files, Ciada's speech model and the add-on (pronunciada/acoustic.py). This joins them, unchanged,
into one graph:

  inputs   x [1, frames, 80] float32 log-mel, x_lens [1] int64
  outputs  log_probs [1, rows, 127], log_probs_len [1], and the inner layers under their names
           (enc0 .. enc5, final) [1, rows, width], float32, on the scale that Python uses

--verify runs the pair and the joined file on the sample recordings and prints the largest difference.
Needs the `onnx` package.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def prefixed(model, prefix: str):
    """The model with this prefix on every name. onnx.compose leaves out the names that the branches of an If
    node read from the graph around them, so those are renamed here."""
    from onnx import compose

    g = model.graph
    outer = {x for n in g.node for x in n.output} | {t.name for t in g.initializer} | {i.name for i in g.input}
    model = compose.add_prefix(model, prefix)
    for node in model.graph.node:
        for branch in (a.g for a in node.attribute if a.HasField("g")):
            for inner in branch.node:
                for i, name in enumerate(inner.input):
                    if name in outer:
                        inner.input[i] = prefix + name
    return model


def join():
    import onnx
    from ciada import models
    from onnx import TensorProto as T
    from onnx import helper, numpy_helper

    from pronunciada.acoustic import LAYERS

    speech = onnx.load(str(models.path("speech")))
    addon = onnx.load(str(ROOT / "pronunciada/data/addon.onnx"))
    for o in addon.opset_import:
        at = next((p for p in speech.opset_import if p.domain == o.domain), None)
        if at is None:
            speech.opset_import.append(o)
        else:             # versions 13 to 17 mean the same for the operators in use; --verify compares the numbers
            assert at.version == o.version or 13 <= o.version <= at.version <= 17, (o.domain, o.version, at.version)
    ir = max(speech.ir_version, addon.ir_version)
    speech, addon = prefixed(speech, "ciada/"), prefixed(addon, "addon/")
    speech.ir_version = addon.ir_version = ir
    # both read the same mel rows
    for node in addon.graph.node:
        for i, name in enumerate(node.input):
            if name == "addon/x":
                node.input[i] = "ciada/x"
    keep = [i for i in addon.graph.input if i.name != "addon/x"]
    del addon.graph.input[:]
    addon.graph.input.extend(keep)
    g, a = speech.graph, addon.graph
    link = {"addon/ciada_layers": "ciada/layers", "addon/ciada_log_probs": "ciada/log_probs"}
    assert {i.name for i in a.input} == set(link)
    for node in a.node:
        for i, name in enumerate(node.input):
            node.input[i] = link.get(name, name)
    g.node.extend(a.node)
    g.initializer.extend(a.initializer)
    const = lambda name, v: (g.initializer.append(numpy_helper.from_array(np.asarray(v), name)), name)[1]
    add = lambda op, inputs, out, **kw: (g.node.append(helper.make_node(op, inputs, [out], name="out/" + out, **kw)), out)[1]
    for node in g.node:
        for i, name in enumerate(node.input):
            node.input[i] = {"ciada/x": "x", "ciada/x_lens": "x_lens"}.get(name, name)
    del g.input[:]
    g.input.extend([helper.make_tensor_value_info("x", T.FLOAT, [1, "frames", 80]),
                    helper.make_tensor_value_info("x_lens", T.INT64, [1])])
    outputs = [helper.make_tensor_value_info("log_probs", T.FLOAT, [1, "rows", 127]),
               helper.make_tensor_value_info("log_probs_len", T.INT64, [1])]
    add("Identity", ["addon/log_probs"], "log_probs")
    add("Gather", [add("Shape", ["addon/log_probs"], "out/shape"), const("out/one", np.array([1], np.int64))], "log_probs_len", axis=0)
    axis = const("out/axis", np.array([2], np.int64))
    for name, (source, first, last, scale) in LAYERS.items():
        part = add("Slice", ["addon/" + source, const(f"out/{name}/first", np.array([first], np.int64)),
                             const(f"out/{name}/last", np.array([last], np.int64)), axis], f"out/{name}/part")
        if source == "layers":                       # stored as whole numbers
            part = add("Cast", [part], f"out/{name}/float", to=T.FLOAT)
        if scale == 1.0:
            add("Identity", [part], name)
        else:
            add("Mul", [part, const(f"out/{name}/scale", np.float32(scale))], name)
        outputs.append(helper.make_tensor_value_info(name, T.FLOAT, [1, "rows", last - first]))
    del g.output[:]
    g.output.extend(outputs)
    del g.value_info[:]
    del speech.metadata_props[:]
    helper.set_model_props(speech, {
        "model_name": "pronunciada", "url": "https://pronunciada.dev", "license": "Apache-2.0",
        "comment": "Ciada's speech model and Pronunciada's add-on in one file; taught by ZIPA (CC BY 4.0, github.com/lingjzhu/zipa)"})
    speech.producer_name = "pronunciada scripts/export_model.py"
    onnx.checker.check_model(speech)
    return speech


def verify(path: Path) -> float:
    import onnxruntime as ort

    from pronunciada.acoustic import LAYERS, AcousticModel
    from pronunciada.audio import fbank, load_audio

    so = ort.SessionOptions()
    so.intra_op_num_threads, so.log_severity_level = 1, 3
    s, m = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"]), AcousticModel(threads=1, embeddings="all")
    names, worst = ["log_probs", "log_probs_len", *LAYERS], 0.0
    for wav in sorted((ROOT / "site/samples").glob("*.mp3")):
        x = fbank(load_audio(str(wav)))
        out = dict(zip(names, s.run(names, {"x": x[None], "x_lens": np.array([len(x)], np.int64)})))
        lp, layers = m.posteriors_from_features(x, return_embeddings=True)
        assert int(out["log_probs_len"][0]) == len(lp), (wav.name, out["log_probs_len"], len(lp))
        d = max([float(np.abs(out["log_probs"][0] - lp).max()), *(float(np.abs(out[k][0] - v).max()) for k, v in layers.items())])
        worst = max(worst, d)
        print(f"{wav.name:24s} {len(lp):5d} rows  largest difference {d:.2g}")
    return worst


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="models", help="folder")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    import onnx

    out = Path(a.out).expanduser() / "pronunciada.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(join(), str(out))
    print(f"{out}  {out.stat().st_size / 1e6:.1f} MB")
    return 0 if not a.verify or verify(out) < 1e-3 else 1


if __name__ == "__main__":
    sys.exit(main())
