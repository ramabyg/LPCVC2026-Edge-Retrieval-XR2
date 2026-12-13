"""Dump one sliced transformer block as JSON: every op, in graph order, with the
precision its activation inputs arrive in and whether its output gets quantized.

Feeds the FP32-vs-INT8 block diagram. Same reading rule as trace_precision.py:
an input is int8 only if it comes out of a DequantizeLinear.

    python diagnostics/block_precision_json.py <block.onnx> > block.json
"""
import json
import sys

import onnx

model = onnx.load(sys.argv[1], load_external_data=False)
g = model.graph
init = {i.name for i in g.initializer}
prod = {o: n for n in g.node for o in n.output}
cons = {}
for n in g.node:
    for t in n.input:
        cons.setdefault(t, []).append(n)

QDQ = {"QuantizeLinear", "DequantizeLinear"}
MOVE = {"Reshape", "Transpose", "Squeeze", "Unsqueeze", "Gather", "Concat", "Shape", "Slice"}


def source(t):
    """Return (kind, producer op name) for an input tensor."""
    if t in init:
        return "const", None
    p = prod.get(t)
    if p is None:
        return "input", None
    if p.op_type == "Constant":
        return "const", None
    if p.op_type == "DequantizeLinear":
        q = prod.get(p.input[0])
        if q is None or q.input[0] in init:
            return "w8", None                    # int8 weight
        # walk back through Q to the real producer
        real = prod.get(q.input[0])
        return "a8", real.name if real else None  # int8 activation
    return "f32", p.name


ops = []
for n in g.node:
    if n.op_type in QDQ or n.op_type == "Constant":
        continue
    ins = []
    for t in n.input:
        if not t:
            continue
        kind, src = source(t)
        ins.append({"kind": kind, "from": src})
    out_q = any(c.op_type == "QuantizeLinear" for c in cons.get(n.output[0], []))
    acts = [i for i in ins if i["kind"] in ("a8", "f32", "input")]
    ops.append({
        "name": n.name,
        "op": n.op_type,
        "move": n.op_type in MOVE,
        "ins": ins,
        "outQ": out_q,
        "int8": bool(acts) and all(i["kind"] == "a8" for i in acts),
    })

n_q = sum(n.op_type == "QuantizeLinear" for n in g.node)
n_dq = sum(n.op_type == "DequantizeLinear" for n in g.node)
json.dump({"ops": ops, "q": n_q, "dq": n_dq}, sys.stdout, indent=1)
