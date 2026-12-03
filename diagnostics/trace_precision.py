"""Print, for every compute op, whether it actually runs in int8 or in float.

Reading rule this implements
----------------------------
In a QDQ ONNX every edge is float32 EXCEPT the edge between a QuantizeLinear and
its DequantizeLinear — that one edge is genuinely int8. So:

  * an op whose activation input comes FROM a DequantizeLinear runs in int8
  * an op whose activation input comes from any other op runs in FLOAT,
    no matter how many Q/DQ pairs sit elsewhere in the graph

A Q/DQ pair is not "a quantized op". It is a rounding checkpoint. What matters
is which side of it each compute op sits on.

    python diagnostics/trace_precision.py <model.onnx> [--all]
"""
import sys
import onnx

path = sys.argv[1]
show_all = "--all" in sys.argv

model = onnx.load(path)
g = model.graph
init = {i.name for i in g.initializer}
prod = {o: n for n in g.node for o in n.output}
QDQ = {"QuantizeLinear", "DequantizeLinear"}
SKIP = QDQ | {"Constant"}

def origin(t):
    """What produces this tensor, and is it int8-carrying?"""
    if t in init:
        return "const", False
    p = prod.get(t)
    if p is None:
        return "graph input", False
    if p.op_type == "DequantizeLinear":
        s = prod.get(p.input[0])
        if s is not None and s.op_type == "QuantizeLinear" and s.input[0] in init:
            return "int8 weight", True
        return "int8 activation", True
    return f"float {p.op_type}", False

print(f"{'op':22} {'runs in':7}  activation source        weight source")
print("-" * 86)
n_int8 = n_float = 0
for n in g.node:
    if n.op_type in SKIP:
        continue
    acts, weights = [], []
    for t in n.input:
        desc, is_int8 = origin(t)
        (weights if desc in ("const", "int8 weight") else acts).append((desc, is_int8))
    if not acts:
        continue
    runs_int8 = all(is_int8 for _, is_int8 in acts)
    n_int8 += runs_int8
    n_float += not runs_int8
    if not show_all and n.op_type in ("Reshape", "Transpose", "Squeeze",
                                      "Unsqueeze", "Gather", "Concat"):
        continue
    verdict = "int8" if runs_int8 else "FLOAT"
    a = ", ".join(d for d, _ in acts)
    w = ", ".join(d for d, _ in weights) or "-"
    print(f"{n.op_type:22} {verdict:7}  {a:24} {w}")

print("-" * 86)
print(f"compute ops running in int8: {n_int8}    running in float: {n_float}")
print("(data-movement ops hidden; pass --all to show them)")
