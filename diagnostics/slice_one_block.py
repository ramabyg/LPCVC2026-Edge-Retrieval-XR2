"""Cut one ResidualAttentionBlock out of a QDQ ONNX so it can be opened in Netron.

The full image encoder is 346 MB and ~1200 nodes — Netron will render it, but a
transformer is 12 identical blocks and you only ever need to read one. This
extracts a single block into a few-MB file that opens instantly.

    python diagnostics/slice_one_block.py exported_onnx/image_encoder_int8_aimet_defscope.onnx
    netron diagnostics/<name>_block.onnx
"""
import os
import sys
import onnx
import onnx.utils

src = sys.argv[1]
block = sys.argv[2] if len(sys.argv) > 2 else "2"   # ln index that starts the block

model = onnx.load(src)
g = model.graph
prod = {o: n for n in g.node for o in n.output}
byname = {n.name: n for n in g.node}

# A block runs from the tensor entering layer_norm_<N> to the output of the
# residual Add that closes the attention half two LayerNorms later.
start_node = byname[f"node_layer_norm_{block}"]
start_tensor = start_node.input[0]

# walk forward to the next-but-one LayerNormalization; its input is our output
lns = [n for n in g.node if n.op_type == "LayerNormalization"]
order = {n.name: i for i, n in enumerate(g.node)}
later = sorted((n for n in lns if order[n.name] > order[start_node.name]),
               key=lambda n: order[n.name])
end_tensor = later[1].input[0] if len(later) > 1 else g.output[0].name

dst = os.path.join("diagnostics",
                   os.path.basename(src).replace(".onnx", f"_block{block}.onnx"))
onnx.utils.extract_model(src, dst, [start_tensor], [end_tensor],
                         check_model=False)
print(f"input  tensor: {start_tensor}")
print(f"output tensor: {end_tensor}")
print(f"wrote {dst}  ({os.path.getsize(dst)/1e6:.1f} MB)")
