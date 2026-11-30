"""Compares neoncoder's view of a GGUF file against the independent gguf-py reader."""
import sys
import numpy as np
from gguf import GGUFReader, GGMLQuantizationType, GGML_QUANT_SIZES, GGUFValueType
from gguf.quants import dequantize

model, out = sys.argv[1], sys.argv[2]
r = GGUFReader(model)
fails = 0

def check(ok, msg):
    global fails
    if not ok:
        fails += 1
        print("MISMATCH:", msg)

# Tensor table
ours = {}
for line in open(f"{out}/tensors.tsv"):
    name, typ, shape, off, nb = line.rstrip("\n").split("\t")
    ours[name] = (int(typ), tuple(int(v) for v in shape.split(",")), int(off), int(nb))
check(len(ours) == len(r.tensors), f"tensor count {len(ours)} vs {len(r.tensors)}")
sized = {int(line.split()[0]) for line in open(f"{out}/types.tsv")}
unsized = 0
for t in r.tensors:
    o = ours.get(t.name)
    ref = (int(t.tensor_type), tuple(int(v) for v in t.shape), int(t.data_offset), int(t.n_bytes))
    if o is not None and o[0] not in sized:
        # neoncoder deliberately reports size 0 for types it doesn't implement
        unsized += 1
        ref = ref[:3] + (0,)
    check(o == ref, f"tensor {t.name}: ours {o} vs gguf-py {ref}")
print(f"tensors: {len(r.tensors)} compared (name, type, shape, file offset, byte size)"
      + (f"; {unsized} of a type neoncoder doesn't implement (size not compared)" if unsized else ""))

# Metadata
def fnv(data, h=1469598103934665603):
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h

ours_kv = {}
for line in open(f"{out}/kv.tsv"):
    k, typ, val = line.rstrip("\n").split("\t")
    ours_kv[k] = (int(typ), val)
nref = sum(1 for k in r.fields if not k.startswith("GGUF."))
check(len(ours_kv) == nref, f"kv count {len(ours_kv)} vs {nref}")
for name, field in r.fields.items():
    if name.startswith("GGUF."):
        continue
    t0 = field.types[0]
    if t0 == GGUFValueType.ARRAY:
        et = field.types[1]
        items = [field.parts[i] for i in field.data]
        if et == GGUFValueType.STRING:
            h = 1469598103934665603
            for it in items:
                h ^= fnv(bytes(it))
                h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        else:
            h = fnv(b"".join(bytes(np.asarray(it).tobytes()) for it in items))
        ref = (int(t0), f"{int(et)}:{len(items)}:{h:016x}")
    else:
        ref = (int(t0), bytes(field.parts[field.data[0]]).hex())
    check(ours_kv.get(name) == ref, f"kv {name}: ours {ours_kv.get(name)} vs gguf-py {ref}")
print(f"metadata: {len(ours_kv)} keys compared (type and exact value bytes; arrays by content hash)")

# Block size table
for line in open(f"{out}/types.tsv"):
    t, blk, nbytes = (int(v) for v in line.split())
    ref = GGML_QUANT_SIZES[GGMLQuantizationType(t)]
    check((blk, nbytes) == tuple(ref), f"type {t}: ours {(blk, nbytes)} vs gguf-py {tuple(ref)}")
print("type table: block sizes match gguf-py")

# Kernels on real weights vs gguf-py's own decoding, in float64
picked = [l.strip() for l in open(f"{out}/matvec.txt") if l.strip()]
worst_f, worst_q = 0.0, 0.0
for t in r.tensors:
    if t.name not in picked:
        continue
    rows, cols = int(t.shape[1]), int(t.shape[0])
    keep = min(rows, 8192)  # large tensors: compare the first rows only, to bound memory
    W = dequantize(t.data[:keep], t.tensor_type).astype(np.float64).reshape(keep, cols)
    blob = np.fromfile(f"{out}/{t.name}.bin", dtype=np.float32)
    x = blob[:cols].astype(np.float64)
    y_f32, y_i8 = blob[cols:cols + keep], blob[cols + rows:cols + rows + keep]
    exact = W @ x
    rel = lambda y: float(np.sqrt(np.mean((y - exact) ** 2) / np.mean(exact ** 2)))
    worst_f, worst_q = max(worst_f, rel(y_f32)), max(worst_q, rel(y_i8))
    print(f"  {t.name:28s} {rows:6d}x{cols:<5d} fp32 path rel RMS {rel(y_f32):.2e}   int8 path {rel(y_i8):.2e}")
    check(rel(y_f32) < 1e-5, f"{t.name}: fp32 path disagrees with gguf-py decoding")
    check(rel(y_i8) < 2e-2, f"{t.name}: int8 path error too high")
print(f"matvec: {len(picked)} real weight tensors; worst rel RMS fp32 {worst_f:.2e}, int8 {worst_q:.2e}")

print("ALL MATCH" if fails == 0 else f"{fails} MISMATCHES")
sys.exit(1 if fails else 0)
