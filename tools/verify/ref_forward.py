"""Independent float64 forward pass (qwen2 / qwen3 / llama / glm4) using gguf-py's weight decoding.
Usage: ref_forward.py model.gguf ids.txt out.npy [last_k]
With last_k, only the logits of the last last_k positions are written (long prompts)."""
import sys
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

r = GGUFReader(sys.argv[1])
ids = [int(v) for v in open(sys.argv[2]).read().split()]
T = {t.name: t for t in r.tensors}

def meta(k):
    f = r.fields[k]
    return f.parts[f.data[0]].item() if len(f.data) == 1 else None

def text(k):
    f = r.fields[k]
    return bytes(f.parts[f.data[0]]).decode()

A = text("general.architecture")
assert A in ("qwen2", "qwen3", "llama", "glm4"), A
L, d = meta(f"{A}.block_count"), meta(f"{A}.embedding_length")
H = meta(f"{A}.attention.head_count")
Hkv = meta(f"{A}.attention.head_count_kv") if f"{A}.attention.head_count_kv" in r.fields else H
eps = meta(f"{A}.attention.layer_norm_rms_epsilon")
base = meta(f"{A}.rope.freq_base") if f"{A}.rope.freq_base" in r.fields else 10000.0
# Qwen3 states the head size; its n_head * head_dim need not equal d_model.
hd = meta(f"{A}.attention.key_length") if f"{A}.attention.key_length" in r.fields else d // H
hd_v = meta(f"{A}.attention.value_length") if f"{A}.attention.value_length" in r.fields else hd
assert hd_v == hd, "value_length != key_length is not supported"
rdims = meta(f"{A}.rope.dimension_count") if f"{A}.rope.dimension_count" in r.fields else hd
scale = 1.0
if f"{A}.rope.scaling.factor" in r.fields and text(f"{A}.rope.scaling.type") == "linear":
    scale = 1.0 / meta(f"{A}.rope.scaling.factor")
elif f"{A}.rope.scale_linear" in r.fields:
    scale = 1.0 / meta(f"{A}.rope.scale_linear")
neox = A in ("qwen2", "qwen3")
print(f"{A}: layers {L}, d_model {d}, heads {H}/{Hkv} x {hd}, rope {'neox' if neox else 'pairs'} over {rdims}/{hd} dims, pos scale {scale:g}", flush=True)

def W(name):
    t = T[name]
    a = dequantize(t.data, t.tensor_type).astype(np.float64)
    return a.reshape([int(v) for v in reversed(t.shape)])

def rms(x, w):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w

def rope(x, n_heads):  # x: [n, n_heads*hd]; rotates the first rdims of each head
    n = x.shape[0]
    x = x.reshape(n, n_heads, hd).copy()
    half = rdims // 2
    inv = base ** (-2.0 * np.arange(half) / rdims)
    ang = (np.arange(n) * scale)[:, None] * inv[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    if neox:  # pairs (i, i + rdims/2)
        ia, ib = np.arange(half), np.arange(half) + half
    else:  # pairs (2i, 2i + 1)
        ia, ib = 2 * np.arange(half), 2 * np.arange(half) + 1
    a, b = x[..., ia].copy(), x[..., ib].copy()
    x[..., ia], x[..., ib] = a * c - b * s, a * s + b * c
    return x.reshape(n, n_heads * hd)


def bias(name):
    return W(name) if name in T else 0.0

def W_rows(name, lo, hi):
    t = T[name]
    return dequantize(t.data[lo:hi], t.tensor_type).astype(np.float64).reshape(hi - lo, int(t.shape[0]))

x = np.stack([W_rows("token_embd.weight", i, i + 1)[0] for i in ids])
n = len(ids)
mask = np.triu(np.full((n, n), -np.inf), 1)
for l in range(L):
    p = f"blk.{l}."
    h = rms(x, W(p + "attn_norm.weight"))
    q = h @ W(p + "attn_q.weight").T + bias(p + "attn_q.bias")
    k = h @ W(p + "attn_k.weight").T + bias(p + "attn_k.bias")
    v = h @ W(p + "attn_v.weight").T + bias(p + "attn_v.bias")
    if p + "attn_q_norm.weight" in T:  # Qwen3: RMSNorm over each head's query / key before RoPE
        q = rms(q.reshape(n, H, hd), W(p + "attn_q_norm.weight")).reshape(n, H * hd)
        k = rms(k.reshape(n, Hkv, hd), W(p + "attn_k_norm.weight")).reshape(n, Hkv * hd)
    q, k = rope(q, H), rope(k, Hkv)
    out = np.zeros((n, H * hd))
    for hh in range(H):
        kv = hh // (H // Hkv)
        qh, kh, vh = q[:, hh*hd:(hh+1)*hd], k[:, kv*hd:(kv+1)*hd], v[:, kv*hd:(kv+1)*hd]
        sc = qh @ kh.T / np.sqrt(hd) + mask
        sc = np.exp(sc - sc.max(axis=1, keepdims=True))
        out[:, hh*hd:(hh+1)*hd] = (sc / sc.sum(axis=1, keepdims=True)) @ vh
    o = out @ W(p + "attn_output.weight").T
    if p + "post_attention_norm.weight" in T:
        o = rms(o, W(p + "post_attention_norm.weight"))
    x = x + o
    h = rms(x, W(p + "ffn_norm.weight"))
    if p + "ffn_gate.weight" in T:
        g, u = h @ W(p + "ffn_gate.weight").T, h @ W(p + "ffn_up.weight").T
    else:  # GLM-4: fused [gate; up]
        gu = h @ W(p + "ffn_up.weight").T
        g, u = gu[:, :gu.shape[1] // 2], gu[:, gu.shape[1] // 2:]
    o = (g / (1 + np.exp(-g)) * u) @ W(p + "ffn_down.weight").T
    if p + "post_ffw_norm.weight" in T:
        o = rms(o, W(p + "post_ffw_norm.weight"))
    x = x + o
if len(sys.argv) > 4:
    x = x[-int(sys.argv[4]):]
x = rms(x, W("output_norm.weight"))
out_name = "output.weight" if "output.weight" in T else "token_embd.weight"
vocab = int(T[out_name].shape[1])
logits = np.concatenate([x @ W_rows(out_name, lo, min(lo + 16384, vocab)).T for lo in range(0, vocab, 16384)], axis=1)
np.save(sys.argv[3], logits)
print("ref logits", logits.shape)
