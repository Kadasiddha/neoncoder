"""Independent float64 Qwen2 forward pass using gguf-py's weight decoding. Usage: ref.py model ids.txt out.npy"""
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

L, d = meta("qwen2.block_count"), meta("qwen2.embedding_length")
print(f"layers {L}, d_model {d}", flush=True)
H, Hkv = meta("qwen2.attention.head_count"), meta("qwen2.attention.head_count_kv")
eps, base = meta("qwen2.attention.layer_norm_rms_epsilon"), meta("qwen2.rope.freq_base")
hd = d // H

def W(name):
    t = T[name]
    a = dequantize(t.data, t.tensor_type).astype(np.float64)
    return a.reshape([int(v) for v in reversed(t.shape)])

def rms(x, w):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w

def rope(x, n_heads):  # x: [n, n_heads*hd], NEOX halves
    n = x.shape[0]
    x = x.reshape(n, n_heads, hd).copy()
    half = hd // 2
    inv = base ** (-2.0 * np.arange(half) / hd)
    ang = np.arange(n)[:, None] * inv[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    a, b = x[..., :half].copy(), x[..., half:].copy()
    x[..., :half], x[..., half:] = a * c - b * s, a * s + b * c
    return x.reshape(n, n_heads * hd)

def W_rows(name, lo, hi):
    t = T[name]
    return dequantize(t.data[lo:hi], t.tensor_type).astype(np.float64).reshape(hi - lo, int(t.shape[0]))

x = np.stack([W_rows("token_embd.weight", i, i + 1)[0] for i in ids])
n = len(ids)
mask = np.triu(np.full((n, n), -np.inf), 1)
for l in range(L):
    p = f"blk.{l}."
    h = rms(x, W(p + "attn_norm.weight"))
    q = h @ W(p + "attn_q.weight").T + W(p + "attn_q.bias")
    k = h @ W(p + "attn_k.weight").T + W(p + "attn_k.bias")
    v = h @ W(p + "attn_v.weight").T + W(p + "attn_v.bias")
    q, k = rope(q, H), rope(k, Hkv)
    out = np.zeros((n, d))
    for hh in range(H):
        kv = hh // (H // Hkv)
        qh, kh, vh = q[:, hh*hd:(hh+1)*hd], k[:, kv*hd:(kv+1)*hd], v[:, kv*hd:(kv+1)*hd]
        sc = qh @ kh.T / np.sqrt(hd) + mask
        sc = np.exp(sc - sc.max(axis=1, keepdims=True))
        out[:, hh*hd:(hh+1)*hd] = (sc / sc.sum(axis=1, keepdims=True)) @ vh
    x = x + out @ W(p + "attn_output.weight").T
    h = rms(x, W(p + "ffn_norm.weight"))
    g, u = h @ W(p + "ffn_gate.weight").T, h @ W(p + "ffn_up.weight").T
    x = x + (g / (1 + np.exp(-g)) * u) @ W(p + "ffn_down.weight").T
x = rms(x, W("output_norm.weight"))
out_name = "output.weight" if "output.weight" in T else "token_embd.weight"
vocab = int(T[out_name].shape[1])
logits = np.concatenate([x @ W_rows(out_name, lo, min(lo + 16384, vocab)).T for lo in range(0, vocab, 16384)], axis=1)
np.save(sys.argv[3], logits)
print("ref logits", logits.shape)
