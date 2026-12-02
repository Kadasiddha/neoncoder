"""Compares the last K positions of full logit dumps (float32, n x vocab) with a float64 reference.
Usage: cmp_tail.py ref.npy n_positions name=dump.bin [name=dump.bin ...]
ref.npy holds the reference logits of the last K positions (ref_forward.py ... last_k)."""
import sys
import numpy as np

ref = np.load(sys.argv[1])
n, (k, nv) = int(sys.argv[2]), ref.shape


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


pr = softmax(ref)
top_ref = ref.argmax(axis=1)
print(f"last {k} of {n} positions")
for arg in sys.argv[3:]:
    name, path = arg.split("=", 1)
    got = np.memmap(path, dtype=np.float32, mode="r", shape=(n, nv))[n - k:].astype(np.float64)
    rel = np.sqrt(((got - ref) ** 2).mean(axis=1)) / np.sqrt((ref ** 2).mean(axis=1))
    pg = softmax(got)
    kl = (pr * (np.log(pr + 1e-300) - np.log(pg + 1e-300))).sum(axis=1)
    top1 = (got.argmax(axis=1) == top_ref).mean()
    print(f"{name:20s} rel RMS mean {rel.mean():.2e} max {rel.max():.2e} | KL mean {kl.mean():.2e} max {kl.max():.2e} | top-1 vs exact {100 * top1:.0f}%")
