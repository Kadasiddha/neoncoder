"""Compares neoncoder logits (.bin) to a reference (.npy): relative RMS per position, top-1 / top-5 agreement."""
import sys
import numpy as np
ref = np.load(sys.argv[1])
ours = np.fromfile(sys.argv[2], dtype=np.float32).reshape(ref.shape).astype(np.float64)
rel = np.sqrt(np.mean((ours - ref) ** 2, axis=1) / np.mean(ref ** 2, axis=1))
top1 = (ours.argmax(1) == ref.argmax(1)).mean()
top5 = np.mean([len(set(np.argsort(-ours[i])[:5]) & set(np.argsort(-ref[i])[:5])) / 5 for i in range(len(ref))])
def logsm(a): a = a - a.max(1, keepdims=True); return a - np.log(np.exp(a).sum(1, keepdims=True))
pr = np.exp(logsm(ref))
kl = np.sum(pr * (logsm(ref) - logsm(ours)), axis=1)
print(f"{sys.argv[3]:28s} rel RMS: max {rel.max():.2e} mean {rel.mean():.2e} | top-1 agree {top1*100:.0f}% | top-5 overlap {top5*100:.0f}% | KL mean {kl.mean():.2e} max {kl.max():.2e}")
