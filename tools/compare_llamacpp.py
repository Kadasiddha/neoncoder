"""Measures neoncoder against llama.cpp on one GGUF model and records the results.

Usage (Python with numpy + gguf, from the repo root, after `make`):
  python3 tools/compare_llamacpp.py --model M.gguf --name NAME --params-b 0.49 \\
      --llama-bench PATH/llama-bench --llama-ref PATH/llama_ref [--threads 4] \\
      [--out docs/benchmarks.json]

llama_ref is a small harness over llama.cpp's public API (logits for token ids,
greedy generation, load time); see tools/llama_ref.c.
Speed, load time and memory are measured first, one engine at a time.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CHAT_PROMPTS = [
    "Write a C function that reverses a string in place.",
    "Explain what a mutex is in two sentences.",
    "Write a Python function to check if a number is prime.",
    "Write a bash one-liner that counts lines in all .py files.",
]


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, check=True, **kw)


def cpu_idle():
    """System-wide CPU idle percent over about one second (macOS top, or /proc/stat on Linux)."""
    if sys.platform == "darwin":
        out = run(["top", "-l", "2", "-n", "0", "-s", "1"]).stdout
        return float(re.findall(r"([\d.]+)% idle", out)[-1])
    def snap():
        v = [int(x) for x in open("/proc/stat").readline().split()[1:]]
        return v[3] + v[4], sum(v)
    i0, t0 = snap()
    time.sleep(1)
    i1, t1 = snap()
    return 100.0 * (i1 - i0) / max(1, t1 - t0)


def wait_quiet(min_idle=85.0, timeout=600):
    """Waits until the CPU is mostly idle; after `timeout` s proceeds with a warning."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        idle = cpu_idle()
        if idle >= min_idle:
            return True
        time.sleep(10)
    print(f"  warning: CPU only {idle:.0f}% idle after {timeout} s; measuring anyway", flush=True)
    return False


def speed(a, M):
    """Per engine: one warm-up run, then a.rounds runs back to back; the best run is reported
    (interference only slows a run down). Engines run one after the other, not interleaved, so a
    model that barely fits in memory isn't evicted by the other engine between runs."""
    def ours():
        out = run([os.path.join(ROOT, "bench_model"), M, str(a.threads), str(a.reps)]).stdout
        return {t[:2]: float(v) for t, v in re.findall(r"\| (pp512|tg128)\s*\|\s*([\d.]+) ±", out)}

    def ref():
        js = json.loads(run([a.llama_bench, "-m", M, "-p", "512", "-n", "128", "-t", str(a.threads),
                             "-r", str(a.reps), "-o", "json"]).stdout)
        return {("pp" if x["n_prompt"] > 0 else "tg"): x["avg_ts"] for x in js}

    result = []
    for name, fn in (("neoncoder", ours), ("llama.cpp", ref)):
        wait_quiet()
        print(f"  speed: {name} (warm-up + {a.rounds} rounds)", flush=True)
        fn()
        runs = {"pp": [], "tg": []}
        for _ in range(a.rounds):
            r = fn()
            for k in runs:
                runs[k].append(r[k])
        result.append({**{k: max(v) for k, v in runs.items()}, **{k + "_rounds": v for k, v in runs.items()}})
    return result[0], result[1]


def rss_and_load(cmd, parse_load):
    """Second (warm) run of cmd under /usr/bin/time -l: peak RSS in GB and the tool's own load time."""
    for _ in range(2):
        p = subprocess.run(["/usr/bin/time", "-l"] + cmd, capture_output=True, text=True, check=True)
    rss = int(re.search(r"(\d+)\s+maximum resident set size", p.stderr).group(1)) / 1e9
    return rss, parse_load(p.stdout + p.stderr)


def footprint(a, M, tmp):
    prompt = os.path.join(tmp, "fib.txt")
    open(prompt, "w").write("def fibonacci(n):")
    ours = rss_and_load([os.path.join(ROOT, "neoncoder"), "-m", M, "-p", "def fibonacci(n):", "-n", "16",
                         "-t", str(a.threads)],
                        lambda s: float(re.search(r"\[load ([\d.]+) s", s).group(1)))
    ref = rss_and_load([a.llama_ref, "-m", M, "--text", prompt, "--gen", "16", "-t", str(a.threads)],
                       lambda s: float(re.search(r"load_s ([\d.]+)", s).group(1)))
    return ours, ref


def logit_stats(ref, x):
    rel = np.sqrt(np.mean((x - ref) ** 2, axis=1) / np.mean(ref ** 2, axis=1))

    def logsm(v):
        v = v - v.max(1, keepdims=True)
        return v - np.log(np.exp(v).sum(1, keepdims=True))

    lr, lx = logsm(ref), logsm(x)
    kl = np.sum(np.exp(lr) * (lr - lx), axis=1)
    return {"rel_rms": float(rel.mean()), "kl_mean": float(kl.mean()), "kl_max": float(kl.max()),
            "top1_vs_exact": float((x.argmax(1) == ref.argmax(1)).mean())}


def accuracy(a, M, tmp):
    ids = os.path.join(HERE, "verify", "ids.txt")
    if a.accuracy_text:
        p = run([os.path.join(ROOT, "neoncoder"), "-m", M, "-f", a.accuracy_text, "-n", "0", "--ids"])
        ids = os.path.join(tmp, "acc_ids.txt")
        open(ids, "w").write(re.search(r"prompt_ids(.*)", p.stderr).group(1))
    n = len(open(ids).read().split())
    fwd = os.path.join(tmp, "fwd_dump")
    srcs = [os.path.join(ROOT, p) for p in ("src/model.c", "src/gguf.c", "src/pool.c")]
    kdir = os.path.join(ROOT, "src", "kernels")
    srcs += [os.path.join(kdir, f) for f in sorted(os.listdir(kdir)) if f.endswith(".c")]
    run([os.environ.get("CC", "clang"), "-O3", "-std=c11", os.environ.get("ARCH", "-mcpu=native"),
         "-I" + os.path.join(ROOT, "src"), "-o", fwd, os.path.join(HERE, "verify", "fwd_dump.c")] + srcs
        + ["-lpthread", "-lm"])
    print("  accuracy: float64 reference", flush=True)
    ref_npy = os.path.join(tmp, "ref.npy")
    run([sys.executable, "-I", os.path.join(HERE, "verify", "ref_forward.py"), M, ids, ref_npy])
    ref = np.load(ref_npy)
    nv = ref.shape[1]

    def load(path):
        return np.fromfile(path, dtype=np.float32).reshape(n, nv).astype(np.float64)

    res = {}
    for mode, flag in (("int8", "0"), ("precise", "1")):
        out = os.path.join(tmp, f"nc_{mode}.bin")
        run([fwd, M, ids, out, flag, str(a.threads)])
        res[f"neoncoder_{mode}"] = logit_stats(ref, load(out))
    for mode, extra in (("default", []), ("exact", ["--exact"])):
        out = os.path.join(tmp, f"llama_{mode}.bin")
        run([a.llama_ref, "-m", M, "-i", ids, "-o", out, "-t", str(a.threads)] + extra)
        res[f"llamacpp_{mode}"] = logit_stats(ref, load(out))
    nc, ll = load(os.path.join(tmp, "nc_int8.bin")), load(os.path.join(tmp, "llama_default.bin"))
    res["top1_neoncoder_vs_llamacpp"] = float((nc.argmax(1) == ll.argmax(1)).mean())
    res["positions"] = n
    return res


def chat_template(M):
    """The model's own chat template from the GGUF, rendered as Hugging Face renders it."""
    from gguf import GGUFReader
    from jinja2 import Environment
    r = GGUFReader(M)

    def s(k):
        f = r.fields[k]
        return bytes(f.parts[f.data[0]]).decode()

    toks = r.fields["tokenizer.ggml.tokens"]

    def tok(k):
        f = r.fields[k]
        return bytes(toks.parts[toks.data[int(f.parts[f.data[0]][0])]]).decode() if k in r.fields else ""

    tmpl = Environment(trim_blocks=True, lstrip_blocks=True).from_string(s("tokenizer.chat_template"))
    bos, eos = tok("tokenizer.ggml.bos_token_id"), tok("tokenizer.ggml.eos_token_id")
    return lambda user: tmpl.render(messages=[{"role": "user", "content": user}], add_generation_prompt=True,
                                    bos_token=bos, eos_token=eos)


def greedy(a, M, tmp):
    cases = [("completion: def fibonacci(n):", "def fibonacci(n):", False)]
    cases += [(f"chat: {p}", p, True) for p in CHAT_PROMPTS]
    render = chat_template(M)
    out = []
    for label, prompt, chat in cases:
        text = render(prompt) if chat else prompt
        path = os.path.join(tmp, "prompt.txt")
        open(path, "w").write(text)
        lr = run([a.llama_ref, "-m", M, "--text", path, "--gen", str(a.gen), "--exact", "-t", str(a.threads)]
                 + ([] if chat else ["--add-special"])).stdout
        l_prompt = re.search(r"prompt_ids(.*)", lr).group(1).split()
        l_gen = re.search(r"gen_ids(.*)", lr).group(1).split()
        p = run([os.path.join(ROOT, "neoncoder"), "-m", M, "-p", prompt, "-n", str(a.gen), "--ids",
                 "-t", str(a.threads)] + (["--chat"] if chat else []))
        n_prompt = re.search(r"prompt_ids(.*)", p.stderr).group(1).split()
        n_gen = p.stdout.split()
        same = next((i for i in range(min(len(l_gen), len(n_gen))) if l_gen[i] != n_gen[i]),
                    min(len(l_gen), len(n_gen)))
        out.append({"prompt": label, "same_prompt_tokens": l_prompt == n_prompt,
                    "llamacpp_tokens": len(l_gen), "neoncoder_tokens": len(n_gen), "identical_prefix": same,
                    "identical": l_gen == n_gen})
        print(f"  greedy: {label[:40]:40s} identical for {same}/{max(len(l_gen), len(n_gen))} tokens", flush=True)
    return out


def speculative(a, M, tmp):
    """Plain vs --draft greedy generation on the chat prompts: tok/s, acceptance, identical output."""
    out = []
    render = chat_template(M) if a.llama_spec else None
    D = os.path.abspath(a.draft)
    tps = lambda s: float(re.search(r"generated \d+ tokens, ([\d.]+) tok/s", s).group(1))
    for prompt in CHAT_PROMPTS:
        base = [os.path.join(ROOT, "neoncoder"), "-m", M, "--chat", "-p", prompt, "-n", str(a.gen), "--ids",
                "-t", str(a.threads)]
        wait_quiet()
        p = run(base)
        drafted, llama = [], []
        # Alternate the engines so slow-downs (heat, background work) hit both alike; keep each one's best run.
        for _ in range(a.rounds):
            q = run(base + ["--draft", D, "--draft-n", str(a.draft_n)])
            drafted.append(q)
            if a.llama_spec:
                # -p, not -f: llama.cpp drops a prompt file's final newline, which changes the prompt.
                l = run([a.llama_spec, "-m", M, "-md", D, "--spec-type", "draft-simple",
                         "--spec-draft-n-max", str(a.draft_n), "--spec-draft-n-min", "0", "-p", render(prompt),
                         "-n", str(a.gen), "-t", str(a.threads), "-tb", str(a.threads), "-c", "4096",
                         "--temp", "0", "--top-k", "1", "-ngl", "0", "-ngld", "0"])
                llama.append(float(re.search(r"decoded +\d+ tokens in +[\d.]+ seconds, speed: +([\d.]+)",
                                             l.stdout + l.stderr).group(1)))
        q = max(drafted, key=lambda x: tps(x.stderr))
        acc = re.search(r"(\d+) of (\d+) proposed tokens accepted", q.stderr)
        r = {"prompt": prompt, "plain_tps": tps(p.stderr), "draft_tps": tps(q.stderr),
             "draft_rounds": [tps(x.stderr) for x in drafted],
             "accepted": int(acc.group(1)), "proposed": int(acc.group(2)),
             "identical": all(x.stdout == p.stdout for x in drafted)}
        if llama:
            r["llamacpp_draft_tps"], r["llamacpp_draft_rounds"] = max(llama), llama
        out.append(r)
        print(f"  speculative: {prompt[:40]:40s} {r['plain_tps']:.1f} -> {r['draft_tps']:.1f} tok/s, "
              f"{r['accepted']}/{r['proposed']} accepted, identical: {r['identical']}", flush=True)
    return {"draft": os.path.basename(os.path.dirname(os.path.abspath(a.draft))), "k": a.draft_n, "prompts": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--params-b", type=float, required=True)
    ap.add_argument("--llama-bench", required=True)
    ap.add_argument("--llama-ref", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--accuracy-text", help="tokenize this text file for the accuracy check instead of tools/verify/ids.txt")
    ap.add_argument("--speed-only", action="store_true", help="update only the speed numbers of an existing entry")
    ap.add_argument("--no-accuracy", action="store_true",
                    help="update speed, load time and memory of an existing entry, keeping its accuracy/greedy results")
    ap.add_argument("--draft", help="also measure speculative decoding with this draft model")
    ap.add_argument("--draft-n", type=int, default=4)
    ap.add_argument("--llama-spec", help="PATH/llama-speculative-simple, to measure llama.cpp's speculative decoding too")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "benchmarks.json"))
    a = ap.parse_args()
    M = os.path.abspath(a.model)
    data = json.load(open(a.out)) if os.path.exists(a.out) else {"models": []}
    if a.speed_only:
        print(f"{a.name} (speed only):", flush=True)
        entry = next(m for m in data["models"] if m["name"] == a.name)
        s_nc, s_ll = speed(a, M)
        entry["neoncoder"].update(s_nc)
        entry["llamacpp"].update(s_ll)
        json.dump(data, open(a.out, "w"), indent=1)
        print(json.dumps({"neoncoder": s_nc, "llamacpp": s_ll}, indent=1))
        return
    if a.no_accuracy:
        print(f"{a.name} (speed, load time, memory):", flush=True)
        entry = next(m for m in data["models"] if m["name"] == a.name)
        with tempfile.TemporaryDirectory() as tmp:
            s_nc, s_ll = speed(a, M)
            (rss_nc, load_nc), (rss_ll, load_ll) = footprint(a, M, tmp)
            entry["neoncoder"] = dict(s_nc, load_s=load_nc, peak_rss_gb=rss_nc)
            entry["llamacpp"] = dict(s_ll, load_s=load_ll, peak_rss_gb=rss_ll)
            entry.pop("speed_note", None)
            if a.draft:
                entry["speculative"] = speculative(a, M, tmp)
        json.dump(data, open(a.out, "w"), indent=1)
        print(json.dumps({k: entry[k] for k in ("neoncoder", "llamacpp")}, indent=1))
        return
    with tempfile.TemporaryDirectory() as tmp:
        print(f"{a.name}:", flush=True)
        s_nc, s_ll = speed(a, M)
        (rss_nc, load_nc), (rss_ll, load_ll) = footprint(a, M, tmp)
        acc = accuracy(a, M, tmp)
        gr = greedy(a, M, tmp)
    entry = {"name": a.name, "params_b": a.params_b, "file": os.path.basename(a.model),
             "file_gb": os.path.getsize(M) / 1e9, "threads": a.threads,
             "neoncoder": dict(s_nc, load_s=load_nc, peak_rss_gb=rss_nc),
             "llamacpp": dict(s_ll, load_s=load_ll, peak_rss_gb=rss_ll),
             "accuracy": acc, "greedy": gr}
    data["models"] = [m for m in data["models"] if m["name"] != a.name] + [entry]
    data["models"].sort(key=lambda m: m["params_b"])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(data, open(a.out, "w"), indent=1)
    print(json.dumps({k: entry[k] for k in ("neoncoder", "llamacpp")}, indent=1))


if __name__ == "__main__":
    main()
