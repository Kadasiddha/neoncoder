"""Writes a tokenizer test corpus with Hugging Face reference ids for tests/test_tokenizer.c.

usage: python3 tools/tokenizer_reference.py tokenizer.json out.bin [n_random] [seed]
Needs the `tokenizers` package; tokenizer.json comes from the model's Hugging Face repo
(e.g. Qwen/Qwen2.5-Coder-0.5B-Instruct). Record format, repeated, little-endian:
  u32 category, u32 len, bytes, u32 n_ids (0xFFFFFFFF = no reference), i32 ids[n_ids],
  u32 nfc_len, nfc bytes (0xFFFFFFFF = not computed)
"""
import glob
import os
import random
import struct
import sys
import unicodedata

from tokenizers import Tokenizer

CATEGORIES = ["code", "whitespace", "numbers", "contractions", "cjk", "emoji", "combining",
              "rtl", "chat", "random_unicode", "random_bytes"]

SNIPPETS = {
    "js": "export async function fetchJSON(url, { retries = 3 } = {}) {\n  for (let i = 0; i < retries; i++) {\n    const res = await fetch(url);\n    if (res.ok) return res.json();\n  }\n  throw new Error(`failed: ${url}`);\n}\n",
    "rust": "use std::collections::HashMap;\n\nfn main() -> Result<(), Box<dyn std::error::Error>> {\n    let mut m: HashMap<&str, i32> = HashMap::new();\n    *m.entry(\"a\").or_insert(0) += 1;\n    println!(\"{:?}\", m);\n    Ok(())\n}\n",
    "go": "package main\n\nimport \"fmt\"\n\nfunc main() {\n\tch := make(chan int, 8)\n\tgo func() { for i := 0; i < 8; i++ { ch <- i * i }; close(ch) }()\n\tfor v := range ch {\n\t\tfmt.Println(v)\n\t}\n}\n",
    "shell": "#!/usr/bin/env bash\nset -euo pipefail\nfor f in \"$@\"; do\n  [[ -f \"$f\" ]] || continue\n  sha256sum \"$f\" | awk '{print $1}' >> sums.txt\ndone\necho \"done: $(wc -l < sums.txt) files\"\n",
    "json": '{"name": "neoncoder", "version": "0.1.0", "tags": ["neon", "aarch64"], "nested": {"a": [1, 2.5, -3e10, null, true]}, "empty": {}}',
    "markdown": "# Title\n\nSome *emphasis*, **bold**, `code`, and a [link](https://example.com).\n\n- item one\n- item two\n\n```python\nprint('hi')\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n",
    "python": "def fib(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\nif __name__ == '__main__':\n    print([fib(i) for i in range(10)])\n",
    "c": "#include <stdio.h>\n\nint main(int argc, char **argv) {\n    for (int i = 1; i < argc; i++) printf(\"%d: %s\\n\", i, argv[i]);\n    return argc > 1 ? 0 : 1;\n}\n",
}


def real_files(repo):
    """Real source files from this repo and the Python installation."""
    paths = sorted(glob.glob(os.path.join(repo, "src", "**", "*.[ch]"), recursive=True))
    paths += sorted(glob.glob(os.path.join(repo, "tests", "*.c")))
    paths += [os.path.join(repo, "README.md"), os.path.join(repo, "Makefile")]
    stdlib = os.path.dirname(os.__file__)
    paths += [os.path.join(stdlib, f) for f in ("json/__init__.py", "random.py", "textwrap.py", "argparse.py")]
    out = []
    for p in paths:
        if os.path.exists(p) and not p.endswith("unicode_tables.h"):
            out.append(open(p, "rb").read().decode("utf-8"))
    return out


def corpus(repo, rng, n_random):
    cases = []
    add = lambda cat, s: cases.append((cat, s))
    for s in SNIPPETS.values():
        add("code", s)
    for s in real_files(repo):
        add("code", s)
        lines = s.splitlines(keepends=True)
        for _ in range(20):
            i = rng.randrange(len(lines))
            add("code", "".join(lines[i:i + rng.randint(1, 8)]))

    ws = [" ", "  ", "   ", "\t", "\t\t", "\n", "\n\n", "\r\n", "\r", " \n", "\n ", " \t \n", " ", "　",
          " ", " ", "\u0085", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x1f", "​", "᠎", " "]
    for a in ws:
        for b in ws:
            add("whitespace", f"x{a}y{b}")
            add("whitespace", f"{a}{b}word{a}")
            add("whitespace", f"{a}{b}")
    for _ in range(300):
        add("whitespace", "".join(rng.choice(ws + ["a", "1", "!", "é"]) for _ in range(rng.randint(1, 12))))

    for n in ["0", "7", "42", "1234567890", "3.14159", "-1e-10", "0xDEADBEEF", "1,000,000", "٣٤٥", "١٢٣abc",
              "²³", "Ⅻ", "½", "१२३", "x2y3", "v1.2.3", "2026-11-30T12:00:00Z", "123456789012345678901234567890"]:
        add("numbers", n)
        add("numbers", f"value = {n};")
        add("numbers", f" {n} ")

    for c in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]:
        for v in (c, c.upper(), c[0] + c[1:].capitalize(), c.replace("s", "ſ")):
            add("contractions", f"it{v} here")
            add("contractions", f"{v}")
            add("contractions", f"x {v}x")
            add("contractions", f"''{v}")
    for s in ["don't", "I'm", "we're", "they've", "you'll", "he'd", "it's", "DON'T", "O'Neil's", "rock'n'roll",
              "'sup", "'tis", "can’t", "l'été", "'S'T'RE'VE'M'LL'D"]:
        add("contractions", s)

    for s in ["你好，世界！", "日本語のテキストです。", "한국어 문장입니다", "混合 mixed 文本 text", "（全角）括号", "ｆｕｌｌｗｉｄｔｈ ＡＢＣ"]:
        add("cjk", s)
    for s in ["😀", "👍🏽", "👨‍👩‍👧‍👦", "🏳️‍🌈", "🇮🇳🇺🇸", "text 🚀 rocket", "❤️‍🔥", "1️⃣", "🧑🏾‍💻 coding"]:
        add("emoji", s)
    for s in ["é", "ǟ", "각", "Å", "Å", "q̣̇", "ợ",
              "क़", "ﬁ ligature", "Ǆ", "é́́", "̈́", "ཱི", "ḍ̇", "ୋ"]:
        add("combining", s)
        add("combining", f"word{s} {s}x")
    marks = [0x301, 0x316, 0x323, 0x308, 0x345, 0x31B, 0x334, 0x5B0, 0x93C, 0x1DCE, 0x302, 0x327]
    for _ in range(40):
        run = "".join(chr(rng.choice(marks)) for _ in range(rng.randint(17, 80)))
        add("combining", rng.choice("aeoqAEO\u1100") + run + rng.choice(["", "x", " y", "\u1161\u11a8"]))
    for s in ["مرحبا بالعالم", "שלום עולם", "عدد ١٢٣ number", "‏RTL mark‎", "ئۇيغۇرچە"]:
        add("rtl", s)
    chat = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWrite fib in C.<|im_end|>\n"
            "<|im_start|>assistant\n<tool_call>{\"x\":1}</tool_call><|endoftext|>")
    add("chat", chat)
    add("chat", "<|fim_prefix|>def f(<|fim_suffix|>)\n<|fim_middle|>")
    add("chat", "<|im_start|><|im_start|>x<|im_end|>")
    add("chat", "<|im_star|> not special <|im_end")
    add("chat", "[PAD151665] is not an added token")
    add("chat", "a<|endoftext|>b<|repo_name|>c<|file_sep|>")

    pools = [
        (0x20, 0x7E), (0x00, 0x1F), (0xA0, 0x24F), (0x300, 0x36F), (0x370, 0x3FF), (0x400, 0x4FF),
        (0x590, 0x6FF), (0x900, 0x97F), (0x1100, 0x11FF), (0x1E00, 0x1FFF), (0x2000, 0x206F),
        (0x2100, 0x22FF), (0x3000, 0x30FF), (0x4E00, 0x4F00), (0xAC00, 0xAD00), (0xFB00, 0xFB4F),
        (0xFF00, 0xFFEF), (0x1F300, 0x1FAFF), (0x10000, 0x1007F), (0xE000, 0xE0FF), (0x30000, 0x30100),
    ]
    for _ in range(n_random):
        k = rng.randint(1, 40)
        chars = []
        for _ in range(k):
            r = rng.random()
            if r < 0.5:
                chars.append(chr(rng.randint(0x20, 0x7E)))
            elif r < 0.6:
                chars.append(rng.choice([" ", "\n", "'", "'s", "\t", "  ", "\r\n", "\u00a0", "\u0301",
                                         "\u1161", "\u11a8", "\u0323", "'\u017f", "!!", "\u3000"]))
            else:
                lo, hi = rng.choice(pools)
                cp = rng.randint(lo, hi)
                if not 0xD800 <= cp <= 0xDFFF:
                    chars.append(chr(cp))
        add("random_unicode", "".join(chars))

    for _ in range(n_random):
        b = bytes(rng.randint(0, 255) for _ in range(rng.randint(1, 48)))
        cases.append(("random_bytes", b))
    return cases


def main():
    tok = Tokenizer.from_file(sys.argv[1])
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    n_random = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
    rng = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 1234)
    with open(sys.argv[2], "wb") as f:
        n = 0
        for cat, s in corpus(repo, rng, n_random):
            if isinstance(s, bytes):
                data, ids, nfc = s, None, None
            else:
                data = s.encode("utf-8")
                ids = tok.encode(s, add_special_tokens=False).ids
                nfc = None if cat == "chat" else unicodedata.normalize("NFC", s).encode("utf-8")
            f.write(struct.pack("<II", CATEGORIES.index(cat), len(data)) + data)
            if ids is None:
                f.write(struct.pack("<I", 0xFFFFFFFF))
            else:
                f.write(struct.pack("<I", len(ids)) + struct.pack(f"<{len(ids)}i", *ids))
            if nfc is None:
                f.write(struct.pack("<I", 0xFFFFFFFF))
            else:
                f.write(struct.pack("<I", len(nfc)) + nfc)
            n += 1
    print(f"wrote {n} cases to {sys.argv[2]}")


if __name__ == "__main__":
    main()
