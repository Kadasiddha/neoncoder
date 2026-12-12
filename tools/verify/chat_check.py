"""Compares neoncoder's chat_render with the model's own GGUF chat template rendered by Jinja,
set up the way Hugging Face's apply_chat_template sets it up (sandboxed, trim_blocks,
lstrip_blocks, loopcontrols), with add_generation_prompt=True and default settings.
Usage: chat_check.py model.gguf chat_dump_binary workdir   (needs: pip install gguf jinja2)"""
import json
import os
import subprocess
import sys

from gguf import GGUFReader
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

model, dump, work = sys.argv[1:4]
r = GGUFReader(model)


def text(k):
    f = r.fields[k]
    return bytes(f.parts[f.data[0]]).decode()


toks = r.fields["tokenizer.ggml.tokens"]


def token(k):
    if k not in r.fields:
        return ""
    f = r.fields[k]
    return bytes(toks.parts[toks.data[int(f.parts[f.data[0]][0])]]).decode()


def raise_exception(msg):
    raise RuntimeError(msg)


env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
env.filters["tojson"] = lambda x, indent=None: json.dumps(x, ensure_ascii=False, indent=indent)
env.globals["raise_exception"] = raise_exception
tmpl = env.from_string(text("tokenizer.chat_template"))
special = {"bos_token": token("tokenizer.ggml.bos_token_id"), "eos_token": token("tokenizer.ggml.eos_token_id")}

U = lambda s: {"role": "user", "content": s}
S = lambda s: {"role": "system", "content": s}
A = lambda s: {"role": "assistant", "content": s}
CASES = [
    ("single user message", [U("Write a C function that reverses a string.")]),
    ("system + user", [S("You are a terse C expert."), U("What does `static` mean on a function?")]),
    ("multi-turn", [U("Write a Python one-liner that sums a list."), A("sum(xs)"), U("Now in C, please.")]),
    ("multi-turn, reasoning in history",
     [U("Is 91 prime?"), A("<think>\n91 = 7 * 13.\n</think>\n\nNo: 91 = 7 x 13."), U("And 97?")]),
    ("ends with an assistant turn", [S("Be brief."), U("Say hi."), A("\nHi!")]),
    ("system message mid-conversation", [U("Hi"), A("Hello."), S("Answer in French."), U("Bye")]),
]

cases_path, out_path = os.path.join(work, "chat_cases.json"), os.path.join(work, "chat_ours.json")
json.dump([c for _, c in CASES], open(cases_path, "w"))
subprocess.run([dump, model, cases_path, out_path], check=True)
ours = json.load(open(out_path, encoding="utf-8"))
def check_pass(rendered, suffix="", **kwargs):
    bad = 0
    for (label, msgs), got in zip(CASES, rendered):
        want = tmpl.render(messages=msgs, add_generation_prompt=True, tools=None, documents=None, **special, **kwargs)
        ok = got == want
        bad += not ok
        print(f"  {'ok' if ok else 'MISMATCH'}  {label}{suffix}")
        if not ok:
            print(f"    template: {want!r}\n    ours:     {got!r}")
    return bad


fails = check_pass(ours["rendered"])
total = len(CASES)
if "rendered_no_think" in ours:
    fails += check_pass(ours["rendered_no_think"], " (no-think)", enable_thinking=False)
    total += len(CASES)
print(f"chat template (format {ours['format']}): {total - fails}/{total} conversations identical")
sys.exit(1 if fails else 0)
