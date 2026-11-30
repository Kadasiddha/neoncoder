"""End-to-end check of `neoncoder serve` (Python stdlib only).

Usage: python3 tools/serve_smoke.py ./neoncoder models/qwen2.5-coder-0.5b-q4_0/model.gguf

Starts the server on a free port, exercises every endpoint, compares greedy
output with the CLI, checks error handling, then shuts it down with SIGINT.
"""
import http.client
import json
import re
import signal
import socket
import subprocess
import sys
import threading
import time

BIN, MODEL = sys.argv[1], sys.argv[2]
THREADS = "4"
failures = 0
checks = 0


def check(cond, msg):
    global failures, checks
    checks += 1
    if not cond:
        failures += 1
        print("FAIL:", msg)


server = subprocess.Popen([BIN, "serve", "-m", MODEL, "--port", "0", "-t", THREADS],
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
log_lines = []
port_found = threading.Event()
PORT = None


def pump():
    global PORT
    for line in server.stderr:
        log_lines.append(line.rstrip("\n"))
        m = re.search(r"listening on http://[^ ]*:(\d+)/v1", line)
        if m:
            PORT = int(m.group(1))
            port_found.set()


threading.Thread(target=pump, daemon=True).start()
if not port_found.wait(60):
    print("server did not start:\n" + "\n".join(log_lines))
    server.kill()
    sys.exit(1)


def request(method, path, body=None, headers=None, raw=None):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    h = {"Content-Type": "application/json"}
    h.update(headers or {})
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    out = r.status, r.getheader("Content-Type"), r.read()
    c.close()
    return out


def post(path, body):
    st, ct, data = request("POST", path, body)
    return st, json.loads(data)


def stream(path, body):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    c.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    events = []
    for line in r.read().decode().split("\n"):
        if line.startswith("data: "):
            events.append(line[6:])
    c.close()
    return r.status, r.getheader("Content-Type"), events


def cli(args):
    out = subprocess.run([BIN, "-m", MODEL, "-t", THREADS] + args, capture_output=True, text=True, check=True).stdout
    return out[:-1] if out.endswith("\n") else out


try:
    # --- basic endpoints
    st, ct, data = request("GET", "/health")
    check(st == 200 and json.loads(data) == {"status": "ok"}, f"/health: {st} {data!r}")
    st, ct, data = request("GET", "/v1/models")
    models = json.loads(data)
    check(st == 200 and ct == "application/json" and models["object"] == "list" and len(models["data"]) == 1,
          f"/v1/models: {st} {data!r}")
    model_id = models["data"][0]["id"]

    # --- chat: non-streaming vs CLI greedy, then streaming vs non-streaming
    Q = "Write a Python function to check if a number is prime."
    expected = cli(["--chat", "-p", Q, "-n", "64"])
    st, resp = post("/v1/chat/completions", {"model": model_id, "messages": [{"role": "user", "content": Q}],
                                             "temperature": 0, "max_tokens": 64})
    content = resp["choices"][0]["message"]["content"]
    check(st == 200 and resp["object"] == "chat.completion" and resp["choices"][0]["message"]["role"] == "assistant",
          f"chat shape: {resp}")
    check(content == expected, f"chat text differs from CLI greedy:\n--- server\n{content!r}\n--- cli\n{expected!r}")
    check(resp["choices"][0]["finish_reason"] == "length" and resp["usage"]["completion_tokens"] == 64,
          f"chat finish/usage: {resp['choices'][0]['finish_reason']} {resp['usage']}")

    st, ct, events = stream("/v1/chat/completions", {"messages": [{"role": "user", "content": Q}], "temperature": 0,
                                                     "max_tokens": 64, "stream": True,
                                                     "stream_options": {"include_usage": True}})
    check(st == 200 and ct == "text/event-stream" and events[-1] == "[DONE]", f"stream framing: {st} {ct} {events[-1:]}")
    chunks = [json.loads(e) for e in events[:-1]]
    check(chunks[0]["choices"][0]["delta"].get("role") == "assistant", "first chunk carries the role")
    streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    check(streamed == content, f"streamed text differs from non-streamed:\n{streamed!r}\n{content!r}")
    finals = [c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]]
    check(len(finals) == 1 and finals[0]["choices"][0]["finish_reason"] == "length", "one final chunk with finish_reason")
    check(chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens"] == 64, "usage chunk when requested")

    # --- multi-turn: the follow-up extends the cached conversation, so its prefix is reused
    follow = {"messages": [{"role": "user", "content": Q}, {"role": "assistant", "content": content},
                           {"role": "user", "content": "Now add a docstring."}], "temperature": 0, "max_tokens": 16}
    n_logs = len(log_lines)
    st, resp = post("/v1/chat/completions", follow)
    time.sleep(0.2)
    reused = [int(m.group(1)) for l in log_lines[n_logs:] for m in [re.search(r"\((\d+) reused\)", l)] if m]
    check(st == 200 and reused and reused[-1] > 0, f"multi-turn request should reuse cached prefix: {log_lines[n_logs:]}")

    # --- completions vs CLI raw prompt, and stop sequences
    P = "def fibonacci(n):"
    expected = cli(["-p", P, "-n", "48"])
    st, resp = post("/v1/completions", {"prompt": P, "temperature": 0, "max_tokens": 48})
    check(st == 200 and resp["object"] == "text_completion" and resp["choices"][0]["text"] == expected,
          f"completion differs from CLI:\n{resp}\n{expected!r}")
    cut = expected.find("return")
    st, resp = post("/v1/completions", {"prompt": P, "temperature": 0, "max_tokens": 48, "stop": ["return", "zzz"]})
    check(cut > 0 and resp["choices"][0]["text"] == expected[:cut] and resp["choices"][0]["finish_reason"] == "stop",
          f"stop sequence: {resp['choices'][0]} vs {expected[:cut]!r}")
    st, ct, events = stream("/v1/completions", {"prompt": P, "temperature": 0, "max_tokens": 48, "stop": "return",
                                                "stream": True})
    text = "".join(json.loads(e)["choices"][0]["text"] for e in events[:-1])
    check(text == expected[:cut], f"streamed stop sequence: {text!r}")

    # --- sampling with a seed is reproducible
    body = {"prompt": "int main(", "temperature": 0.8, "seed": 7, "max_tokens": 24}
    a, b = post("/v1/completions", body)[1], post("/v1/completions", body)[1]
    check(a["choices"][0]["text"] == b["choices"][0]["text"], "same seed, same text")

    # --- non-ASCII output stays valid JSON and identical between streaming and not
    U = {"messages": [{"role": "user", "content": "Translate 'good morning' to Chinese, Japanese and Hindi. Include an emoji."}],
         "temperature": 0, "max_tokens": 48}
    st, resp = post("/v1/chat/completions", U)
    st2, ct, events = stream("/v1/chat/completions", dict(U, stream=True))
    streamed = "".join(json.loads(e)["choices"][0]["delta"].get("content", "") for e in events[:-1] if json.loads(e)["choices"])
    check(st == 200 and streamed == resp["choices"][0]["message"]["content"] and any(ord(ch) > 127 for ch in streamed),
          f"unicode stream: {streamed!r} vs {resp['choices'][0]['message']['content']!r}")

    # --- errors
    def expect_error(status, method, path, body=None, raw=None, headers=None, what=""):
        st, ct, data = request(method, path, body=body, raw=raw, headers=headers)
        ok = st == status
        try:
            ok = ok and "message" in json.loads(data)["error"]
        except Exception:
            ok = False
        check(ok, f"{what}: expected {status} with a JSON error, got {st} {data[:200]!r}")


    expect_error(400, "POST", "/v1/chat/completions", raw=b"{not json", what="malformed JSON")
    expect_error(400, "POST", "/v1/chat/completions", raw=b"[1,2]", what="JSON not an object")
    expect_error(400, "POST", "/v1/chat/completions", {"messages": []}, what="empty messages")
    expect_error(400, "POST", "/v1/chat/completions", {"messages": [{"role": "tool", "content": "x"}]}, what="tool role")
    expect_error(400, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function"}]}, what="tools")
    expect_error(400, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "n": 2}, what="n=2")
    expect_error(400, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "temperature": "hot"}, what="bad temperature")
    expect_error(400, "POST", "/v1/completions", {"prompt": ["a", "b"]}, what="multiple prompts")
    expect_error(400, "POST", "/v1/completions", {"prompt": "word " * 5000, "max_tokens": 1}, what="prompt longer than context")
    expect_error(404, "GET", "/v1/nope", what="unknown path")
    expect_error(405, "GET", "/v1/chat/completions", what="GET on chat")
    expect_error(415, "POST", "/v1/completions", raw=b'{"prompt":"x"}', headers={"Content-Type": "text/plain"}, what="wrong content type")
    expect_error(403, "GET", "/v1/models", headers={"Host": "evil.example:8080"}, what="DNS-rebinding Host")


    def raw_exchange(payload, read=True):
        s = socket.create_connection(("127.0.0.1", PORT), timeout=30)
        s.sendall(payload)
        data = b""
        if read:
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                data += chunk
        s.close()
        return data


    check(raw_exchange(b"\x00\x01\x02garbage\r\n\r\n").startswith(b"HTTP/1.1 400"), "garbage request -> 400")
    check(raw_exchange(b"POST /v1/completions HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: 999999999\r\n\r\n").startswith(b"HTTP/1.1 413"), "huge Content-Length -> 413")
    check(raw_exchange(b"POST /v1/completions HTTP/1.1\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n").startswith(b"HTTP/1.1 411"), "chunked -> 411")
    big = b"POST /v1/completions HTTP/1.1\r\nX: " + b"a" * 20000 + b"\r\n\r\n"
    check(raw_exchange(big).startswith(b"HTTP/1.1 431"), "oversized headers -> 431")
    body = json.dumps({"prompt": "x" * 3000, "max_tokens": 1}).encode()
    resp = raw_exchange(b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nContent-Length: "
                        + str(len(body)).encode() + b"\r\n\r\n" + body)
    check(resp.startswith(b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200"), f"Expect: 100-continue: {resp[:60]!r}")

    # --- client disconnects mid-stream; the server must carry on
    s = socket.create_connection(("127.0.0.1", PORT), timeout=30)
    body = json.dumps({"prompt": "def quicksort(a):", "max_tokens": 400, "temperature": 0, "stream": True}).encode()
    s.sendall(b"POST /v1/completions HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
    s.recv(200)
    s.close()
    st, ct, data = request("GET", "/health")
    check(st == 200, "server alive after a client disconnected mid-stream")

    # --- optional: the official OpenAI Python client
    try:
        import openai  # noqa: F401
        from openai import OpenAI
        client = OpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key="unused")
        r = client.chat.completions.create(model=model_id, messages=[{"role": "user", "content": Q}], temperature=0, max_tokens=64)
        check(r.choices[0].message.content == content, "official openai client: non-streaming text matches")
        parts = [ch.choices[0].delta.content or "" for ch in client.chat.completions.create(
            model=model_id, messages=[{"role": "user", "content": Q}], temperature=0, max_tokens=64, stream=True) if ch.choices]
        check("".join(parts) == content, "official openai client: streaming text matches")
        print(f"openai client {openai.__version__}: checked")
    except ImportError:
        print("openai package not installed; skipped official-client check")
except Exception:
    import traceback
    traceback.print_exc()
    check(False, "smoke test raised an exception")
    server.kill()
    print(f"{checks} checks, {failures} failed")
    sys.exit(1)

# --- clean shutdown on Ctrl-C
server.send_signal(signal.SIGINT)
try:
    rc = server.wait(15)
    check(rc == 0, f"exit code after SIGINT: {rc}")
except subprocess.TimeoutExpired:
    server.kill()
    check(False, "server did not exit after SIGINT")

print(f"{checks} checks, {failures} failed")
sys.exit(1 if failures else 0)
