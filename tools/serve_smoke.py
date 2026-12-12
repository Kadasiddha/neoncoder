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


def start_server(extra_args=()):
    proc = subprocess.Popen([BIN, "serve", "-m", MODEL, "--port", "0", "-t", THREADS, *extra_args],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    logs = []
    ready = threading.Event()
    port_box = [None]

    def pump():
        for line in proc.stderr:
            logs.append(line.rstrip("\n"))
            m = re.search(r"listening on http://[^ ]*:(\d+)/v1", line)
            if m:
                port_box[0] = int(m.group(1))
                ready.set()

    threading.Thread(target=pump, daemon=True).start()
    if not ready.wait(60):
        print("server did not start:\n" + "\n".join(logs))
        proc.kill()
        sys.exit(1)
    return proc, port_box[0], logs


server, PORT, log_lines = start_server()


def last_reused(since, logs=log_lines):
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        vals = [int(m.group(1)) for l in logs[since:] for m in [re.search(r"\((\d+) reused\)", l)] if m]
        if vals:
            return vals[-1]
        time.sleep(0.02)
    return None


def request(method, path, body=None, headers=None, raw=None, port=None):
    c = http.client.HTTPConnection("127.0.0.1", port or PORT, timeout=120)
    h = {"Content-Type": "application/json"}
    h.update(headers or {})
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    out = r.status, r.getheader("Content-Type"), r.read()
    c.close()
    return out


def post(path, body, port=None):
    st, ct, data = request("POST", path, body, port=port)
    return st, json.loads(data)


def stream(path, body, port=None):
    c = http.client.HTTPConnection("127.0.0.1", port or PORT, timeout=120)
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
    follow_content = resp["choices"][0]["message"]["content"]
    reused_follow = last_reused(n_logs)
    follow_prompt_tokens = resp["usage"]["prompt_tokens"]
    check(st == 200 and reused_follow is not None and reused_follow > 0,
          f"multi-turn request should reuse cached prefix: {log_lines[n_logs:]}")

    # --- branched multi-turn: shares turns 1-2 with `follow`, diverges before the end of the cached tokens
    branch = {"messages": [{"role": "user", "content": Q}, {"role": "assistant", "content": content},
                           {"role": "user", "content": "Now add type hints."}], "temperature": 0, "max_tokens": 24}
    n_logs = len(log_lines)
    st, branch_resp = post("/v1/chat/completions", branch)
    reused_branch = last_reused(n_logs)
    check(st == 200 and reused_branch is not None and 0 < reused_branch < follow_prompt_tokens,
          f"branched multi-turn should reuse shared prefix: reused={reused_branch}, follow_prompt={follow_prompt_tokens}")
    cold_srv, cold_port, cold_logs = start_server()
    try:
        st_cold, cold_resp = post("/v1/chat/completions", branch, port=cold_port)
        reused_cold = last_reused(0, logs=cold_logs)
    finally:
        cold_srv.send_signal(signal.SIGINT)
        try:
            cold_rc = cold_srv.wait(15)
        except subprocess.TimeoutExpired:
            cold_srv.kill()
            cold_rc = -1
    check(st_cold == 200 and reused_cold == 0 and cold_rc == 0,
          f"cold server branch run: st={st_cold}, reused={reused_cold}, rc={cold_rc}")
    check(branch_resp["choices"][0]["message"]["content"] == cold_resp["choices"][0]["message"]["content"],
          f"branched multi-turn differs from cold server:\n--- cached\n{branch_resp['choices'][0]['message']['content']!r}\n--- cold\n{cold_resp['choices'][0]['message']['content']!r}")

    # --- exact repeat (n == s->n_cache): max_tokens=1 leaves s->n_cache == n, so repeating reuses n - 1 tokens
    exact = {"prompt": "def binary_search(arr, target):", "temperature": 0, "max_tokens": 1}
    expected_one = cli(["-p", exact["prompt"], "-n", "1"])
    st, r1 = post("/v1/completions", exact)
    check(st == 200 and r1["usage"]["completion_tokens"] == 1 and r1["choices"][0]["text"] == expected_one,
          f"exact-repeat warmup: {r1} vs {expected_one!r}")
    n_logs = len(log_lines)
    st, r2 = post("/v1/completions", exact)
    reused_exact = last_reused(n_logs)
    n_tok = r2["usage"]["prompt_tokens"]
    check(st == 200 and n_tok > 1 and reused_exact == n_tok - 1 and r2["choices"][0]["text"] == r1["choices"][0]["text"],
          f"exact repeat (n == s->n_cache): st={st}, reused={reused_exact}, prompt_tokens={n_tok}, text={r2['choices'][0]['text']!r} vs {r1['choices'][0]['text']!r}")
    n_logs = len(log_lines)
    st, r3 = post("/v1/completions", {"prompt": exact["prompt"], "temperature": 0, "max_tokens": 16})
    reused_exact16 = last_reused(n_logs)
    expected_16 = cli(["-p", exact["prompt"], "-n", "16"])
    check(st == 200 and reused_exact16 == n_tok - 1 and r3["choices"][0]["text"] == expected_16,
          f"exact repeat multi-step: st={st}, reused={reused_exact16}, text={r3['choices'][0]['text']!r} vs {expected_16!r}")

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
    u_content = resp["choices"][0]["message"]["content"]
    st2, ct, events = stream("/v1/chat/completions", dict(U, stream=True))
    streamed = "".join(json.loads(e)["choices"][0]["delta"].get("content", "") for e in events[:-1] if json.loads(e)["choices"])
    check(st == 200 and streamed == u_content and any(ord(ch) > 127 for ch in streamed),
          f"unicode stream: {streamed!r} vs {u_content!r}")

    # --- errors
    def expect_error(status, method, path, body=None, raw=None, headers=None, what="", port=None):
        st, ct, data = request(method, path, body=body, raw=raw, headers=headers, port=port)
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
    expect_error(400, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "model": 123}, what="bad model")
    expect_error(400, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "stream_options": "bad"}, what="stream_options bad")
    expect_error(400, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "stream_options": {"include_usage": "yes"}}, what="stream_options.include_usage bad")
    expect_error(400, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "presence_penalty": 0.5}, what="presence_penalty")
    expect_error(400, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "frequency_penalty": -0.1}, what="frequency_penalty")
    expect_error(400, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "logit_bias": {"1": 1}}, what="logit_bias")
    expect_error(400, "POST", "/v1/completions", {"prompt": "x", "best_of": 2}, what="best_of=2")
    expect_error(400, "POST", "/v1/completions", {"prompt": "x", "echo": True}, what="echo=true")
    expect_error(400, "POST", "/v1/completions", {"prompt": "x", "suffix": "x"}, what="suffix")
    expect_error(400, "POST", "/v1/completions", {"prompt": ["a", "b"]}, what="multiple prompts")
    expect_error(400, "POST", "/v1/completions", {"prompt": "word " * 5000, "max_tokens": 1}, what="prompt longer than context")
    expect_error(404, "GET", "/v1/nope", what="unknown path")
    expect_error(405, "GET", "/v1/chat/completions", what="GET on chat")
    expect_error(415, "POST", "/v1/completions", raw=b'{"prompt":"x"}', headers={"Content-Type": "text/plain"}, what="wrong content type")
    expect_error(403, "GET", "/v1/models", headers={"Host": "evil.example:8080"}, what="DNS-rebinding Host")

    st, noop_resp = post("/v1/completions", {"prompt": "int main(", "model": "alias", "temperature": 0, "max_tokens": 2,
                                             "presence_penalty": 0, "frequency_penalty": 0.0, "logit_bias": {},
                                             "best_of": 1, "echo": False, "suffix": "", "stream_options": None})
    check(st == 200, f"no-op OpenAI params accepted: {st} {noop_resp}")

    # --- --api-key auth
    auth_srv, auth_port, _ = start_server(["--api-key", "secret"])
    try:
        st, _, data = request("GET", "/health", port=auth_port)
        check(st == 200 and json.loads(data) == {"status": "ok"}, f"--api-key /health: {st} {data!r}")
        expect_error(401, "GET", "/v1/models", port=auth_port, what="--api-key missing auth")
        expect_error(401, "GET", "/v1/models", headers={"Authorization": "Bearer wrong"}, port=auth_port, what="--api-key wrong key")
        expect_error(401, "GET", "/v1/models", headers={"Authorization": "Basic c2VjcmV0"}, port=auth_port, what="--api-key wrong scheme")
        expect_error(401, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}, port=auth_port, what="--api-key POST without auth")
        st, _, data = request("GET", "/v1/models", headers={"Authorization": "Bearer secret"}, port=auth_port)
        check(st == 200 and json.loads(data)["object"] == "list", f"--api-key /v1/models authorized: {st} {data!r}")
    finally:
        auth_srv.send_signal(signal.SIGINT)
        try:
            auth_rc = auth_srv.wait(15)
        except subprocess.TimeoutExpired:
            auth_srv.kill()
            auth_rc = -1
    check(auth_rc == 0, f"--api-key server exit code: {auth_rc}")

    # --- --draft speculative decoding (self-draft)
    draft_srv, draft_port, _ = start_server(["--draft", MODEL, "--draft-n", "4", "--draft-p", "0.7"])
    try:
        st, d_chat = post("/v1/chat/completions", {"model": model_id, "messages": [{"role": "user", "content": Q}],
                                                   "temperature": 0, "max_tokens": 64}, port=draft_port)
        check(st == 200 and d_chat["choices"][0]["message"]["content"] == content and
              d_chat["choices"][0]["finish_reason"] == "length" and d_chat["usage"]["completion_tokens"] == 64,
              f"--draft chat mismatch: {d_chat}")

        st, ct, d_events = stream("/v1/chat/completions",
                                  {"messages": [{"role": "user", "content": Q}], "temperature": 0,
                                   "max_tokens": 64, "stream": True, "stream_options": {"include_usage": True}},
                                  port=draft_port)
        d_chunks = [json.loads(e) for e in d_events[:-1]]
        d_streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in d_chunks if c["choices"])
        check(st == 200 and d_events[-1] == "[DONE]" and d_streamed == content and
              d_chunks[-1]["choices"] == [] and d_chunks[-1]["usage"]["completion_tokens"] == 64,
              f"--draft stream chat mismatch: {d_streamed!r}")

        st, d_comp = post("/v1/completions", {"prompt": P, "temperature": 0, "max_tokens": 48}, port=draft_port)
        check(st == 200 and d_comp["choices"][0]["text"] == expected and
              d_comp["choices"][0]["finish_reason"] == "length",
              f"--draft completion mismatch: {d_comp}")

        st, d_stop = post("/v1/completions",
                          {"prompt": P, "temperature": 0, "max_tokens": 48, "stop": ["return", "zzz"]},
                          port=draft_port)
        check(st == 200 and d_stop["choices"][0]["text"] == expected[:cut] and
              d_stop["choices"][0]["finish_reason"] == "stop",
              f"--draft stop sequence mismatch: {d_stop}")

        st, ct, d_stop_ev = stream("/v1/completions",
                                   {"prompt": P, "temperature": 0, "max_tokens": 48, "stop": "return", "stream": True},
                                   port=draft_port)
        d_stop_chunks = [json.loads(e) for e in d_stop_ev[:-1]]
        d_stop_stream = "".join(c["choices"][0]["text"] for c in d_stop_chunks)
        check(st == 200 and d_stop_ev[-1] == "[DONE]" and d_stop_stream == expected[:cut] and
              d_stop_chunks[-1]["choices"][0]["finish_reason"] == "stop",
              f"--draft streamed stop sequence mismatch: {d_stop_stream!r}")

        # Alternate non-greedy (temp=0.7) and greedy (temp=0) requests to verify dctx/dcache resync.
        st, d_samp = post("/v1/completions", {"prompt": "int main(", "temperature": 0.7, "seed": 7, "max_tokens": 24},
                          port=draft_port)
        check(st == 200 and d_samp["choices"][0]["finish_reason"] == "length", f"--draft temp=0.7: {d_samp}")

        st, d_follow = post("/v1/chat/completions", follow, port=draft_port)
        check(st == 200 and d_follow["choices"][0]["message"]["content"] == follow_content,
              f"--draft follow after temp=0.7 mismatch: {d_follow['choices'][0]['message']['content']!r} vs {follow_content!r}")

        st, d_samp2 = post("/v1/chat/completions",
                           {"messages": [{"role": "user", "content": Q}], "temperature": 0.7, "seed": 11, "max_tokens": 16},
                           port=draft_port)
        check(st == 200, f"--draft chat temp=0.7: {d_samp2}")

        st, ct, d_u_ev = stream("/v1/chat/completions", dict(U, stream=True), port=draft_port)
        d_u_stream = "".join(json.loads(e)["choices"][0]["delta"].get("content", "")
                             for e in d_u_ev[:-1] if json.loads(e)["choices"])
        check(st == 200 and d_u_stream == u_content,
              f"--draft unicode stream after temp=0.7 mismatch: {d_u_stream!r} vs {u_content!r}")

        # Stop-token-id finish_reason == "stop"
        short_req = {"messages": [{"role": "user", "content": "Reply with only the word ok."}],
                     "temperature": 0, "max_tokens": 64}
        st_ref, ref_short = post("/v1/chat/completions", short_req)
        st_drf, drf_short = post("/v1/chat/completions", short_req, port=draft_port)
        check(st_ref == 200 and st_drf == 200 and
              drf_short["choices"][0]["message"]["content"] == ref_short["choices"][0]["message"]["content"] and
              drf_short["choices"][0]["finish_reason"] == ref_short["choices"][0]["finish_reason"] and
              drf_short["usage"]["completion_tokens"] == ref_short["usage"]["completion_tokens"],
              f"--draft stop-id check: {drf_short} vs {ref_short}")
    finally:
        draft_srv.send_signal(signal.SIGINT)
        try:
            draft_rc = draft_srv.wait(15)
        except subprocess.TimeoutExpired:
            draft_srv.kill()
            draft_rc = -1
    check(draft_rc == 0, f"--draft server exit code: {draft_rc}")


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

    # --- concurrent requests (queued FIFO)
    conc_results = [None] * 3
    def run_conc(idx):
        conc_results[idx] = post("/v1/chat/completions", {"model": model_id, "messages": [{"role": "user", "content": Q}],
                                                          "temperature": 0, "max_tokens": 64})
    conc_threads = [threading.Thread(target=run_conc, args=(i,)) for i in range(3)]
    for t in conc_threads:
        t.start()
    for t in conc_threads:
        t.join(timeout=120)
    for i, res in enumerate(conc_results):
        check(res is not None and res[0] == 200 and res[1]["choices"][0]["message"]["content"] == content,
              f"concurrent request {i}: {res}")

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
