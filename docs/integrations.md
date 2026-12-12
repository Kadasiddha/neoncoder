# Integrations

`neoncoder serve` exposes an OpenAI-compatible local HTTP API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, with streaming) at `http://127.0.0.1:8080/v1` by default.

Start the server first:

```sh
./neoncoder serve -m models/qwen2.5-coder-7b-q4_0/model.gguf --port 8080
```

Common server flags:
- `--api-key KEY` — require `Authorization: Bearer KEY` on requests (optional; off by default).
- `--no-think` — disable `<think>` reasoning blocks by default on reasoning models (can also be toggled per request via `enable_thinking`).
- `--draft small.gguf` — enable speculative decoding with a smaller draft model for faster greedy generation.

> [!NOTE]
> `neoncoder serve` binds to `127.0.0.1` by default. Only pass `--host 0.0.0.0` on a trusted network, and pair it with `--api-key`.

---

## Aider

Point [Aider](https://aider.chat/) at `neoncoder serve` using `--openai-api-base`, `--openai-api-key`, and `--model openai/<model-name>`:

```sh
aider \
  --openai-api-base http://127.0.0.1:8080/v1 \
  --openai-api-key local \
  --model openai/qwen2.5-coder-7b
```

If you started `neoncoder serve` with `--api-key mysecret`, pass `--openai-api-key mysecret`.

---

## Continue

In [Continue](https://www.continue.dev/), add an `openai` provider pointing `apiBase` to `http://127.0.0.1:8080/v1`.

### `config.yaml`

```yaml
models:
  - name: neoncoder
    provider: openai
    model: qwen2.5-coder-7b
    apiBase: http://127.0.0.1:8080/v1
    apiKey: local
```

### `config.json`

```json
{
  "models": [
    {
      "title": "neoncoder",
      "provider": "openai",
      "model": "qwen2.5-coder-7b",
      "apiBase": "http://127.0.0.1:8080/v1",
      "apiKey": "local"
    }
  ]
}
```

---

## Open WebUI

Set `OPENAI_API_BASE_URL` to `http://127.0.0.1:8080/v1` (or `http://host.docker.internal:8080/v1` if Open WebUI runs inside Docker and `neoncoder serve` is started with `--host 0.0.0.0`):

```sh
OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 \
OPENAI_API_KEY=local \
open-webui serve
```

---

## n8n / Dify

Both **n8n** (OpenAI Chat Model / OpenAI node) and **Dify** (OpenAI-API-compatible model provider) work with:
- **Base URL:** `http://127.0.0.1:8080/v1`
- **API Key:** any non-empty string (e.g. `local`), or the exact value passed to `--api-key`
- **Model:** the model name reported by `GET http://127.0.0.1:8080/v1/models`

---

## OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="local",  # or the value passed to --api-key
)

response = client.chat.completions.create(
    model="qwen2.5-coder-7b",
    messages=[{"role": "user", "content": "Write a C11 function to reverse a string in place."}],
)

print(response.choices[0].message.content)
```
