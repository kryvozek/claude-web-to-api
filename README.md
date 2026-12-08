# Claude Web2API

Turn your **Claude.ai** web session (`cookies.txt`) into a local **OpenAI-compatible API**, complete with **tool calling** (works with Cline, Cursor, Continue, Open WebUI), **multi-account auto-failover**, **effort control**, a **modern Web UI**, and a **Terminal CLI**.

---

## Features

- **OpenAI-Compatible API (`/v1/models`, `/v1/chat/completions`)** — Drop-in replacement for any OpenAI client, supporting both streaming and non-streaming responses.
- **Function / Tool Calling Support** — Translates OpenAI `tools` and `tool_calls` so AI coding agents like **Cline** can read/write files and run commands on your machine.
- **Autofetched Models** — Dynamically fetches the exact models available on your Claude.ai account tier (no outdated hardcoded presets).
- **Effort Control** — Switch reasoning effort (`default`, `low`, `medium`, `high`, `max`) via the Web UI, CLI, or `effort` / `reasoning_effort` in API requests.
- **Multi-Account Pool + Auto-Failover** — Add multiple Claude.ai accounts. When one account hits its usage limit (`429`) or expires (`401/403`), requests automatically switch to the next available account.
- **Built-in Web UI & Terminal CLI** — Chat directly in a dark-mode browser interface or in your terminal.
- **Cloudflare-Friendly** — Uses `curl_cffi` with Firefox TLS impersonation.

---

## Quick Start

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd <your-repo-folder>
pip install -r requirements.txt
```

### 2. Export Your `cookies.txt`

1. Install the **cookies.txt** extension in Firefox.
2. Log in to [https://claude.ai](https://claude.ai).
3. Click the `cookies.txt` extension icon and export cookies for `claude.ai`.
4. Save the file as `cookies.txt` in the project root directory.

> **Tip for multiple accounts:** Don't click "Log out" in Firefox (that invalidates the exported `sessionKey`). Instead, log into additional accounts inside a **Firefox Private Window** or **Firefox Multi-Account Containers**, export their `cookies.txt`, and add them via the **+ Add** button in the Web UI (or place them in `accounts/<name>.txt`).

### 3. Launch the API Server & Web UI

```bash
python server.py
```

- **Web UI:** `http://127.0.0.1:8000`
- **OpenAI API Base URL:** `http://127.0.0.1:8000/v1`

---

## Using with Cline / Cursor / OpenAI SDK

Point your client to:

- **Base URL:** `http://127.0.0.1:8000/v1`
- **API Key:** anything (e.g. `dummy`)
- **Model:** any model returned by `GET /v1/models` (e.g. `claude-sonnet-5-5`, `claude-haiku-5-5`)

### Example (`curl`)

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Account: default" \
  -d '{
    "model": "claude-haiku-5-5",
    "effort": "medium",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### Example (Python `openai` SDK)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="dummy")
resp = client.chat.completions.create(
    model="claude-sonnet-5-5",
    messages=[{"role": "user", "content": "Write a haiku about Python."}],
)
print(resp.choices[0].message.content)
```

---

## Terminal CLI Mode

Prefer chatting directly in the terminal?

```bash
python main.py
```

Commands inside the terminal chat:
- `/model` — Switch model
- `/effort [level]` — Switch effort (`default`, `low`, `medium`, `high`, `max`)
- `/new` — Start a new conversation
- `/help` — Show commands
- `/exit` — Quit

---

## Security Note

Never commit `cookies.txt` or the `accounts/` directory — they contain your live `sessionKey`. Both are excluded in `.gitignore`.

## Disclaimer

This project is for educational and personal use only and is not affiliated with Anthropic. Use responsibly and in accordance with Claude.ai's Terms of Service.
