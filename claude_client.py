"""Lightweight client for Claude.ai's web API using browser cookies and curl_cffi."""

from __future__ import annotations

import json
import re
import urllib.parse
import uuid
from collections.abc import Iterator
from typing import Any

from curl_cffi import CurlMime, requests


BASE_URL = "https://claude.ai"

FALLBACK_MODELS: list[tuple[str, str]] = [
    ("Claude Sonnet 4.6", "claude-sonnet-4-6"),
    ("Claude Opus 4.6", "claude-opus-4-6"),
    ("Claude Haiku 4.5", "claude-haiku-4-5-20251001"),
    ("Claude Sonnet 4.5", "claude-sonnet-4-5-20250929"),
    ("Claude Opus 4.5", "claude-opus-4-5-20251101"),
]

EFFORT_LEVELS: list[tuple[str, str]] = [
    ("default", "Use Claude's default effort"),
    ("low", "Fastest, minimal reasoning"),
    ("medium", "Balanced speed and reasoning"),
    ("high", "Deeper reasoning"),
    ("max", "Maximum reasoning effort"),
]


class ClaudeAPIError(Exception):
    """Raised when Claude.ai returns an HTTP or API error."""


class AuthError(ClaudeAPIError):
    """Raised when an account's session cookie is expired or invalid (HTTP 401/403)."""


class RateLimitError(ClaudeAPIError):
    """Raised when an account hits Claude.ai's usage/rate limit."""

    def __init__(self, message: str, resets_at: float | None = None) -> None:
        super().__init__(message)
        self.resets_at = resets_at


def _is_rate_limit_message(text: str) -> bool:
    low = text.lower()
    return any(
        kw in low
        for kw in (
            "rate_limit",
            "rate limit",
            "too many requests",
            "usage limit",
            "message limit",
            "exceeded",
            "resetsat",
        )
    )


def _extract_resets_at(obj: Any) -> float | None:
    if isinstance(obj, dict):
        for key in ("resetsAt", "resets_at", "reset_at"):
            val = obj.get(key)
            if isinstance(val, (int, float)) and val > 0:
                return float(val)
        for v in obj.values():
            found = _extract_resets_at(v)
            if found:
                return found
    return None


class ClaudeWebClient:
    """Talks to claude.ai/api using exported browser cookies."""

    def __init__(self, cookies: dict[str, str], impersonate: str = "firefox") -> None:
        self.session = requests.Session(impersonate=impersonate)
        self.session.cookies.update(cookies)
        self.session.headers.update(
            {
                "Accept": "application/json",
                "Accept-Language": "en-US,en;q=0.9",
                "Origin": BASE_URL,
                "Referer": f"{BASE_URL}/",
                "DNT": "1",
            }
        )
        self.org_id: str | None = None
        self.org_name: str | None = None

    def connect(self) -> tuple[str, str]:
        """Verify cookies and fetch the active organization UUID and name."""
        url = f"{BASE_URL}/api/organizations"
        resp = self.session.get(url, timeout=30)
        self._raise_for_status(resp, "fetch organizations")

        orgs = resp.json()
        if not isinstance(orgs, list) or not orgs:
            raise ClaudeAPIError("No organizations returned for this account.")

        # Prefer an organization with chat capability if present
        chosen = orgs[0]
        for org in orgs:
            caps = org.get("capabilities") or []
            if "chat" in caps:
                chosen = org
                break

        self.org_id = chosen["uuid"]
        self.org_name = chosen.get("name") or self.org_id
        return self.org_id, self.org_name

    def fetch_models(self) -> tuple[list[tuple[str, str]], bool]:
        """Autofetch available models from claude.ai.

        Returns `(models, fetched_live)` where `models` is a list of
        `(display_name, model_id)` tuples and `fetched_live` is True when
        models were retrieved from the API rather than the fallback list.
        """
        if not self.org_id:
            self.connect()

        # Primary source: /api/account -> memberships[].organization.claude_ai_bootstrap_models_config
        try:
            resp = self.session.get(f"{BASE_URL}/api/account", timeout=20)
            if 200 <= resp.status_code < 300:
                account = resp.json()
                models = self._extract_account_models(account)
                if models:
                    return models, True
        except Exception:
            pass

        # Secondary fallback endpoints
        endpoints = [
            f"{BASE_URL}/api/organizations/{self.org_id}/model_configs",
            f"{BASE_URL}/api/organizations/{self.org_id}/models",
        ]

        for url in endpoints:
            try:
                resp = self.session.get(url, timeout=20)
                if not (200 <= resp.status_code < 300):
                    continue
                data = resp.json()
            except Exception:
                continue

            models = self._extract_models(data)
            if models:
                return models, True

        return list(FALLBACK_MODELS), False

    def _extract_account_models(self, account: Any) -> list[tuple[str, str]]:
        """Extract active models from /api/account's claude_ai_bootstrap_models_config."""
        if not isinstance(account, dict):
            return []

        memberships = account.get("memberships") or []
        chosen_org: dict[str, Any] = {}
        chosen_configs: list[dict[str, Any]] = []

        for membership in memberships:
            org = (membership or {}).get("organization") or {}
            configs = org.get("claude_ai_bootstrap_models_config")
            if isinstance(configs, list) and configs:
                if org.get("uuid") == self.org_id or not chosen_configs:
                    chosen_org = org
                    chosen_configs = configs
                    if org.get("uuid") == self.org_id:
                        break

        # Detect free tier so we don't list paid-only models (Opus / Fable / Mythos)
        caps = set(chosen_org.get("capabilities") or [])
        billing_type = chosen_org.get("billing_type")
        paid_caps = {"claude_pro", "claude_max", "raven", "enterprise", "team"}
        is_free_tier = (not billing_type) and not (caps & paid_caps)
        paid_only_families = ("opus", "fable", "mythos")

        primary: list[tuple[str, str]] = []
        overflow: list[tuple[str, str]] = []
        seen: set[str] = set()

        for item in chosen_configs:
            if not isinstance(item, dict):
                continue
            if item.get("inactive") is True or item.get("enabled") is False:
                continue
            model_id = item.get("model")
            if not isinstance(model_id, str) or not model_id.strip() or model_id in seen:
                continue
            if is_free_tier and any(fam in model_id.lower() for fam in paid_only_families):
                continue
            seen.add(model_id)
            name = (item.get("name") or "").strip() or self._format_model_name(model_id)
            if item.get("overflow") is True:
                overflow.append((f"{name} [more]", model_id))
            else:
                primary.append((name, model_id))

        return primary + overflow

    @classmethod
    def _extract_models(cls, data: Any) -> list[tuple[str, str]]:
        """Recursively extract `(display_name, model_id)` pairs from API JSON."""
        found: list[tuple[str, str]] = []
        seen: set[str] = set()

        def add_model(model_id: str, label: str | None = None) -> None:
            mid = model_id.strip()
            if not mid or mid in seen or not mid.startswith("claude-"):
                return
            seen.add(mid)
            display = (label or "").strip() or cls._format_model_name(mid)
            found.append((display, mid))

        def walk(obj: Any) -> None:
            if isinstance(obj, dict):
                # Direct model descriptor object
                raw_id = obj.get("model") or obj.get("model_id") or obj.get("id")
                if isinstance(raw_id, str) and raw_id.startswith("claude-"):
                    if obj.get("inactive") is True or obj.get("enabled") is False:
                        return
                    label = (
                        obj.get("display_name")
                        or obj.get("name")
                        or obj.get("label")
                        or obj.get("title")
                    )
                    add_model(raw_id, label if isinstance(label, str) else None)
                for val in obj.values():
                    walk(val)
            elif isinstance(obj, list):
                for item in obj:
                    if isinstance(item, str) and item.startswith("claude-"):
                        add_model(item)
                    else:
                        walk(item)

        walk(data)
        return found

    @staticmethod
    def _format_model_name(model_id: str) -> str:
        """Turn a slug like 'claude-sonnet-4-6' into 'Claude Sonnet 4.6'."""
        parts = model_id.split("-")
        words: list[str] = []
        i = 0
        while i < len(parts):
            part = parts[i]
            # Drop 8-digit date suffixes like 20251001
            if len(part) == 8 and part.isdigit():
                i += 1
                continue
            # Combine version pairs like 4-6 -> 4.6
            if (
                part.isdigit()
                and i + 1 < len(parts)
                and parts[i + 1].isdigit()
                and len(parts[i + 1]) <= 2
            ):
                words.append(f"{part}.{parts[i + 1]}")
                i += 2
                continue
            words.append(part.capitalize())
            i += 1
        return " ".join(words) if words else model_id

    def create_conversation(self, model: str | None = None, name: str = "") -> str:
        """Create a new chat conversation and return its UUID."""
        if not self.org_id:
            self.connect()

        conv_id = str(uuid.uuid4())
        url = f"{BASE_URL}/api/organizations/{self.org_id}/chat_conversations"
        payload: dict[str, Any] = {
            "uuid": conv_id,
            "name": name,
        }
        if model:
            payload["model"] = model

        resp = self.session.post(url, json=payload, timeout=30)
        self._raise_for_status(resp, "create conversation")
        data = resp.json()
        return data.get("uuid", conv_id)

    def upload_file(
        self,
        file_bytes: bytes,
        filename: str,
        mime_type: str = "application/octet-stream",
    ) -> str:
        """Upload a file (e.g. image/PDF) to Claude.ai and return its file_uuid."""
        if not self.org_id:
            self.connect()

        url = f"{BASE_URL}/api/{self.org_id}/upload"
        mp = CurlMime()
        mp.addpart(
            name="file",
            content_type=mime_type,
            filename=filename,
            data=file_bytes,
        )
        headers = {
            "Accept": "application/json",
            "Origin": BASE_URL,
            "Referer": f"{BASE_URL}/",
        }
        resp = self.session.post(url, multipart=mp, headers=headers, timeout=60)
        self._raise_for_status(resp, "upload file")
        data = resp.json()
        file_uuid = data.get("file_uuid") or data.get("uuid")
        if not file_uuid:
            raise ClaudeAPIError(f"Upload succeeded but no file_uuid returned: {data}")
        return str(file_uuid)

    def download_container_file(self, conversation_id: str, file_path: str) -> bytes:
        """Download a file created in Claude.ai's container (e.g. /mnt/user-data/outputs/...)."""
        if not self.org_id:
            self.connect()

        encoded = urllib.parse.quote(file_path, safe="")
        urls = [
            f"{BASE_URL}/api/organizations/{self.org_id}/conversations/{conversation_id}/wiggle/download-file?path={encoded}",
            f"{BASE_URL}/api/organizations/{self.org_id}/chat_conversations/{conversation_id}/wiggle/download-file?path={encoded}",
        ]
        last_resp = None
        for url in urls:
            resp = self.session.get(url, timeout=60)
            if 200 <= resp.status_code < 300:
                return bytes(resp.content)
            last_resp = resp
        if last_resp is not None:
            self._raise_for_status(last_resp, f"download file {file_path}")
        raise ClaudeAPIError(f"Failed to download file {file_path}")

    def send_message(
        self,
        conversation_id: str,
        prompt: str,
        model: str,
        effort: str = "default",
        files: list[str] | None = None,
        timezone: str = "UTC",
    ) -> Iterator[tuple[str, str]]:
        """Send a message to a conversation and yield `(kind, text)` chunks.

        `kind` is either `"text"` or `"thinking"`.
        """
        if not self.org_id:
            self.connect()

        url = (
            f"{BASE_URL}/api/organizations/{self.org_id}"
            f"/chat_conversations/{conversation_id}/completion"
        )
        payload: dict[str, Any] = {
            "prompt": prompt,
            "timezone": timezone,
            "model": model,
            "attachments": [],
            "files": files or [],
        }
        if effort and effort != "default":
            payload["effort"] = effort

        headers = {
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
            "Origin": BASE_URL,
            "Referer": f"{BASE_URL}/chat/{conversation_id}",
        }

        resp = self.session.post(
            url,
            json=payload,
            headers=headers,
            stream=True,
            timeout=120,
        )
        self._raise_for_status(resp, "send message")

        tool_json_buf: list[str] = []
        emitted_files: set[str] = set()

        def _extract_output_paths(text: str) -> list[str]:
            found: list[str] = []
            for p in re.findall(r"/mnt/user-data/outputs/[^\s\"'\\,}\]]+", text):
                if p not in emitted_files:
                    emitted_files.add(p)
                    found.append(p)
            return found

        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue

            data_str = line[len("data:") :].strip()
            if not data_str or data_str == "[DONE]":
                continue

            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if not isinstance(event, dict):
                continue

            # Error event from Claude
            if event.get("type") == "error" or "error" in event:
                err = event.get("error")
                msg = err.get("message") if isinstance(err, dict) else str(err)
                err_type = err.get("type", "") if isinstance(err, dict) else ""
                if err_type == "rate_limit_error" or _is_rate_limit_message(f"{err_type} {msg}"):
                    raise RateLimitError(
                        f"Claude rate limit: {msg}",
                        resets_at=_extract_resets_at(event),
                    )
                raise ClaudeAPIError(f"Claude error: {msg}")

            # Format 1: legacy web completion event
            if "completion" in event and isinstance(event["completion"], str):
                chunk = event["completion"]
                if chunk:
                    yield ("text", chunk)
                continue

            # Format 2: Anthropic content_block_delta event
            if event.get("type") == "content_block_delta":
                delta = event.get("delta") or {}
                delta_type = delta.get("type")
                if delta_type == "text_delta" and delta.get("text"):
                    yield ("text", delta["text"])
                elif delta_type == "thinking_delta" and delta.get("thinking"):
                    yield ("thinking", delta["thinking"])
                elif delta_type == "input_json_delta" and delta.get("partial_json"):
                    tool_json_buf.append(delta["partial_json"])

            elif event.get("type") == "content_block_stop" and tool_json_buf:
                joined = "".join(tool_json_buf)
                tool_json_buf.clear()
                for p in _extract_output_paths(joined):
                    yield ("file", p)

            # Also check complete event payloads (e.g. tool_result blocks)
            raw_event_str = json.dumps(event, ensure_ascii=False)
            if "/mnt/user-data/outputs/" in raw_event_str:
                for p in _extract_output_paths(raw_event_str):
                    yield ("file", p)

        if tool_json_buf:
            for p in _extract_output_paths("".join(tool_json_buf)):
                yield ("file", p)

    @staticmethod
    def _raise_for_status(resp: Any, action: str) -> None:
        if 200 <= resp.status_code < 300:
            return

        snippet = ""
        parsed_json: Any = None
        try:
            snippet = resp.text[:400].strip()
            parsed_json = resp.json()
        except Exception:
            pass

        if resp.status_code == 429 or _is_rate_limit_message(snippet):
            raise RateLimitError(
                f"Rate limit reached while trying to {action} (HTTP {resp.status_code}).\nResponse: {snippet}",
                resets_at=_extract_resets_at(parsed_json),
            )

        if resp.status_code in (401, 403):
            raise AuthError(
                f"Failed to {action} (HTTP {resp.status_code}). "
                "Your cookies.txt may be expired or invalidated (e.g. if you logged out in Firefox). "
                "Re-export cookies.txt for this account.\n"
                f"Response: {snippet}"
            )

        raise ClaudeAPIError(
            f"Failed to {action} (HTTP {resp.status_code}).\nResponse: {snippet}"
        )
