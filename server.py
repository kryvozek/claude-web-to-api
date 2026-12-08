"""FastAPI server providing an OpenAI-compatible API, multi-account switching, and a web UI."""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from accounts import AccountManager
from claude_client import AuthError, ClaudeAPIError, EFFORT_LEVELS, RateLimitError
from cookies_loader import CookieLoadError

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Claude Web2API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

manager = AccountManager(BASE_DIR)
VALID_EFFORTS = {level for level, _ in EFFORT_LEVELS}


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class AddAccountRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=48)
    cookies_text: str = Field(..., min_length=10)


class WebChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    model: str
    effort: str = "default"
    conversation_id: str | None = None
    account: str | None = None


class OpenAIMessage(BaseModel):
    role: str
    content: Any = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class OpenAIChatRequest(BaseModel):
    model: str
    messages: list[OpenAIMessage]
    stream: bool = False
    effort: str | None = None
    reasoning_effort: str | None = None
    account: str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None


TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>")


def _build_tools_instruction(tools: list[dict[str, Any]]) -> str:
    """Build a strict system instruction teaching Claude to emit <tool_call> blocks."""
    tool_specs: list[str] = []
    for t in tools:
        fn = t.get("function") if t.get("type") == "function" else t
        if not isinstance(fn, dict):
            continue
        name = fn.get("name", "unknown")
        desc = fn.get("description", "")
        params = json.dumps(fn.get("parameters", {}), ensure_ascii=False)
        tool_specs.append(f"- {name}: {desc}\n  Parameters JSON Schema: {params}")

    return (
        "IMPORTANT TOOL CALLING INSTRUCTIONS:\n"
        "You are acting as a coding assistant inside the user's IDE (e.g. Cline). "
        "You have direct access to the user's machine ONLY through the tools listed below. "
        "Do NOT use Claude.ai's built-in container, bash, or file-creation tools, and do NOT say you cannot access the user's files.\n"
        "Whenever you need to invoke a tool, output a block in this EXACT format:\n"
        "<tool_call>\n"
        '{"name": "tool_name", "arguments": {"arg1": "value1"}}\n'
        "</tool_call>\n"
        "You may output multiple <tool_call> blocks if needed. "
        "Arguments MUST be a valid JSON object matching the tool's schema.\n\n"
        "Available tools:\n" + "\n".join(tool_specs)
    )


def _extract_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract <tool_call>{...}</tool_call> blocks and return (clean_text, openai_tool_calls)."""
    calls: list[dict[str, Any]] = []
    for idx, match in enumerate(TOOL_CALL_RE.finditer(text)):
        raw_json = match.group(1)
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        name = parsed.get("name")
        args = parsed.get("arguments", {})
        if not isinstance(name, str) or not name:
            continue
        args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        calls.append(
            {
                "index": idx,
                "id": f"call_{uuid.uuid4().hex[:20]}",
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )

    clean_text = TOOL_CALL_RE.sub("", text).strip()
    return clean_text, calls


def _format_messages_as_prompt(
    messages: list[OpenAIMessage],
    tools: list[dict[str, Any]] | None = None,
) -> str:
    """Convert OpenAI-style chat messages (including tool calls/results) into a prompt."""
    parts: list[str] = []
    if tools:
        parts.append(_build_tools_instruction(tools))

    for msg in messages:
        content = msg.content
        if isinstance(content, list):
            text_pieces = [
                item.get("text", "")
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            content_str = "\n".join(p for p in text_pieces if p)
        else:
            content_str = str(content or "")

        if msg.role == "tool":
            tid = msg.tool_call_id or ""
            parts.append(f"Tool Result ({tid}):\n{content_str}")
            continue

        if msg.role == "assistant" and msg.tool_calls:
            tc_blocks = []
            for tc in msg.tool_calls:
                fn = tc.get("function") or {}
                tc_blocks.append(
                    f"<tool_call>\n{json.dumps({'name': fn.get('name'), 'arguments': fn.get('arguments')}, ensure_ascii=False)}\n</tool_call>"
                )
            combined = "\n".join(p for p in [content_str, *tc_blocks] if p)
            parts.append(f"Assistant: {combined}")
            continue

        if len(messages) == 1 and msg.role == "user" and not tools:
            return content_str

        role_label = msg.role.capitalize()
        parts.append(f"{role_label}: {content_str}")

    if tools:
        tool_names = [
            (t.get("function") or t).get("name", "")
            for t in tools
            if isinstance(t, dict)
        ]
        names_str = ", ".join(n for n in tool_names if n)
        parts.append(
            "REMINDER: Do NOT try to use Anthropic's built-in container or native tool calls "
            "(they do not have access to the user's machine). "
            f"To use any of the IDE tools ({names_str}), you MUST write a plain-text "
            "<tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call> block directly in your response. "
            "The IDE client will parse that block and execute it on the user's computer."
        )

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Web UI & Account Management endpoints
# ---------------------------------------------------------------------------


@app.get("/")
def serve_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    accounts = manager.list_summary()
    active_info: dict[str, Any] | None = None
    models: list[dict[str, str]] = []
    fetched_live = False
    error: str | None = None

    if manager.active_name:
        try:
            state = manager.get_active()
            active_info = {
                "name": state.name,
                "org_id": state.org_id,
                "org_name": state.org_name,
            }
            models = [{"name": label, "id": mid} for label, mid in state.models]
            fetched_live = state.fetched_live
        except Exception as exc:
            error = str(exc)

    return {
        "active_account": active_info,
        "accounts": manager.list_summary(),
        "models": models,
        "fetched_live": fetched_live,
        "effort_levels": [{"id": lvl, "description": desc} for lvl, desc in EFFORT_LEVELS],
        "error": error,
    }


@app.get("/api/accounts")
def list_accounts() -> dict[str, Any]:
    return {"accounts": manager.list_summary(), "active": manager.active_name}


@app.post("/api/accounts")
def add_account(req: AddAccountRequest) -> dict[str, Any]:
    try:
        state = manager.add_account(req.name, req.cookies_text)
    except (ValueError, CookieLoadError, ClaudeAPIError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "ok": True,
        "account": state.name,
        "org_name": state.org_name,
        "models": [{"name": label, "id": mid} for label, mid in state.models],
    }


@app.post("/api/accounts/{name}/select")
def select_account(name: str) -> dict[str, Any]:
    try:
        state = manager.select_account(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "ok": True,
        "account": state.name,
        "org_name": state.org_name,
        "models": [{"name": label, "id": mid} for label, mid in state.models],
        "fetched_live": state.fetched_live,
    }


@app.delete("/api/accounts/{name}")
def delete_account(name: str) -> dict[str, Any]:
    try:
        manager.delete_account(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, "active": manager.active_name}


@app.post("/api/chat")
def web_chat(req: WebChatRequest) -> StreamingResponse:
    effort = req.effort if req.effort in VALID_EFFORTS else "default"

    def event_stream():
        tried: set[str] = set()
        switched_from: str | None = None
        preferred = req.account
        requested_conv = req.conversation_id

        while True:
            try:
                state = manager.get_available_account(preferred=preferred, exclude=tried)
            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"
                return

            tried.add(state.name)
            client = state.client
            assert client is not None

            # Only reuse conversation_id if we are still on the same account
            conv_id = requested_conv if (requested_conv and state.name == req.account) else None
            emitted_any = False

            try:
                if not conv_id:
                    conv_id = client.create_conversation(model=req.model)

                meta_evt: dict[str, Any] = {
                    "type": "meta",
                    "conversation_id": conv_id,
                    "account": state.name,
                    "org_name": state.org_name,
                }
                if switched_from or (req.account and state.name != req.account):
                    meta_evt["switched_from"] = switched_from or req.account
                yield f"data: {json.dumps(meta_evt)}\n\n"

                for kind, chunk in client.send_message(
                    conv_id, req.message, model=req.model, effort=effort
                ):
                    emitted_any = True
                    yield f"data: {json.dumps({'type': kind, 'text': chunk})}\n\n"

                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                return
            except (RateLimitError, AuthError) as exc:
                if isinstance(exc, RateLimitError):
                    manager.mark_rate_limited(state.name, exc.resets_at)
                else:
                    state.error = "Session expired"
                    state.client = None
                if emitted_any:
                    yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"
                    return
                switched_from = switched_from or state.name
                preferred = None
                requested_conv = None
                continue
            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"
                return

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# OpenAI-compatible API (/v1/models & /v1/chat/completions)
# ---------------------------------------------------------------------------


@app.get("/v1/models")
def openai_list_models(x_account: str | None = Header(default=None)) -> dict[str, Any]:
    try:
        state = manager.get_account(x_account)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "created": now,
                "owned_by": "anthropic",
                "display_name": label,
            }
            for label, model_id in state.models
        ],
    }


@app.post("/v1/chat/completions")
def openai_chat_completions(
    req: OpenAIChatRequest,
    x_account: str | None = Header(default=None),
):
    preferred_account = req.account or x_account
    effort = req.effort or req.reasoning_effort or "default"
    if effort not in VALID_EFFORTS:
        effort = "default"

    prompt = _format_messages_as_prompt(req.messages, tools=req.tools)
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    has_tools = bool(req.tools)

    if req.stream:

        def sse_generator():
            tried: set[str] = set()
            preferred = preferred_account
            while True:
                try:
                    state = manager.get_available_account(preferred=preferred, exclude=tried)
                except Exception as exc:
                    err_payload = {"error": {"message": str(exc), "type": "rate_limit_error"}}
                    yield f"data: {json.dumps(err_payload)}\n\n"
                    return

                tried.add(state.name)
                client = state.client
                assert client is not None
                emitted_any = False

                try:
                    conv_id = client.create_conversation(model=req.model)
                    if has_tools:
                        # Buffer text so we can parse <tool_call> blocks into OpenAI tool_calls
                        buffered_text: list[str] = []
                        for kind, chunk in client.send_message(
                            conv_id, prompt, model=req.model, effort=effort
                        ):
                            if kind == "thinking":
                                emitted_any = True
                                payload = {
                                    "id": completion_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": req.model,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {"reasoning_content": chunk},
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                                yield f"data: {json.dumps(payload)}\n\n"
                            else:
                                buffered_text.append(chunk)

                        full_text = "".join(buffered_text)
                        clean_text, tool_calls = _extract_tool_calls(full_text)
                        if clean_text:
                            payload = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"role": "assistant", "content": clean_text},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(payload)}\n\n"

                        if tool_calls:
                            tc_payload = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"role": "assistant", "tool_calls": tool_calls},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(tc_payload)}\n\n"

                        finish_reason = "tool_calls" if tool_calls else "stop"
                        end_payload = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        }
                        yield f"data: {json.dumps(end_payload)}\n\n"
                        yield "data: [DONE]\n\n"
                        return

                    for kind, chunk in client.send_message(
                        conv_id, prompt, model=req.model, effort=effort
                    ):
                        emitted_any = True
                        delta = (
                            {"reasoning_content": chunk}
                            if kind == "thinking"
                            else {"content": chunk}
                        )
                        payload = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(payload)}\n\n"

                    end_payload = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    yield f"data: {json.dumps(end_payload)}\n\n"
                    yield "data: [DONE]\n\n"
                    return
                except (RateLimitError, AuthError) as exc:
                    if isinstance(exc, RateLimitError):
                        manager.mark_rate_limited(state.name, exc.resets_at)
                    else:
                        state.error = "Session expired"
                        state.client = None
                    if emitted_any:
                        err_payload = {"error": {"message": str(exc), "type": "rate_limit_error"}}
                        yield f"data: {json.dumps(err_payload)}\n\n"
                        return
                    preferred = None
                    continue
                except Exception as exc:
                    err_payload = {"error": {"message": str(exc), "type": "api_error"}}
                    yield f"data: {json.dumps(err_payload)}\n\n"
                    return

        return StreamingResponse(sse_generator(), media_type="text/event-stream")

    # Non-streaming response with automatic rate-limit failover
    tried: set[str] = set()
    preferred = preferred_account
    while True:
        try:
            state = manager.get_available_account(preferred=preferred, exclude=tried)
        except RateLimitError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        tried.add(state.name)
        client = state.client
        assert client is not None
        text_parts: list[str] = []
        thinking_parts: list[str] = []

        try:
            conv_id = client.create_conversation(model=req.model)
            for kind, chunk in client.send_message(
                conv_id, prompt, model=req.model, effort=effort
            ):
                if kind == "thinking":
                    thinking_parts.append(chunk)
                else:
                    text_parts.append(chunk)
            break
        except (RateLimitError, AuthError) as exc:
            if isinstance(exc, RateLimitError):
                manager.mark_rate_limited(state.name, exc.resets_at)
            else:
                state.error = "Session expired"
                state.client = None
            preferred = None
            continue
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    full_text = "".join(text_parts)
    if has_tools:
        clean_text, tool_calls = _extract_tool_calls(full_text)
        message: dict[str, Any] = {"role": "assistant", "content": clean_text or None}
        if tool_calls:
            message["tool_calls"] = [
                {k: v for k, v in tc.items() if k != "index"} for tc in tool_calls
            ]
        finish_reason = "tool_calls" if tool_calls else "stop"
    else:
        message = {"role": "assistant", "content": full_text}
        finish_reason = "stop"

    if thinking_parts:
        message["reasoning_content"] = "".join(thinking_parts)

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": req.model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
