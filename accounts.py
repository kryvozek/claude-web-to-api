"""Multi-account manager for Claude.ai cookies.txt files."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from claude_client import ClaudeWebClient, RateLimitError
from cookies_loader import CookieLoadError, load_claude_cookies

SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")
DEFAULT_RATE_LIMIT_COOLDOWN = 900.0  # 15 minutes fallback if resetsAt is absent


@dataclass
class AccountState:
    name: str
    path: Path
    client: ClaudeWebClient | None = None
    org_id: str | None = None
    org_name: str | None = None
    models: list[tuple[str, str]] = field(default_factory=list)
    fetched_live: bool = False
    error: str | None = None
    rate_limited_until: float = 0.0

    @property
    def is_rate_limited(self) -> bool:
        return time.time() < self.rate_limited_until


class AccountManager:
    """Manages multiple Claude.ai cookie files (root cookies.txt + accounts/*.txt)."""

    def __init__(self, base_dir: str | Path = ".") -> None:
        self.base_dir = Path(base_dir).resolve()
        self.accounts_dir = self.base_dir / "accounts"
        self.accounts_dir.mkdir(exist_ok=True)
        self.accounts: dict[str, AccountState] = {}
        self.active_name: str | None = None
        self._load_env_accounts()
        self.reload_accounts()

    def _load_env_accounts(self) -> None:
        """Restore accounts from environment variables (CLAUDE_COOKIES or CLAUDE_COOKIE_<NAME>).

        Accepts either full Netscape cookies.txt contents or a raw `sk-ant-...` sessionKey.
        """
        for key, raw_val in os.environ.items():
            val = raw_val.strip()
            if not val:
                continue
            if key == "CLAUDE_COOKIES":
                acc_name = "env_default"
            elif key.startswith("CLAUDE_COOKIE_"):
                suffix = key[len("CLAUDE_COOKIE_") :].lower()
                if not suffix:
                    continue
                acc_name = self.sanitize_name(suffix)
            else:
                continue

            # Allow pasting just the sessionKey (sk-ant-...) instead of full cookies.txt
            if "\t" not in val and val.startswith("sk-ant-"):
                val = (
                    "# Netscape HTTP Cookie File\n"
                    f".claude.ai\tTRUE\t/\tTRUE\t1999999999\tsessionKey\t{val}\n"
                )

            target = self.accounts_dir / f"{acc_name}.txt"
            target.write_text(val, encoding="utf-8")

    def reload_accounts(self) -> None:
        """Discover cookies.txt in project root and all *.txt files in accounts/."""
        discovered: dict[str, Path] = {}

        root_cookie = self.base_dir / "cookies.txt"
        if root_cookie.exists():
            discovered["default"] = root_cookie

        for file in sorted(self.accounts_dir.glob("*.txt")):
            name = file.stem
            if name not in discovered:
                discovered[name] = file

        # Preserve existing connected clients for unchanged paths
        new_accounts: dict[str, AccountState] = {}
        for name, path in discovered.items():
            existing = self.accounts.get(name)
            if existing and existing.path == path:
                new_accounts[name] = existing
            else:
                new_accounts[name] = AccountState(name=name, path=path)

        self.accounts = new_accounts

        if self.active_name not in self.accounts:
            self.active_name = next(iter(self.accounts), None)

    def sanitize_name(self, raw: str) -> str:
        cleaned = SAFE_NAME_RE.sub("-", raw.strip()).strip("-")
        if not cleaned:
            raise ValueError("Account name must contain letters or numbers.")
        return cleaned[:48]

    def add_account(self, raw_name: str, cookies_text: str) -> AccountState:
        """Save a new cookies.txt under accounts/<name>.txt, validate, and connect."""
        name = self.sanitize_name(raw_name)
        target = self.accounts_dir / f"{name}.txt"
        target.write_text(cookies_text, encoding="utf-8")

        # Validate immediately
        try:
            load_claude_cookies(target)
        except CookieLoadError:
            target.unlink(missing_ok=True)
            raise

        state = AccountState(name=name, path=target)
        self.accounts[name] = state
        self.active_name = name
        self.ensure_connected(name, force=True)
        return state

    def delete_account(self, name: str) -> None:
        state = self.accounts.get(name)
        if not state:
            raise KeyError(f"Account '{name}' not found.")
        if state.path.exists():
            state.path.unlink()
        del self.accounts[name]
        if self.active_name == name:
            self.active_name = next(iter(self.accounts), None)

    def select_account(self, name: str) -> AccountState:
        if name not in self.accounts:
            self.reload_accounts()
        if name not in self.accounts:
            raise KeyError(f"Account '{name}' not found.")
        self.active_name = name
        return self.ensure_connected(name)

    def get_active(self) -> AccountState:
        if not self.active_name or self.active_name not in self.accounts:
            self.reload_accounts()
        if not self.active_name:
            raise CookieLoadError(
                "No accounts configured. Add a cookies.txt file in the UI or project folder."
            )
        return self.ensure_connected(self.active_name)

    def get_account(self, name: str | None = None) -> AccountState:
        if not name:
            return self.get_active()
        if name not in self.accounts:
            self.reload_accounts()
        if name not in self.accounts:
            raise KeyError(f"Account '{name}' not found.")
        return self.ensure_connected(name)

    def mark_rate_limited(
        self,
        name: str,
        resets_at: float | None = None,
        default_cooldown: float = DEFAULT_RATE_LIMIT_COOLDOWN,
    ) -> None:
        state = self.accounts.get(name)
        if not state:
            return
        now = time.time()
        until = resets_at if (resets_at and resets_at > now) else (now + default_cooldown)
        state.rate_limited_until = until

    def get_available_account(
        self,
        preferred: str | None = None,
        exclude: set[str] | None = None,
    ) -> AccountState:
        """Return a connected, non-rate-limited account, auto-switching if needed."""
        self.reload_accounts()
        if not self.accounts:
            raise CookieLoadError(
                "No accounts configured. Add a cookies.txt file in the UI or project folder."
            )

        excluded = set(exclude or ())
        order: list[str] = []
        first = preferred or self.active_name
        if first and first in self.accounts:
            order.append(first)
        for name in self.accounts:
            if name not in order:
                order.append(name)

        last_err: Exception | None = None
        for name in order:
            if name in excluded:
                continue
            state = self.accounts[name]
            if state.is_rate_limited:
                continue
            try:
                connected = self.ensure_connected(name)
                self.active_name = name
                return connected
            except Exception as exc:
                last_err = exc
                continue

        # All accounts are rate-limited or unavailable
        limited_times = [
            s.rate_limited_until for s in self.accounts.values() if s.is_rate_limited
        ]
        if limited_times:
            earliest = min(limited_times)
            mins = max(1, int((earliest - time.time() + 59) // 60))
            raise RateLimitError(
                f"All accounts have reached their usage limits. Earliest reset in ~{mins} min.",
                resets_at=earliest,
            )
        if last_err:
            raise last_err
        raise RateLimitError("No available accounts.")

    def ensure_connected(self, name: str, force: bool = False) -> AccountState:
        state = self.accounts[name]
        if state.client and state.org_id and not force:
            return state

        try:
            cookies = load_claude_cookies(state.path)
            client = ClaudeWebClient(cookies)
            org_id, org_name = client.connect()
            models, fetched_live = client.fetch_models()
            state.client = client
            state.org_id = org_id
            state.org_name = org_name
            state.models = models
            state.fetched_live = fetched_live
            state.error = None
        except Exception as exc:
            state.error = str(exc)
            raise
        return state

    def list_summary(self) -> list[dict[str, Any]]:
        self.reload_accounts()
        items: list[dict[str, Any]] = []
        for name, state in self.accounts.items():
            items.append(
                {
                    "name": name,
                    "active": name == self.active_name,
                    "org_name": state.org_name,
                    "connected": state.client is not None and state.org_id is not None,
                    "model_count": len(state.models),
                    "error": state.error,
                    "is_root_default": state.path == (self.base_dir / "cookies.txt"),
                    "rate_limited": state.is_rate_limited,
                    "rate_limited_until": state.rate_limited_until if state.is_rate_limited else None,
                }
            )
        return items
