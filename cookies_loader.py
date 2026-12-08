"""Parse Netscape-format cookies.txt files (e.g. from Firefox's cookies.txt extension)."""

from __future__ import annotations

from pathlib import Path


class CookieLoadError(Exception):
    """Raised when cookies.txt is missing, invalid, or lacks required Claude cookies."""


def load_claude_cookies(path: str | Path = "cookies.txt") -> dict[str, str]:
    """Load cookies for claude.ai from a Netscape cookies.txt file.

    Handles standard Netscape format lines as well as `#HttpOnly_` prefixed lines
    exported by browser extensions such as Firefox's `cookies.txt`.
    """
    cookie_path = Path(path)
    if not cookie_path.exists():
        raise CookieLoadError(
            f"Could not find '{cookie_path.resolve()}'.\n"
            "Export your claude.ai cookies using the Firefox 'cookies.txt' extension "
            "and place the file in this project directory as 'cookies.txt'."
        )

    cookies: dict[str, str] = {}
    raw_lines = cookie_path.read_text(encoding="utf-8", errors="replace").splitlines()

    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue

        # Browser extensions often prefix HttpOnly cookies with "#HttpOnly_"
        if stripped.startswith("#HttpOnly_"):
            stripped = stripped[len("#HttpOnly_") :]
        elif stripped.startswith("#"):
            continue

        parts = stripped.split("\t")
        if len(parts) < 7:
            continue

        domain, _flag, _path, _secure, _expiry, name, value = parts[:7]
        domain_clean = domain.lstrip(".").lower()

        if domain_clean == "claude.ai" or domain_clean.endswith(".claude.ai"):
            cookies[name] = value

    if not cookies:
        raise CookieLoadError(
            f"No claude.ai cookies found in '{cookie_path.name}'.\n"
            "Make sure you are logged into https://claude.ai in Firefox before exporting cookies.txt."
        )

    if "sessionKey" not in cookies:
        raise CookieLoadError(
            f"Found {len(cookies)} claude.ai cookies in '{cookie_path.name}', "
            "but 'sessionKey' is missing.\n"
            "Please log into https://claude.ai and re-export cookies.txt."
        )

    return cookies
