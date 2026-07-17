#!/usr/bin/env python3
"""Logging helpers: full HTTP dumps with secret masking (Day 17).

All log text is English. Secrets are NEVER printed: Authorization headers,
client_secret, tokens, passwords and similar fields are replaced with
``***REDACTED***`` in both headers and JSON bodies (object- and text-level).
"""

from __future__ import annotations

import json
import re

# Field names whose values must never appear in logs.
SENSITIVE_KEYS = [
    "client_secret", "secret", "access_token", "refresh_token", "id_token",
    "password", "signing_secret", "client_assertion", "private_key",
    "api_key", "authorization", "cookie",
]

REDACTED = "***REDACTED***"


def mask_headers(headers) -> dict:
    """Redact Authorization / Cookie headers; keep everything else."""
    out = {}
    for k, v in dict(headers).items():
        kl = k.lower()
        if kl == "authorization":
            # keep the scheme, hide the credential
            scheme = str(v).split(" ", 1)[0] if " " in str(v) else "Bearer"
            out[k] = f"{scheme} {REDACTED}"
        elif kl in ("cookie", "set-cookie"):
            out[k] = REDACTED
        else:
            out[k] = v
    return out


def mask_obj(obj):
    """Recursively redact sensitive values in a parsed JSON object."""
    if isinstance(obj, dict):
        return {k: (REDACTED if k.lower() in SENSITIVE_KEYS else mask_obj(v))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [mask_obj(x) for x in obj]
    return obj


# Redact "sensitive_key": "value" inside raw JSON text (covers cases where the
# body is a string we did not parse, e.g. an SSE frame).
_TEXT_RE = re.compile(
    r'("(?:%s)"\s*:\s*)"(?:[^"\\]|\\.)*"' % "|".join(re.escape(k) for k in SENSITIVE_KEYS),
    re.IGNORECASE,
)


def mask_text(text: str) -> str:
    if not text:
        return text
    return _TEXT_RE.sub(r'\1"%s"' % REDACTED, text)


def format_headers(headers) -> str:
    masked = mask_headers(headers)
    if not masked:
        return "  (none)"
    return "\n".join(f"  {k}: {v}" for k, v in masked.items())


def format_body(raw, *, limit: int = 20000) -> str:
    """Pretty, masked body for logs. Accepts bytes/str/obj. Truncates if huge."""
    if raw is None or raw == b"" or raw == "":
        return "  (empty)"
    text = None
    obj = None
    if isinstance(raw, (bytes, bytearray)):
        try:
            text = raw.decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            return f"  <{len(raw)} bytes binary>"
    elif isinstance(raw, str):
        text = raw
    else:
        obj = raw
    if obj is None and text is not None:
        try:
            obj = json.loads(text)
        except ValueError:
            masked = mask_text(text)
            return _indent(masked[:limit] + (" …(truncated)" if len(masked) > limit else ""))
    pretty = json.dumps(mask_obj(obj), ensure_ascii=False, indent=2)
    if len(pretty) > limit:
        pretty = pretty[:limit] + "\n  …(truncated)"
    return _indent(pretty)


def _indent(text: str) -> str:
    return "\n".join("  " + line for line in text.splitlines())
