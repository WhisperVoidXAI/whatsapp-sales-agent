"""WhatsApp Cloud API: webhook verification, signature check, payload parsing and sending."""
from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

MAX_TEXT = 4096  # Cloud API limit for a text body


@dataclass
class Inbound:
    wa_id: str          # message id from Meta, used to drop retries
    phone: str          # sender, international format without '+'
    name: str | None
    text: str
    kind: str           # text | button | interactive | unsupported


@dataclass
class StatusUpdate:
    wa_id: str
    status: str         # sent | delivered | read | failed


def verify_signature(app_secret: str, body: bytes, header: str | None) -> bool:
    """Meta signs every webhook POST with HMAC-SHA256 of the raw body using the app secret."""
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(app_secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header.removeprefix("sha256="))


def parse_webhook(payload: dict[str, Any]) -> tuple[list[Inbound], list[StatusUpdate]]:
    inbound: list[Inbound] = []
    statuses: list[StatusUpdate] = []
    for entry in payload.get("entry") or []:
        for change in entry.get("changes") or []:
            value = change.get("value") or {}
            names = {c.get("wa_id"): (c.get("profile") or {}).get("name") for c in value.get("contacts") or []}
            for m in value.get("messages") or []:
                kind = m.get("type", "")
                if kind == "text":
                    text = (m.get("text") or {}).get("body", "")
                elif kind == "button":
                    text = (m.get("button") or {}).get("text", "")
                elif kind == "interactive":
                    inter = m.get("interactive") or {}
                    picked = inter.get("button_reply") or inter.get("list_reply") or {}
                    text = picked.get("title", "")
                else:
                    # images, voice notes, stickers...: keep a marker so staff can see something arrived
                    text, kind = f"[{kind or 'unknown'} message]", "unsupported"
                if m.get("id") and m.get("from"):
                    inbound.append(Inbound(m["id"], m["from"], names.get(m["from"]), text.strip(), kind))
            for s in value.get("statuses") or []:
                if s.get("id") and s.get("status"):
                    statuses.append(StatusUpdate(s["id"], s["status"]))
    return inbound, statuses


def split_text(text: str, limit: int = MAX_TEXT) -> list[str]:
    """Split long replies on paragraph or line boundaries, never mid-word when avoidable."""
    parts, rest = [], text.strip()
    while len(rest) > limit:
        cut = max(rest.rfind("\n\n", 0, limit), rest.rfind("\n", 0, limit), rest.rfind(" ", 0, limit))
        cut = cut if cut > limit // 2 else limit
        parts.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    return [*parts, rest] if rest else parts


class Transport(Protocol):
    def send_text(self, phone: str, text: str) -> str | None: ...
    def mark_read(self, wa_id: str) -> None: ...


class SendError(RuntimeError):
    pass


class CloudAPITransport:
    def __init__(self, token: str, phone_number_id: str, api_version: str = "v25.0",
                 client: httpx.Client | None = None):
        self.url = f"https://graph.facebook.com/{api_version}/{phone_number_id}/messages"
        self.client = client or httpx.Client(timeout=15)
        self.headers = {"Authorization": f"Bearer {token}"}

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        resp = self.client.post(self.url, json={"messaging_product": "whatsapp", **body}, headers=self.headers)
        if resp.status_code >= 400:
            try:
                err = resp.json().get("error", {})
                detail = f"{err.get('code')}: {err.get('message')}"
            except ValueError:
                detail = resp.text[:200]
            raise SendError(f"WhatsApp API {resp.status_code} ({detail})")
        return resp.json()

    def send_text(self, phone: str, text: str) -> str | None:
        last_id = None
        for part in split_text(text):
            data = self._post({"to": phone, "type": "text", "text": {"body": part, "preview_url": False}})
            last_id = (data.get("messages") or [{}])[0].get("id")
        return last_id

    def mark_read(self, wa_id: str) -> None:
        try:
            self._post({"status": "read", "message_id": wa_id})
        except (SendError, httpx.HTTPError):
            pass  # read receipts are cosmetic; never fail a reply over them


class SimulatorTransport:
    """Nothing leaves the server: messages are only stored and streamed to the dashboard."""

    def send_text(self, phone: str, text: str) -> str | None:
        return None

    def mark_read(self, wa_id: str) -> None:
        return None
