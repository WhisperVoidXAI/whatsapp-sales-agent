"""Conversation service: one place that stores messages, runs the agent, sends replies and tells the
dashboard what happened. Used by the WhatsApp webhook, the simulator and the staff dashboard alike."""
from __future__ import annotations

import asyncio
import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .agent import SalesAgent
from .db import connect
from .whatsapp import SendError, Transport

SESSION_WINDOW = timedelta(hours=24)  # WhatsApp: free-form replies only within 24h of the customer's last message

ORDER_FLOW = {"confirmed": {"shipped", "cancelled"}, "shipped": {"delivered"}, "delivered": set(), "cancelled": set()}
ORDER_NOTICE = {
    "shipped": "📦 طلبك رقم {id} تم شحنه وسيصلك خلال {days} أيام عمل. شكراً لاختيارك {store}.",
    "delivered": "✅ تم تسليم طلبك رقم {id}. نتمنى أن تعجبك الروائح! إذا احتجت أي شيء نحن هنا.",
    "cancelled": "تم إلغاء طلبك رقم {id}. إذا كان هذا بالخطأ راسلنا وسنساعدك.",
}


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def _ts(dt: datetime) -> str:
    return dt.isoformat(sep=" ")


class EventBus:
    """Fan-out of live events to dashboard SSE streams. publish() is safe from worker threads."""

    def __init__(self):
        self._subs: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []
        self._lock = threading.Lock()

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=500)
        with self._lock:
            self._subs.append((asyncio.get_running_loop(), q))
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subs = [s for s in self._subs if s[1] is not q]

    def publish(self, event: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subs)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(self._put, q, event)
            except RuntimeError:
                pass  # loop closed

    @staticmethod
    def _put(q: asyncio.Queue, event: dict[str, Any]) -> None:
        if not q.full():
            q.put_nowait(event)


class ConversationError(Exception):
    pass


class ConversationService:
    def __init__(self, db_path: Path, agent: SalesAgent, transport: Transport, bus: EventBus,
                 store_name: str = "المتجر"):
        self.db_path, self.agent, self.transport, self.bus = db_path, agent, transport, bus
        self.store_name = store_name
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    def _lock(self, phone: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(phone, threading.Lock())

    # -------------------------------------------------------------- storage helpers
    def _store(self, conn, phone: str, direction: str, author: str, text: str, wa_id: str | None = None,
               status: str = "stored") -> dict[str, Any]:
        now = _ts(utcnow())
        cur = conn.execute("INSERT INTO messages (phone, direction, author, text, wa_id, status, created_at) "
                           "VALUES (?,?,?,?,?,?,?)", (phone, direction, author, text, wa_id, status, now))
        conn.execute("UPDATE conversations SET last_message_at = ?, last_preview = ? WHERE phone = ?",
                     (now, text[:120], phone))
        return {"id": cur.lastrowid, "phone": phone, "direction": direction, "author": author, "text": text,
                "status": status, "created_at": now}

    def conversation(self, phone: str) -> dict[str, Any] | None:
        with connect(self.db_path) as conn:
            row = conn.execute("SELECT * FROM conversations WHERE phone = ?", (phone,)).fetchone()
        return dict(row) if row else None

    def _send(self, phone: str, author: str, text: str) -> dict[str, Any]:
        """Store an outgoing message, deliver it on the conversation's channel, publish it."""
        conv = self.conversation(phone)
        with connect(self.db_path) as conn:
            msg = self._store(conn, phone, "out", author, text,
                              status="sending" if conv and conv["channel"] == "whatsapp" else "stored")
        if conv and conv["channel"] == "whatsapp":
            try:
                wa_id = self.transport.send_text(phone, text)
                msg["status"], msg["wa_id"] = "sent", wa_id
            except SendError as exc:
                msg["status"], msg["error"] = "failed", str(exc)
            with connect(self.db_path) as conn:
                conn.execute("UPDATE messages SET status = ?, wa_id = ? WHERE id = ?",
                             (msg["status"], msg.get("wa_id"), msg["id"]))
        self.bus.publish({"type": "message", "message": msg, "conversation": self.conversation(phone)})
        return msg

    # -------------------------------------------------------------- inbound
    def receive(self, phone: str, text: str, name: str | None = None, channel: str = "simulator",
                wa_id: str | None = None) -> dict[str, Any] | None:
        """Handle one customer message end to end. Returns None for a duplicate delivery."""
        text = (text or "").strip()[:4000]
        if not text:
            return None
        with self._lock(phone):
            with connect(self.db_path) as conn:
                if wa_id and conn.execute("SELECT 1 FROM messages WHERE wa_id = ?", (wa_id,)).fetchone():
                    return None  # Meta retries a webhook until it gets 200: ignore the repeat
                now = _ts(utcnow())
                conn.execute(
                    "INSERT INTO conversations (phone, name, channel, created_at) VALUES (?,?,?,?) "
                    "ON CONFLICT(phone) DO UPDATE SET name = COALESCE(conversations.name, excluded.name)",
                    (phone, name, channel, now))
                conn.execute("UPDATE conversations SET unread = unread + 1, last_inbound_at = ? WHERE phone = ?",
                             (now, phone))
                inbound = self._store(conn, phone, "in", "customer", text, wa_id=wa_id, status="received")
            if wa_id:
                self.transport.mark_read(wa_id)
            conv = self.conversation(phone)
            self.bus.publish({"type": "message", "message": inbound, "conversation": conv})
            if conv["mode"] != "bot":
                return {"inbound": inbound, "reply": None, "mode": conv["mode"]}

            self.bus.publish({"type": "typing", "phone": phone})
            result: dict[str, Any] = {}
            for event in self.agent.run(phone, text, message_id=inbound["id"]):
                if event["type"] == "done":
                    result = event
                else:
                    self.bus.publish({"type": "trace_step", "phone": phone, "step": event})
            reply = self._send(phone, "bot", result["answer"])
            with connect(self.db_path) as conn:
                conn.execute("INSERT INTO traces (phone, message_id, reply_id, steps_json, latency_ms) "
                             "VALUES (?,?,?,?,?)",
                             (phone, inbound["id"], reply["id"],
                              json.dumps(result["steps"], ensure_ascii=False, default=str), result["latency_ms"]))
            conv = self.conversation(phone)
            self.bus.publish({"type": "conversation", "conversation": conv})
            if any(s["type"] == "tool_result" and s["tool"] in ("place_order", "cancel_order") and s["ok"]
                   for s in result["steps"]):
                self.bus.publish({"type": "orders_changed"})
            return {"inbound": inbound, "reply": reply, "mode": conv["mode"], "latency_ms": result["latency_ms"],
                    "steps": result["steps"]}

    def update_status(self, wa_id: str, status: str) -> None:
        with connect(self.db_path) as conn:
            row = conn.execute("SELECT id, phone FROM messages WHERE wa_id = ?", (wa_id,)).fetchone()
            if not row:
                return
            conn.execute("UPDATE messages SET status = ? WHERE id = ?", (status, row["id"]))
        self.bus.publish({"type": "status", "phone": row["phone"], "message_id": row["id"], "status": status})

    # -------------------------------------------------------------- staff
    def _check_window(self, conv: dict[str, Any]) -> None:
        if conv["channel"] != "whatsapp":
            return
        last = conv["last_inbound_at"]
        if not last or utcnow() - datetime.fromisoformat(last) > SESSION_WINDOW:
            raise ConversationError("WhatsApp only allows free-form messages within 24 hours of the customer's "
                                    "last message. Use an approved template to reach this customer.")

    def staff_reply(self, phone: str, text: str) -> dict[str, Any]:
        conv = self.conversation(phone)
        if not conv:
            raise ConversationError("Unknown conversation")
        text = text.strip()
        if not text:
            raise ConversationError("Empty message")
        self._check_window(conv)
        with connect(self.db_path) as conn:  # a human writing means a human owns the conversation now
            conn.execute("UPDATE conversations SET mode = 'human', unread = 0, "
                         "handoff_reason = COALESCE(handoff_reason, 'Taken over by staff') WHERE phone = ?", (phone,))
        return self._send(phone, "staff", text)

    def set_mode(self, phone: str, mode: str) -> dict[str, Any]:
        if mode not in ("bot", "human"):
            raise ConversationError("mode must be bot or human")
        with connect(self.db_path) as conn:
            cur = conn.execute("UPDATE conversations SET mode = ?, handoff_reason = CASE WHEN ? = 'bot' THEN NULL "
                               "ELSE COALESCE(handoff_reason, 'Taken over by staff') END WHERE phone = ?",
                               (mode, mode, phone))
            if not cur.rowcount:
                raise ConversationError("Unknown conversation")
        conv = self.conversation(phone)
        self.bus.publish({"type": "conversation", "conversation": conv})
        return conv

    def mark_read(self, phone: str) -> None:
        with connect(self.db_path) as conn:
            conn.execute("UPDATE conversations SET unread = 0 WHERE phone = ?", (phone,))
        self.bus.publish({"type": "conversation", "conversation": self.conversation(phone)})

    def update_order(self, order_id: int, status: str) -> dict[str, Any]:
        with connect(self.db_path) as conn:
            order = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
            if not order:
                raise ConversationError("Unknown order")
            if status not in ORDER_FLOW.get(order["status"], set()):
                raise ConversationError(f"Cannot move an order from {order['status']} to {status}")
            conn.execute("UPDATE orders SET status = ?, updated_at = datetime('now') WHERE id = ?", (status, order_id))
            if status == "cancelled":
                for it in conn.execute("SELECT product_id, qty FROM order_items WHERE order_id = ?", (order_id,)):
                    conn.execute("UPDATE products SET stock = stock + ? WHERE id = ?", (it["qty"], it["product_id"]))
        note = None
        conv = self.conversation(order["phone"])
        if conv:
            days = "1-2" if order["city"] in ("عمّان", "عمان") else "2-3"
            text = ORDER_NOTICE[status].format(id=order_id, days=days, store=self.store_name)
            try:
                self._check_window(conv)
                self._send(order["phone"], "bot", text)
                note = "Customer notified"
            except ConversationError as exc:
                note = str(exc)
        self.bus.publish({"type": "orders_changed"})
        return {"order_id": order_id, "status": status, "notification": note}
