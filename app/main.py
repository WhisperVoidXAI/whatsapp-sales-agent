"""FastAPI app: WhatsApp webhook, simulator, staff dashboard API and live event stream."""
from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .agent import SalesAgent
from .config import ROOT, Settings, load_settings
from .db import connect, init_db, rows
from .llm import LLM, OpenAICompatLLM
from .rag import KnowledgeBase
from .seed import seed
from .service import ConversationError, ConversationService, EventBus
from .tools import view_cart, ToolContext
from .whatsapp import CloudAPITransport, SimulatorTransport, Transport, parse_webhook, verify_signature

log = logging.getLogger("wasla")
STATIC = ROOT / "static"
_PHONE = re.compile(r"^\d{8,15}$")


class SimMessage(BaseModel):
    phone: str = Field(min_length=8, max_length=15)
    name: str | None = Field(default=None, max_length=80)
    text: str = Field(min_length=1, max_length=4000)


class StaffReply(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class ModeChange(BaseModel):
    mode: str


class OrderStatus(BaseModel):
    status: str


def _phone(phone: str) -> str:
    phone = phone.lstrip("+").replace(" ", "")
    if not _PHONE.match(phone):
        raise HTTPException(422, "Phone must be 8-15 digits in international format, e.g. 962790000000")
    return phone


def create_app(settings: Settings | None = None, llm: LLM | None = None,
               transport: Transport | None = None) -> FastAPI:
    settings = settings or load_settings()
    init_db(settings.db_path)
    seed(settings.db_path)
    kb = KnowledgeBase.from_dir(settings.knowledge_dir)
    if llm is None:
        if not settings.llm_api_key:
            raise RuntimeError("LLM_API_KEY is not set. Copy .env.example to .env and add a key.")
        llm = OpenAICompatLLM(settings.llm_api_key, settings.llm_model, settings.llm_base_url,
                              reasoning_effort=settings.llm_reasoning_effort)
    if transport is None:
        transport = (CloudAPITransport(settings.wa_token, settings.wa_phone_number_id, settings.wa_api_version)
                     if settings.whatsapp_enabled else SimulatorTransport())
    agent = SalesAgent(llm, settings.db_path, kb, settings.store_name, settings.max_agent_steps,
                       settings.history_messages)
    bus = EventBus()
    service = ConversationService(settings.db_path, agent, transport, bus, settings.store_name)
    db = settings.db_path

    app = FastAPI(title="Wasla — WhatsApp AI Sales Agent")
    app.state.service, app.state.settings = service, settings

    # ------------------------------------------------------------ WhatsApp webhook
    @app.get("/webhook", response_class=PlainTextResponse)
    def verify(mode: str = Query("", alias="hub.mode"), token: str = Query("", alias="hub.verify_token"),
               challenge: str = Query("", alias="hub.challenge")):
        if mode == "subscribe" and settings.wa_verify_token and token == settings.wa_verify_token:
            return challenge
        raise HTTPException(403, "Verification failed")

    @app.post("/webhook")
    async def webhook(request: Request, background: BackgroundTasks):
        body = await request.body()
        if not settings.wa_app_secret:
            raise HTTPException(503, "WHATSAPP_APP_SECRET is not configured; refusing unsigned webhooks")
        if not verify_signature(settings.wa_app_secret, body, request.headers.get("X-Hub-Signature-256")):
            raise HTTPException(403, "Bad signature")
        try:
            payload = json.loads(body or b"{}")
        except json.JSONDecodeError:
            raise HTTPException(400, "Invalid JSON")
        inbound, statuses = parse_webhook(payload)
        for s in statuses:
            service.update_status(s.wa_id, s.status)
        for m in inbound:  # answer Meta at once; the agent runs after the response is sent
            background.add_task(run_in_threadpool, service.receive, m.phone, m.text, m.name, "whatsapp", m.wa_id)
        return {"ok": True, "messages": len(inbound), "statuses": len(statuses)}

    # ------------------------------------------------------------ simulator
    @app.post("/api/simulator/messages")
    async def simulate(msg: SimMessage):
        phone = _phone(msg.phone)
        conv = service.conversation(phone)
        if conv and conv["channel"] == "whatsapp":
            raise HTTPException(409, "This number belongs to a real WhatsApp conversation")
        result = await run_in_threadpool(service.receive, phone, msg.text, msg.name, "simulator")
        if result is None:
            raise HTTPException(422, "Empty message")
        return result

    # ------------------------------------------------------------ dashboard API
    @app.get("/api/status")
    def status():
        return {"store": settings.store_name, "model": settings.llm_model,
                "whatsapp": settings.whatsapp_enabled, "webhook_secured": bool(settings.wa_app_secret)}

    @app.get("/api/conversations")
    def conversations(mode: str | None = None, q: str | None = None):
        sql = ("SELECT c.*, (SELECT count(*) FROM orders o WHERE o.phone = c.phone) AS orders "
               "FROM conversations c WHERE 1=1")
        args: list = []
        if mode in ("bot", "human"):
            sql += " AND c.mode = ?"
            args.append(mode)
        if q:
            sql += " AND (c.phone LIKE ? OR c.name LIKE ? OR c.last_preview LIKE ?)"
            args += [f"%{q}%"] * 3
        with connect(db) as conn:
            return rows(conn.execute(sql + " ORDER BY c.last_message_at DESC LIMIT 200", args))

    @app.get("/api/conversations/{phone}")
    def conversation(phone: str):
        phone = _phone(phone)
        conv = service.conversation(phone)
        if not conv:
            raise HTTPException(404, "Unknown conversation")
        with connect(db) as conn:
            messages = rows(conn.execute(
                "SELECT * FROM (SELECT id, direction, author, text, status, created_at FROM messages "
                "WHERE phone = ? ORDER BY id DESC LIMIT 200) ORDER BY id", (phone,)))
            traces = {r["reply_id"]: {"steps": json.loads(r["steps_json"]), "latency_ms": r["latency_ms"]}
                      for r in conn.execute("SELECT reply_id, steps_json, latency_ms FROM traces WHERE phone = ?",
                                            (phone,))}
            customer = conn.execute("SELECT name, city, address FROM customers WHERE phone = ?", (phone,)).fetchone()
            orders = rows(conn.execute("SELECT id, status, subtotal, shipping, total, payment, city, created_at "
                                       "FROM orders WHERE phone = ? ORDER BY id DESC", (phone,)))
            for o in orders:
                o["items"] = rows(conn.execute("SELECT name, qty, unit_price FROM order_items WHERE order_id = ?",
                                               (o["id"],)))
        cart = view_cart(ToolContext(db, None, phone))  # type: ignore[arg-type]
        for m in messages:
            if m["id"] in traces:
                m["trace"] = traces[m["id"]]
        return {"conversation": conv, "messages": messages, "customer": dict(customer) if customer else None,
                "orders": orders, "cart": cart}

    def _staff(fn, *args):
        try:
            return fn(*args)
        except ConversationError as exc:
            raise HTTPException(409, str(exc))

    @app.post("/api/conversations/{phone}/reply")
    async def staff_reply(phone: str, body: StaffReply):
        return await run_in_threadpool(_staff, service.staff_reply, _phone(phone), body.text)

    @app.post("/api/conversations/{phone}/mode")
    def set_mode(phone: str, body: ModeChange):
        return _staff(service.set_mode, _phone(phone), body.mode)

    @app.post("/api/conversations/{phone}/read")
    def mark_read(phone: str):
        service.mark_read(_phone(phone))
        return {"ok": True}

    @app.get("/api/orders")
    def orders(status: str | None = None, limit: int = 100):
        sql, args = "SELECT * FROM orders", []
        if status:
            sql += " WHERE status = ?"
            args.append(status)
        with connect(db) as conn:
            found = rows(conn.execute(sql + " ORDER BY id DESC LIMIT ?", [*args, min(limit, 500)]))
            for o in found:
                o["items"] = rows(conn.execute("SELECT name, qty, unit_price FROM order_items WHERE order_id = ?",
                                               (o["id"],)))
                o["via_assistant"] = bool(conn.execute("SELECT 1 FROM conversations WHERE phone = ?",
                                                       (o["phone"],)).fetchone())
        return found

    @app.post("/api/orders/{order_id}/status")
    async def order_status(order_id: int, body: OrderStatus):
        return await run_in_threadpool(_staff, service.update_order, order_id, body.status)

    @app.get("/api/products")
    def products():
        with connect(db) as conn:
            return rows(conn.execute("SELECT id, sku, name, name_en, category, family, gender, price, size_ml, stock "
                                     "FROM products ORDER BY category, name"))

    @app.get("/api/stats")
    def stats():
        with connect(db) as conn:
            q = lambda sql, *a: conn.execute(sql, a).fetchone()[0]  # noqa: E731
            live = "status != 'cancelled' AND created_at >= datetime('now', '-30 days')"
            revenue = q(f"SELECT coalesce(sum(total), 0) FROM orders WHERE {live}")
            n_orders = q(f"SELECT count(*) FROM orders WHERE {live}")
            convs = q("SELECT count(*) FROM conversations")
            converted = q("SELECT count(DISTINCT c.phone) FROM conversations c JOIN orders o ON o.phone = c.phone "
                          "AND o.created_at >= c.created_at")
            handed = q("SELECT count(*) FROM conversations WHERE handoff_reason IS NOT NULL")
            waiting = q("SELECT count(*) FROM conversations WHERE mode = 'human'")
            bot_orders = q("SELECT count(*) FROM orders o JOIN conversations c ON c.phone = o.phone "
                           "WHERE o.created_at >= c.created_at")
            latency = q("SELECT coalesce(avg(latency_ms), 0) FROM traces")
            daily = rows(conn.execute(
                "SELECT date(created_at) AS day, round(sum(total), 2) AS revenue, count(*) AS orders FROM orders "
                "WHERE status != 'cancelled' AND created_at >= datetime('now', '-14 days') GROUP BY day ORDER BY day"))
            top = rows(conn.execute(
                "SELECT i.name, sum(i.qty) AS qty, round(sum(i.qty * i.unit_price), 2) AS revenue "
                "FROM order_items i JOIN orders o ON o.id = i.order_id WHERE o.status != 'cancelled' "
                "AND o.created_at >= datetime('now', '-30 days') GROUP BY i.name ORDER BY revenue DESC LIMIT 5"))
            pending = q("SELECT count(*) FROM orders WHERE status = 'confirmed'")
        return {"revenue_30d": round(revenue, 2), "orders_30d": n_orders,
                "aov": round(revenue / n_orders, 2) if n_orders else 0, "conversations": convs,
                "conversion_rate": round(100 * converted / convs, 1) if convs else 0,
                "handoff_rate": round(100 * handed / convs, 1) if convs else 0,
                "waiting_for_staff": waiting, "orders_by_assistant": bot_orders, "orders_to_ship": pending,
                "avg_reply_ms": int(latency), "daily": daily, "top_products": top}

    @app.get("/api/stream")
    async def stream(request: Request):
        queue = bus.subscribe()

        async def events():
            try:
                yield "retry: 2000\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    yield f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"
            finally:
                bus.unsubscribe(queue)

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------ UI
    if STATIC.exists():
        app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        page: Path = STATIC / "index.html"
        if not page.exists():
            return PlainTextResponse("Dashboard not built yet. API docs: /docs")
        return FileResponse(page)

    return app
