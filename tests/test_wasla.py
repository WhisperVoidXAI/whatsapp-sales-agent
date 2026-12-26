"""Offline tests: the agent runs against ScriptedLLM and WhatsApp against a fake transport."""
from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agent import quoted_amounts, to_whatsapp
from app.config import ROOT, Settings
from app.db import connect, init_db
from app.llm import LLMError, LLMReply, ScriptedLLM, ToolCall
from app.main import create_app
from app.rag import KnowledgeBase
from app.seed import seed
from app.tools import ToolContext, call_tool, shipping_fee
from app.whatsapp import SendError, parse_webhook, split_text

PHONE, OTHER = "962790000001", "962790000002"
SECRET = "test-app-secret"


class FakeTransport:
    def __init__(self, fail: bool = False):
        self.sent: list[tuple[str, str]] = []
        self.read: list[str] = []
        self.fail = fail

    def send_text(self, phone, text):
        if self.fail:
            raise SendError("WhatsApp API 400 (131047: Re-engagement message)")
        self.sent.append((phone, text))
        return f"wamid.out{len(self.sent)}"

    def mark_read(self, wa_id):
        self.read.append(wa_id)


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(llm_api_key="", llm_base_url=None, llm_model="scripted", llm_reasoning_effort=None,
                    db_path=tmp_path / "t.db", knowledge_dir=ROOT / "knowledge", max_agent_steps=6,
                    wa_token="tok", wa_phone_number_id="123", wa_verify_token="verify-me", wa_app_secret=SECRET)


@pytest.fixture()
def db(settings) -> Path:
    init_db(settings.db_path)
    seed(settings.db_path)
    return settings.db_path


def ctx(db, phone=PHONE) -> ToolContext:
    with connect(db) as conn:
        conn.execute("INSERT OR IGNORE INTO conversations (phone) VALUES (?)", (phone,))
    return ToolContext(db, KnowledgeBase.from_dir(ROOT / "knowledge"), phone)


def product_id(db, name: str) -> int:
    with connect(db) as conn:
        return conn.execute("SELECT id FROM products WHERE name = ?", (name,)).fetchone()[0]


def tc(name, **args):
    return LLMReply(tool_calls=[ToolCall(id=f"c_{name}", name=name, arguments=args)])


def say(text):
    return LLMReply(content=text)


def make_app(settings, replies, transport=None):
    llm = ScriptedLLM(replies)
    app = create_app(settings, llm=llm, transport=transport or FakeTransport())
    return app, llm


def sign(body: bytes) -> str:
    return "sha256=" + hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()


def wa_payload(text, wa_id="wamid.in1", phone=PHONE, name="Sara"):
    return {"object": "whatsapp_business_account", "entry": [{"changes": [{"value": {
        "contacts": [{"wa_id": phone, "profile": {"name": name}}],
        "messages": [{"from": phone, "id": wa_id, "type": "text", "text": {"body": text}}]}}]}]}


# ---------------------------------------------------------------- catalog & policies

def test_search_finds_oud_for_men_within_budget(db):
    ok, res = call_tool(ctx(db), "search_products", {"query": "عود", "gender": "men", "max_price": 40})
    assert ok and res["products"]
    assert all(p["price"] <= 40 and p["gender"] in ("men", "unisex") for p in res["products"])
    assert any("عود" in p["name"] for p in res["products"])


def test_search_in_english_and_by_category(db):
    ok, res = call_tool(ctx(db), "search_products", {"query": "fresh summer citrus"})
    assert ok and any(p["family"] == "منعش" for p in res["products"])
    ok, res = call_tool(ctx(db), "search_products", {"category": "gift"})
    assert ok and res["products"] and all(p["category"] == "gift" for p in res["products"])


def test_policies_found_in_arabic_and_english(db):
    c = ctx(db)
    assert c.kb.search("كم رسوم التوصيل لإربد")[0]["source"] == "shipping.md"
    assert c.kb.search("can I return an opened perfume")[0]["source"] == "returns.md"


@pytest.mark.parametrize("city,subtotal,fee", [("عمّان", 20, 2.0), ("عمان", 20, 2.0), ("Amman", 20, 2.0),
                                               ("إربد", 20, 3.0), ("إربد", 50, 0.0), ("عمّان", 64, 0.0)])
def test_shipping_fee(city, subtotal, fee):
    assert shipping_fee(city, subtotal) == fee


# ---------------------------------------------------------------- cart & checkout

def test_cart_rejects_out_of_stock_and_over_stock(db):
    c = ctx(db)
    ok, res = call_tool(c, "add_to_cart", {"product_id": product_id(db, "عود ملكي حجم سفر")})
    assert not ok and "out of stock" in res
    ok, res = call_tool(c, "add_to_cart", {"product_id": product_id(db, "صندوق هدية الرجل"), "qty": 7})
    assert not ok and "left" in res


def test_adding_an_item_twice_does_not_double_it(db):
    # Seen live: the model called add_to_cart again in later turns and the customer got 2 bottles instead of 1.
    c, pid = ctx(db), product_id(db, "عود ملكي")
    for _ in range(3):
        ok, res = call_tool(c, "add_to_cart", {"product_id": pid, "qty": 1})
        assert ok
    assert res["already_in_cart"] == "عود ملكي" and res["cart"]["items"][0]["qty"] == 1
    ok, res = call_tool(c, "update_cart_item", {"product_id": pid, "qty": 2})
    assert ok and call_tool(c, "view_cart", {})[1]["items"][0]["qty"] == 2


def test_current_cart_is_given_to_the_model(settings, db):
    call_tool(ctx(db), "add_to_cart", {"product_id": product_id(db, "عود ملكي")})
    app, llm = make_app(settings, [say("تمام")])
    TestClient(app).post("/api/simulator/messages", json={"phone": PHONE, "text": "كاش عند الاستلام"})
    assert "Cart right now: 1 x عود ملكي" in llm.calls[0][0]["content"]


def test_checkout_needs_customer_details(db):
    c = ctx(db)
    call_tool(c, "add_to_cart", {"product_id": product_id(db, "مسك الطهارة")})
    ok, res = call_tool(c, "prepare_checkout", {"payment": "cod"})
    assert not ok and "name" in res and "address" in res


def _ready_cart(db, phone=PHONE):
    c = ctx(db, phone)
    call_tool(c, "add_to_cart", {"product_id": product_id(db, "عود الصباح"), "qty": 2})
    call_tool(c, "save_customer_details", {"name": "سارة", "city": "إربد", "address": "شارع الجامعة"})
    return c


def test_order_requires_confirmation_in_a_later_turn(db):
    c = _ready_cart(db)
    ok, ck = call_tool(c, "prepare_checkout", {"payment": "cod"})
    assert ok and ck["summary"]["subtotal"] == 64.0 and ck["summary"]["shipping"] == 0.0
    assert ck["summary"]["gift_sample"] is True
    ok, res = call_tool(c, "place_order", {"checkout_token": ck["checkout_token"]})
    assert not ok and "not seen" in res  # same turn: the customer has not confirmed yet

    next_turn = ctx(db)
    ok, order = call_tool(next_turn, "place_order", {"checkout_token": ck["checkout_token"]})
    assert ok and order["total"] == 64.0 and order["status"] == "confirmed"
    with connect(db) as conn:
        assert conn.execute("SELECT stock FROM products WHERE name = 'عود الصباح'").fetchone()[0] == 20
        assert conn.execute("SELECT count(*) FROM cart_items WHERE phone = ?", (PHONE,)).fetchone()[0] == 0
    ok, res = call_tool(ctx(db), "place_order", {"checkout_token": ck["checkout_token"]})
    assert not ok and "already used" in res


def test_changed_cart_invalidates_checkout(db):
    c = _ready_cart(db)
    _, ck = call_tool(c, "prepare_checkout", {"payment": "cliq"})
    later = ctx(db)
    call_tool(later, "add_to_cart", {"product_id": product_id(db, "مسك الطهارة")})
    ok, res = call_tool(later, "place_order", {"checkout_token": ck["checkout_token"]})
    assert not ok and "changed" in res


def test_changed_address_invalidates_checkout(db):
    c = _ready_cart(db)
    _, ck = call_tool(c, "prepare_checkout", {})
    later = ctx(db)
    call_tool(later, "save_customer_details", {"address": "عنوان آخر"})
    ok, res = call_tool(later, "place_order", {"checkout_token": ck["checkout_token"]})
    assert not ok and "changed" in res


def test_confirmation_turn_reuses_the_summary_the_customer_saw(db):
    from app.tools import pending_checkout
    c = _ready_cart(db)
    _, first = call_tool(c, "prepare_checkout", {"payment": "cod"})
    assert pending_checkout(db, PHONE)["checkout_token"] == first["checkout_token"]
    confirm_turn = ctx(db)  # the model rebuilds the summary when the customer says "confirm"
    _, again = call_tool(confirm_turn, "prepare_checkout", {"payment": "cod"})
    assert again["checkout_token"] == first["checkout_token"] and again["already_shown"]
    ok, order = call_tool(confirm_turn, "place_order", {"checkout_token": again["checkout_token"]})
    assert ok and order["order_id"]
    assert pending_checkout(db, PHONE) is None


def test_pending_summary_is_given_to_the_model(settings, db):
    c = _ready_cart(db)
    _, ck = call_tool(c, "prepare_checkout", {"payment": "cod"})
    app, llm = make_app(settings, [tc("place_order", checkout_token=ck["checkout_token"]),
                                   lambda m: say(f"تم! رقم طلبك {json.loads(m[-1]['content'])['order_id']} ✅")])
    body = TestClient(app).post("/api/simulator/messages", json={"phone": PHONE, "text": "أكد"}).json()
    assert ck["checkout_token"] in llm.calls[0][0]["content"]
    assert "رقم طلبك" in body["reply"]["text"] and not any(s["type"] == "guardrail" for s in body["steps"])


# ---------------------------------------------------------------- "make it two" after the order is placed

def _placed_order(db, qty=1):
    c = ctx(db)
    call_tool(c, "add_to_cart", {"product_id": product_id(db, "عود الصباح"), "qty": qty})
    call_tool(c, "save_customer_details", {"name": "سارة", "city": "إربد", "address": "شارع الجامعة"})
    _, ck = call_tool(c, "prepare_checkout", {"payment": "cliq"})
    _, order = call_tool(ctx(db), "place_order", {"checkout_token": ck["checkout_token"]})
    return order["order_id"]


def _one(db, sql, *args):
    with connect(db) as conn:
        return conn.execute(sql, args).fetchone()[0]


STOCK = "SELECT stock FROM products WHERE name = 'عود الصباح'"


def test_changing_a_placed_order_keeps_its_number_and_needs_a_new_confirmation(db):
    pid, oid = product_id(db, "عود الصباح"), _placed_order(db)
    orders = _one(db, "SELECT count(*) FROM orders")
    c = ctx(db)
    ok, res = call_tool(c, "start_order_change", {"order_id": oid})
    assert ok and res["payment"] == "cliq" and res["cart"]["items"][0]["qty"] == 1
    call_tool(c, "update_cart_item", {"product_id": pid, "qty": 2})
    ok, ck = call_tool(c, "prepare_checkout", {"payment": "cliq"})
    assert ok and ck["summary"]["changes_order"] == oid and f"#{oid}" in ck["next"]
    ok, res = call_tool(c, "place_order", {"checkout_token": ck["checkout_token"]})
    assert not ok and "not seen" in res
    assert _one(db, "SELECT qty FROM order_items WHERE order_id = ?", oid) == 1  # untouched until confirmed
    assert _one(db, STOCK) == 21

    ok, done = call_tool(ctx(db), "place_order", {"checkout_token": ck["checkout_token"]})
    assert ok and done["order_id"] == oid and done["changed_existing_order"] and done["total"] == 64.0
    assert _one(db, "SELECT count(*) FROM orders") == orders
    assert _one(db, "SELECT sum(qty) FROM order_items WHERE order_id = ?", oid) == 2
    assert _one(db, "SELECT total FROM orders WHERE id = ?", oid) == 64.0
    assert _one(db, STOCK) == 20
    assert _one(db, "SELECT count(*) FROM order_changes") == 0
    # The next order is a new one again.
    assert _placed_order(db) != oid


def test_second_order_leaves_the_first_alone(db):
    first, second = _placed_order(db), _placed_order(db, qty=2)
    assert first != second
    assert _one(db, "SELECT sum(qty) FROM order_items WHERE order_id = ?", first) == 1
    assert _one(db, STOCK) == 19


@pytest.mark.parametrize("empty_cart", [True, False])
def test_dropping_a_change_keeps_the_order(db, empty_cart):
    pid, oid = product_id(db, "عود الصباح"), _placed_order(db)
    c = ctx(db)
    call_tool(c, "start_order_change", {"order_id": oid})
    if empty_cart:
        call_tool(c, "update_cart_item", {"product_id": pid, "qty": 0})
    else:
        call_tool(c, "update_cart_item", {"product_id": pid, "qty": 2})
        ok, res = call_tool(c, "drop_order_change", {})
        assert ok and res["order_id"] == oid
        assert not call_tool(c, "drop_order_change", {})[0]
    assert _one(db, "SELECT count(*) FROM cart_items WHERE phone = ?", PHONE) == 0
    assert _one(db, "SELECT count(*) FROM order_changes") == 0
    assert _one(db, "SELECT qty FROM order_items WHERE order_id = ?", oid) == 1 and _one(db, STOCK) == 21


def test_order_shipped_before_the_confirmation_is_not_changed(db):
    pid, oid = product_id(db, "عود الصباح"), _placed_order(db)
    c = ctx(db)
    call_tool(c, "start_order_change", {"order_id": oid})
    call_tool(c, "update_cart_item", {"product_id": pid, "qty": 2})
    _, ck = call_tool(c, "prepare_checkout", {"payment": "cliq"})
    with connect(db) as conn:
        conn.execute("UPDATE orders SET status = 'shipped' WHERE id = ?", (oid,))
    ok, res = call_tool(ctx(db), "place_order", {"checkout_token": ck["checkout_token"]})
    assert not ok and "shipped" in res
    ok, res = call_tool(ctx(db), "prepare_checkout", {"payment": "cliq"})
    assert not ok and "shipped" in res
    assert _one(db, "SELECT qty FROM order_items WHERE order_id = ?", oid) == 1 and _one(db, STOCK) == 21


def test_change_can_use_the_units_the_order_already_holds(db):
    pid, oid = product_id(db, "عود الصباح"), _placed_order(db)
    with connect(db) as conn:
        conn.execute("UPDATE products SET stock = 1 WHERE id = ?", (pid,))
    c = ctx(db)
    call_tool(c, "start_order_change", {"order_id": oid})
    ok, res = call_tool(c, "update_cart_item", {"product_id": pid, "qty": 3})
    assert not ok and "Only 2" in res
    ok, _ = call_tool(c, "update_cart_item", {"product_id": pid, "qty": 2})
    _, ck = call_tool(c, "prepare_checkout", {"payment": "cliq"})
    with connect(db) as conn:  # someone else buys the last one: the change fails and the order survives whole
        conn.execute("UPDATE products SET stock = 0 WHERE id = ?", (pid,))
    ok, res = call_tool(ctx(db), "place_order", {"checkout_token": ck["checkout_token"]})
    assert not ok and "out of stock" in res
    assert _one(db, "SELECT qty FROM order_items WHERE order_id = ?", oid) == 1 and _one(db, STOCK) == 0


def test_order_change_is_private_and_does_not_mix_with_another_cart(db):
    oid = _placed_order(db)
    ok, res = call_tool(ctx(db, OTHER), "start_order_change", {"order_id": oid})
    assert not ok and "No order" in res
    c = ctx(db)
    call_tool(c, "add_to_cart", {"product_id": product_id(db, "مسك الطهارة")})
    ok, res = call_tool(c, "start_order_change", {"order_id": oid})
    assert not ok and "other items" in res


def test_cancelling_an_order_drops_its_unfinished_change(db):
    oid = _placed_order(db)
    call_tool(ctx(db), "start_order_change", {"order_id": oid})
    ok, _ = call_tool(ctx(db), "cancel_order", {"order_id": oid})
    assert ok and _one(db, "SELECT count(*) FROM order_changes") == 0
    assert _one(db, "SELECT count(*) FROM cart_items WHERE phone = ?", PHONE) == 0


@pytest.mark.parametrize("first_try", ["start_order_change", "add_to_cart"])
def test_ambiguous_message_after_an_order_must_be_asked_about(db, first_try):
    pid, oid = product_id(db, "عود الصباح"), _placed_order(db)
    args = {"start_order_change": {"order_id": oid}, "add_to_cart": {"product_id": pid, "qty": 2}}
    c = ctx(db)
    c.customer_text = "خليهم اثنين"
    for tool in (first_try, "start_order_change", "add_to_cart"):  # trying again in the same turn does not help
        ok, res = call_tool(c, tool, args[tool])
        assert not ok and f"change order #{oid}" in res
    assert _one(db, "SELECT count(*) FROM cart_items WHERE phone = ?", PHONE) == 0
    answer = ctx(db)
    answer.customer_text = "الأول"  # the customer was asked and answered
    ok, _ = call_tool(answer, "start_order_change", {"order_id": oid})
    assert ok


@pytest.mark.parametrize("text", ["عدّل طلبي وخليه حبتين", "بدي أغيّر الطلب", "لا، طلب ثاني لحبة كمان", "طلب جديد لو سمحت",
                                  "change my order to two", "I'd like a second order", "Same order please"])
def test_clear_message_is_not_questioned(db, text):
    oid = _placed_order(db)
    c = ctx(db)
    c.customer_text = text
    ok, res = call_tool(c, "start_order_change", {"order_id": oid})
    assert ok, res


def test_no_question_without_a_recent_open_order(db):
    oid = _placed_order(db)
    for change in ("status = 'shipped'", "status = 'confirmed', updated_at = datetime('now', '-2 days')"):
        with connect(db) as conn:
            conn.execute(f"UPDATE orders SET {change} WHERE id = ?", (oid,))
            conn.execute("DELETE FROM cart_items")
        c = ctx(db)
        c.customer_text = "بدي مسك"
        ok, res = call_tool(c, "add_to_cart", {"product_id": product_id(db, "مسك الطهارة")})
        assert ok, res


def test_open_order_and_the_question_rule_are_given_to_the_model(settings, db):
    oid = _placed_order(db)
    app, llm = make_app(settings, [say(f"بدك أعدّل طلبك رقم {oid} لحبتين، ولا طلب ثاني؟")])
    TestClient(app).post("/api/simulator/messages", json={"phone": PHONE, "text": "خليهم اثنين"})
    system = llm.calls[0][0]["content"]
    assert f"order #{oid}: 1 x عود الصباح" in system and "or a second order?" in system


def test_order_guard_blocks_invented_order_numbers(settings, db):
    app, _ = make_app(settings, [say("تم تأكيد طلبك رقم 4821 ✅"), say("لم يتم إنشاء الطلب بعد، هل تؤكد الملخص؟")])
    body = TestClient(app).post("/api/simulator/messages", json={"phone": PHONE, "text": "أكد"}).json()
    assert any(s["type"] == "guardrail" for s in body["steps"]) and "4821" not in body["reply"]["text"]


def test_customers_cannot_see_or_cancel_each_others_orders(db):
    c = _ready_cart(db)
    _, ck = call_tool(c, "prepare_checkout", {})
    _, order = call_tool(ctx(db), "place_order", {"checkout_token": ck["checkout_token"]})
    stranger = ctx(db, OTHER)
    ok, res = call_tool(stranger, "get_order_status", {"order_id": order["order_id"]})
    assert not ok and "No order" in res
    ok, res = call_tool(stranger, "cancel_order", {"order_id": order["order_id"]})
    assert not ok
    ok, res = call_tool(stranger, "place_order", {"checkout_token": ck["checkout_token"]})
    assert not ok
    ok, res = call_tool(ctx(db), "cancel_order", {"order_id": order["order_id"]})
    assert ok and res["status"] == "cancelled"
    with connect(db) as conn:  # stock goes back on cancel
        assert conn.execute("SELECT stock FROM products WHERE name = 'عود الصباح'").fetchone()[0] == 22


# ---------------------------------------------------------------- agent loop

def test_simulator_conversation_end_to_end(settings, db):
    pid = product_id(db, "مسك الطهارة")
    app, llm = make_app(settings, [
        tc("search_products", query="مسك يومي"),
        say("أنصحك بـ *مسك الطهارة* بسعر 12 دينار، مسك نظيف للدوام."),
        tc("add_to_cart", product_id=pid),
        say("أضفته لسلتك ✅ المجموع 12 دينار. شو اسمك وعنوانك؟"),
    ])
    client = TestClient(app)
    r = client.post("/api/simulator/messages", json={"phone": PHONE, "name": "سارة", "text": "بدي مسك للدوام"})
    assert r.status_code == 200 and "مسك الطهارة" in r.json()["reply"]["text"]
    r = client.post("/api/simulator/messages", json={"phone": PHONE, "text": "تمام ضيفه"})
    assert r.status_code == 200
    # The second turn saw the first exchange as history.
    assert any(m.get("content") == "بدي مسك للدوام" for m in llm.calls[2])
    detail = client.get(f"/api/conversations/{PHONE}").json()
    assert detail["cart"]["subtotal"] == 12.0
    assert [m["author"] for m in detail["messages"]] == ["customer", "bot", "customer", "bot"]
    assert detail["messages"][1]["trace"]["steps"][0]["tool"] == "search_products"


def test_price_guard_forces_a_recheck(settings, db):
    app, llm = make_app(settings, [
        say("عود ملكي سعره 31 دينار فقط!"),             # wrong: the catalog says 45
        tc("search_products", query="عود ملكي"),
        say("عود ملكي سعره 45 دينار."),
    ])
    r = TestClient(app).post("/api/simulator/messages", json={"phone": PHONE, "text": "كم سعر عود ملكي؟"})
    body = r.json()
    assert "45" in body["reply"]["text"]
    assert any(s["type"] == "guardrail" for s in body["steps"])


def test_price_guard_knows_cart_totals(settings, db):
    c = ctx(db)
    call_tool(c, "add_to_cart", {"product_id": product_id(db, "عود ملكي")})
    call_tool(c, "save_customer_details", {"name": "ريم", "city": "عمّان", "address": "الصويفية"})
    app, _ = make_app(settings, [say("عود ملكي 45 دينار + توصيل 2 دينار، المجموع 47 دينار. أأكد؟")])
    body = TestClient(app).post("/api/simulator/messages", json={"phone": PHONE, "text": "كم المجموع؟"}).json()
    assert not any(s["type"] == "guardrail" for s in body["steps"])


def test_english_message_gets_english_instruction(settings, db):
    from app.agent import is_english
    assert is_english("Hi, any summer perfume?") and not is_english("مرحبا hi") and not is_english("12")
    app, llm = make_app(settings, [say("Hello!"), say("أهلاً!")])
    client = TestClient(app)
    client.post("/api/simulator/messages", json={"phone": PHONE, "text": "Hi there"})
    assert "Write your whole reply in English" in llm.calls[0][0]["content"]
    client.post("/api/simulator/messages", json={"phone": PHONE, "text": "مرحبا"})
    assert "Write your whole reply in English" not in llm.calls[1][0]["content"]


def test_handoff_silences_the_bot_until_released(settings, db):
    app, llm = make_app(settings, [
        tc("handoff_to_human", reason="Broken bottle"),
        say("آسفين جداً! حوّلتك لأحد الموظفين وسيرد عليك هنا."),
        say("أهلاً من جديد، كيف أقدر أساعدك؟"),
    ])
    client = TestClient(app)
    first = client.post("/api/simulator/messages", json={"phone": PHONE, "text": "وصلتني القنينة مكسورة"}).json()
    assert first["mode"] == "human"
    second = client.post("/api/simulator/messages", json={"phone": PHONE, "text": "؟؟"}).json()
    assert second["reply"] is None and len(llm.calls) == 2
    convs = client.get("/api/conversations?mode=human").json()
    assert convs[0]["phone"] == PHONE and convs[0]["unread"] == 2
    client.post(f"/api/conversations/{PHONE}/mode", json={"mode": "bot"})
    third = client.post("/api/simulator/messages", json={"phone": PHONE, "text": "مرحبا"}).json()
    assert third["reply"]["author"] == "bot"


def test_model_failure_hands_over_instead_of_going_silent(settings, db):
    def boom(_messages):
        raise LLMError("RateLimitError: 429")
    app, _ = make_app(settings, [boom])
    body = TestClient(app).post("/api/simulator/messages", json={"phone": PHONE, "text": "مرحبا"}).json()
    assert body["mode"] == "human" and "الموظفين" in body["reply"]["text"]


def test_step_limit_still_answers(settings, db):
    replies = [tc("view_cart") for _ in range(settings.max_agent_steps)] + [say("سلتك فاضية حالياً.")]
    app, _ = make_app(settings, replies)
    body = TestClient(app).post("/api/simulator/messages", json={"phone": PHONE, "text": "شو في سلتي"}).json()
    assert body["reply"]["text"] == "سلتك فاضية حالياً." and body["mode"] == "bot"


# ---------------------------------------------------------------- WhatsApp webhook

def test_webhook_verification(settings, db):
    client = TestClient(make_app(settings, [])[0])
    ok = client.get("/webhook", params={"hub.mode": "subscribe", "hub.verify_token": "verify-me",
                                        "hub.challenge": "12345"})
    assert ok.status_code == 200 and ok.text == "12345"
    bad = client.get("/webhook", params={"hub.mode": "subscribe", "hub.verify_token": "nope", "hub.challenge": "1"})
    assert bad.status_code == 403


def test_webhook_rejects_unsigned_and_forged_requests(settings, db):
    client = TestClient(make_app(settings, [])[0])
    body = json.dumps(wa_payload("hi")).encode()
    assert client.post("/webhook", content=body).status_code == 403
    assert client.post("/webhook", content=body, headers={"X-Hub-Signature-256": "sha256=" + "0" * 64}).status_code == 403
    unsecured = Settings(**{**settings.__dict__, "wa_app_secret": ""})
    assert TestClient(make_app(unsecured, [])[0]).post("/webhook", content=body).status_code == 503


def test_webhook_message_gets_a_reply_and_retries_are_ignored(settings, db):
    transport = FakeTransport()
    app, llm = make_app(settings, [say("أهلاً سارة! كيف أقدر أساعدك؟")], transport)
    client = TestClient(app)
    body = json.dumps(wa_payload("مرحبا")).encode()
    for _ in range(2):  # Meta delivers the same message twice
        r = client.post("/webhook", content=body, headers={"X-Hub-Signature-256": sign(body)})
        assert r.status_code == 200
    assert transport.sent == [(PHONE, "أهلاً سارة! كيف أقدر أساعدك؟")]
    assert transport.read == ["wamid.in1"] and len(llm.calls) == 1
    conv = client.get(f"/api/conversations/{PHONE}").json()
    assert conv["conversation"]["channel"] == "whatsapp" and conv["conversation"]["name"] == "Sara"

    status = {"entry": [{"changes": [{"value": {"statuses": [{"id": "wamid.out1", "status": "read"}]}}]}]}
    sb = json.dumps(status).encode()
    client.post("/webhook", content=sb, headers={"X-Hub-Signature-256": sign(sb)})
    msgs = client.get(f"/api/conversations/{PHONE}").json()["messages"]
    assert msgs[-1]["status"] == "read"
    # the simulator may not write into a real WhatsApp conversation
    assert client.post("/api/simulator/messages", json={"phone": PHONE, "text": "x"}).status_code == 409


def test_failed_send_is_recorded(settings, db):
    app, _ = make_app(settings, [say("مرحبا")], FakeTransport(fail=True))
    client = TestClient(app)
    body = json.dumps(wa_payload("hi")).encode()
    client.post("/webhook", content=body, headers={"X-Hub-Signature-256": sign(body)})
    assert client.get(f"/api/conversations/{PHONE}").json()["messages"][-1]["status"] == "failed"


def test_parse_webhook_handles_buttons_and_media():
    payload = {"entry": [{"changes": [{"value": {"messages": [
        {"from": "1", "id": "a", "type": "interactive", "interactive": {"button_reply": {"title": "تأكيد"}}},
        {"from": "1", "id": "b", "type": "image", "image": {"id": "x"}}]}}]}]}
    inbound, _ = parse_webhook(payload)
    assert [(m.text, m.kind) for m in inbound] == [("تأكيد", "interactive"), ("[image message]", "unsupported")]


# ---------------------------------------------------------------- staff dashboard

def test_staff_reply_takes_over_and_respects_24h_window(settings, db):
    transport = FakeTransport()
    app, _ = make_app(settings, [say("أهلاً!")], transport)
    client = TestClient(app)
    body = json.dumps(wa_payload("مرحبا")).encode()
    client.post("/webhook", content=body, headers={"X-Hub-Signature-256": sign(body)})
    r = client.post(f"/api/conversations/{PHONE}/reply", json={"text": "معك نور من فريق المتجر"})
    assert r.status_code == 200 and r.json()["author"] == "staff"
    assert client.get(f"/api/conversations/{PHONE}").json()["conversation"]["mode"] == "human"
    with connect(settings.db_path) as conn:
        conn.execute("UPDATE conversations SET last_inbound_at = datetime('now', '-25 hours')")
    r = client.post(f"/api/conversations/{PHONE}/reply", json={"text": "هل وصلك الطلب؟"})
    assert r.status_code == 409 and "24 hours" in r.json()["detail"]


def test_order_status_flow_notifies_customer(settings, db):
    app, _ = make_app(settings, [say("أهلاً")])
    client = TestClient(app)
    client.post("/api/simulator/messages", json={"phone": PHONE, "text": "مرحبا"})
    c = _ready_cart(db)
    _, ck = call_tool(c, "prepare_checkout", {})
    _, order = call_tool(ctx(db), "place_order", {"checkout_token": ck["checkout_token"]})
    oid = order["order_id"]
    assert client.post(f"/api/orders/{oid}/status", json={"status": "delivered"}).status_code == 409
    r = client.post(f"/api/orders/{oid}/status", json={"status": "shipped"})
    assert r.status_code == 200 and r.json()["notification"] == "Customer notified"
    last = client.get(f"/api/conversations/{PHONE}").json()["messages"][-1]
    assert f"رقم {oid}" in last["text"] and "شحنه" in last["text"]


def test_stats_and_lists(settings, db):
    client = TestClient(make_app(settings, [])[0])
    stats = client.get("/api/stats").json()
    assert stats["orders_30d"] > 0 and stats["revenue_30d"] > 0 and len(stats["top_products"]) == 5
    assert len(client.get("/api/products").json()) == 23
    assert client.get("/api/orders?status=confirmed").json()
    assert client.post("/api/simulator/messages", json={"phone": "12ab", "text": "x"}).status_code == 422


# ---------------------------------------------------------------- formatting helpers

def test_policy_amounts_come_from_the_policy_files(settings, db):
    app, _ = make_app(settings, [say("التوصيل لإربد 3 دنانير ومجاني فوق 50 دينار.")])
    body = TestClient(app).post("/api/simulator/messages", json={"phone": PHONE, "text": "كم التوصيل؟"}).json()
    assert not any(s["type"] == "guardrail" for s in body["steps"])


def test_whatsapp_formatting_and_amounts():
    assert to_whatsapp("## العروض\n**عود ملكي** 45 دينار") == "*العروض*\n*عود ملكي* 45 دينار"
    assert to_whatsapp("*   المنتج: عود\n- التوصيل: 3\n*مهم* جداً") == "• المنتج: عود\n• التوصيل: 3\n*مهم* جداً"
    assert quoted_amounts("المجموع ٦٤ دينار والتوصيل 3 دنانير و 12.5 JOD") == {64.0, 3.0, 12.5}
    parts = split_text("سطر\n" * 3000, limit=4096)
    assert len(parts) == 3 and "".join(parts).count("سطر") == 3000 and all(len(p) <= 4096 for p in parts)
