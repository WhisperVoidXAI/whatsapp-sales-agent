"""Tools the sales agent can call. Each tool = JSON schema for the model + a Python function.

Every tool is scoped to the phone number of the conversation: a customer can only see and change
their own cart and orders, whatever the model asks for.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .db import connect, rows
from .rag import KnowledgeBase, normalize, tokenize

FREE_SHIPPING_FROM = 50.0
GIFT_SAMPLE_FROM = 30.0
_AMMAN = {"عمان", "amman"}
KNOWN_CITIES = ["عمّان", "إربد", "الزرقاء", "السلط", "مادبا", "العقبة", "جرش", "عجلون", "الكرك", "المفرق",
                "الطفيلة", "معان", "الرمثا"]


@dataclass
class ToolContext:
    db_path: Path
    kb: KnowledgeBase
    phone: str
    # checkout tokens issued during the current turn: the customer has not seen them yet,
    # so they cannot be used to place an order in the same turn.
    turn_tokens: set[str] = field(default_factory=set)
    handed_off: bool = False
    # The message being answered. None when a tool is called outside a conversation.
    customer_text: str | None = None
    must_ask: str | None = None


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]

    def schema(self) -> dict[str, Any]:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


class ToolError(Exception):
    pass


def _obj(props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required or []}


def money(x: float) -> float:
    return round(float(x) + 1e-9, 2)


def is_amman(city: str | None) -> bool:
    return normalize(city or "").strip() in {normalize(c) for c in _AMMAN}


def shipping_fee(city: str | None, subtotal: float) -> float:
    if subtotal >= FREE_SHIPPING_FROM:
        return 0.0
    return 2.0 if is_amman(city) else 3.0


# ---------------------------------------------------------------- catalog

_PRODUCT_COLS = ("id, sku, name, name_en, category, family, gender, top_notes, heart_notes, base_notes, occasion, "
                 "season, longevity_hours, size_ml, price, stock, description")


def _public(p: dict) -> dict:
    out = {k: p[k] for k in ("id", "name", "name_en", "category", "family", "gender", "price", "size_ml")}
    out["notes"] = " / ".join(x for x in (p["top_notes"], p["heart_notes"], p["base_notes"]) if x and x != "-")
    out["occasion"], out["season"] = p["occasion"], p["season"]
    if p["longevity_hours"]:
        out["longevity_hours"] = p["longevity_hours"]
    out["in_stock"] = p["stock"] > 0
    out["description"] = p["description"]
    return out


def search_products(ctx: ToolContext, query: str = "", family: str | None = None, gender: str | None = None,
                    category: str | None = None, max_price: float | None = None, limit: int = 6) -> dict:
    with connect(ctx.db_path) as conn:
        products = rows(conn.execute(f"SELECT {_PRODUCT_COLS} FROM products"))
    if gender in ("men", "women"):
        products = [p for p in products if p["gender"] in (gender, "unisex")]
    if category:
        products = [p for p in products if p["category"] == category]
    if family:
        products = [p for p in products if normalize(family) in normalize(p["family"])]
    if max_price is not None:
        products = [p for p in products if p["price"] <= float(max_price)]
    terms = tokenize(query or "")
    scored = []
    for p in products:
        text = " ".join(str(p[k]) for k in ("name", "name_en", "family", "top_notes", "heart_notes", "base_notes",
                                             "occasion", "season", "description"))
        bag = tokenize(text)
        score = sum(1 for t in terms if any(t in b or b in t for b in bag if len(b) > 2)) if terms else 0
        if terms and not score:
            continue
        scored.append((score, p["stock"] > 0, -p["price"] if not terms else 0, p))
    scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
    found = [_public(s[3]) for s in scored[: max(1, min(int(limit), 10))]]
    return {"count": len(found), "products": found,
            "hint": "" if found else "No exact match. Try fewer filters or a broader query."}


def get_product(ctx: ToolContext, product_id: int) -> dict:
    with connect(ctx.db_path) as conn:
        p = conn.execute(f"SELECT {_PRODUCT_COLS} FROM products WHERE id = ?", (int(product_id),)).fetchone()
    if not p:
        raise ToolError(f"Product {product_id} not found")
    out = _public(dict(p))
    out["stock_left"] = min(p["stock"], 10)  # never expose exact inventory beyond "a few left"
    return out


# ---------------------------------------------------------------- cart

def _changing(conn, phone: str) -> int | None:
    """Id of the placed order this cart edits, or None when the cart is a new order."""
    row = conn.execute("SELECT order_id FROM order_changes WHERE phone = ?", (phone,)).fetchone()
    return row["order_id"] if row else None


# The customer says which one they mean: "change my order", "عدّل طلبي", "a second order", "طلب جديد".
_CHANGE_OR_SECOND = re.compile(
    r"\b(change|edit|update|modify)\b.{0,20}\border\b|\b(second|another|new|separate)\s+order\b|\bsame order\b"
    r"|(عدل|غير|بدل)\S*\s.{0,15}طلب|نفس الطلب|طلب\S*\s+(ثاني|تاني|اخر|جديد|منفصل)")


def _ask_change_or_second(ctx: ToolContext) -> None:
    """After a fresh order, "make it two" is ambiguous. Models tend to guess, so the server makes them ask:
    no cart is started until the customer has been asked once, unless their message already says which."""
    if ctx.customer_text is None:
        return
    if ctx.must_ask:
        raise ToolError(ctx.must_ask)
    with connect(ctx.db_path) as conn:
        order = conn.execute("SELECT id FROM orders WHERE phone = ? AND status = 'confirmed' AND "
                             "updated_at >= datetime('now', '-1 day') ORDER BY id DESC LIMIT 1", (ctx.phone,)).fetchone()
        if not order or _cart(conn, ctx.phone) or _CHANGE_OR_SECOND.search(normalize(ctx.customer_text)):
            return
        asked = conn.execute("SELECT 1 FROM order_questions WHERE phone = ? AND order_id = ?",
                             (ctx.phone, order["id"])).fetchone()
        if asked:
            return
        conn.execute("INSERT INTO order_questions (phone, order_id) VALUES (?,?) "
                     "ON CONFLICT(phone) DO UPDATE SET order_id = excluded.order_id", (ctx.phone, order["id"]))
    ctx.must_ask = (f"Nothing was changed. The customer placed order #{order['id']} recently and it has not shipped. "
                    f"Do not guess: reply now with one short question, do they want to change order #{order['id']} or "
                    "place a second, separate order?")
    raise ToolError(ctx.must_ask)


def _held(conn, phone: str, product_id: int) -> int:
    """Units the order being changed already reserves: they are available to that same order."""
    return conn.execute("SELECT COALESCE(sum(oi.qty), 0) FROM order_changes ch JOIN order_items oi "
                        "ON oi.order_id = ch.order_id WHERE ch.phone = ? AND oi.product_id = ?",
                        (phone, product_id)).fetchone()[0]


def _cart(conn, phone: str) -> list[dict]:
    items = rows(conn.execute(
        "SELECT c.product_id, p.name, p.price, c.qty, p.stock, round(p.price * c.qty, 2) AS line_total "
        "FROM cart_items c JOIN products p ON p.id = c.product_id WHERE c.phone = ? ORDER BY p.name", (phone,)))
    for i in items:
        i["stock"] += _held(conn, phone, i["product_id"])
    return items


def _checkout_hash(items: list[dict], cust: dict, payment: str, changing: int | None = None) -> str:
    """Fingerprint of everything the customer confirms: lines, prices, delivery details, payment, and
    whether this is a new order or a change to an existing one."""
    parts = [sorted((i["product_id"], i["qty"], i["price"]) for i in items),
             cust.get("name"), cust.get("city"), cust.get("address"), payment]
    if changing:
        parts.append(f"changes order {changing}")
    key = json.dumps(parts, ensure_ascii=False)
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def pending_checkout(db_path: Path, phone: str) -> dict | None:
    """The latest unused summary that still matches the cart and details, i.e. awaiting confirmation."""
    with connect(db_path) as conn:
        ck = conn.execute("SELECT token, cart_hash, summary_json FROM checkouts WHERE phone = ? AND used = 0 "
                          "ORDER BY rowid DESC LIMIT 1", (phone,)).fetchone()
        if not ck:
            return None
        summary = json.loads(ck["summary_json"])
        items, cust, changing = _cart(conn, phone), _customer(conn, phone), _changing(conn, phone)
    if not items or _checkout_hash(items, cust, summary["payment"], changing) != ck["cart_hash"]:
        return None
    return {"checkout_token": ck["token"], "summary": summary}


def _customer(conn, phone: str) -> dict:
    row = conn.execute("SELECT phone, name, city, address FROM customers WHERE phone = ?", (phone,)).fetchone()
    return dict(row) if row else {"phone": phone, "name": None, "city": None, "address": None}


def view_cart(ctx: ToolContext) -> dict:
    with connect(ctx.db_path) as conn:
        items = _cart(conn, ctx.phone)
        cust = _customer(conn, ctx.phone)
        changing = _changing(conn, ctx.phone)
    subtotal = money(sum(i["line_total"] for i in items))
    out: dict[str, Any] = {"items": [{k: i[k] for k in ("product_id", "name", "price", "qty", "line_total")}
                                     for i in items], "subtotal": subtotal}
    if not items:
        out["note"] = "Cart is empty."
    elif subtotal < FREE_SHIPPING_FROM:
        out["free_shipping_gap"] = money(FREE_SHIPPING_FROM - subtotal)
    if items and changing:
        out["changes_order"] = changing
    if items and cust["city"]:
        out["shipping"] = shipping_fee(cust["city"], subtotal)
        out["total"] = money(subtotal + out["shipping"])
    return out


def add_to_cart(ctx: ToolContext, product_id: int, qty: int = 1) -> dict:
    qty = int(qty)
    if not 1 <= qty <= 10:
        raise ToolError("qty must be between 1 and 10")
    _ask_change_or_second(ctx)
    with connect(ctx.db_path) as conn:
        p = conn.execute("SELECT id, name, stock FROM products WHERE id = ?", (int(product_id),)).fetchone()
        if not p:
            raise ToolError(f"Product {product_id} not found")
        have = conn.execute("SELECT qty FROM cart_items WHERE phone = ? AND product_id = ?",
                            (ctx.phone, p["id"])).fetchone()
        stock = p["stock"] + _held(conn, ctx.phone, p["id"])
    if have:
        # Models tend to re-add an item they already added in an earlier turn. Adding twice must not double it.
        return {"already_in_cart": p["name"], "qty_in_cart": have["qty"],
                "note": "Nothing changed: this product is already in the cart. Only if the customer asked for a "
                        "different quantity, call update_cart_item with the new total quantity.",
                "cart": view_cart(ctx)}
    new_qty = qty
    with connect(ctx.db_path) as conn:
        if stock <= 0:
            raise ToolError(f"{p['name']} is out of stock. Offer a similar in-stock product instead.")
        if new_qty > stock:
            raise ToolError(f"Only {stock} of {p['name']} left; cannot put {new_qty} in the cart.")
        conn.execute("INSERT INTO cart_items (phone, product_id, qty) VALUES (?,?,?) "
                     "ON CONFLICT(phone, product_id) DO UPDATE SET qty = excluded.qty", (ctx.phone, p["id"], new_qty))
    return {"added": p["name"], "qty_in_cart": new_qty, "cart": view_cart(ctx)}


def update_cart_item(ctx: ToolContext, product_id: int, qty: int) -> dict:
    qty = int(qty)
    with connect(ctx.db_path) as conn:
        if qty <= 0:
            conn.execute("DELETE FROM cart_items WHERE phone = ? AND product_id = ?", (ctx.phone, int(product_id)))
            if not _cart(conn, ctx.phone):  # emptying the cart drops the change; the placed order stays as it is
                conn.execute("DELETE FROM order_changes WHERE phone = ?", (ctx.phone,))
        else:
            p = conn.execute("SELECT name, stock FROM products WHERE id = ?", (int(product_id),)).fetchone()
            if not p:
                raise ToolError(f"Product {product_id} not found")
            stock = p["stock"] + _held(conn, ctx.phone, int(product_id))
            if qty > stock:
                raise ToolError(f"Only {stock} of {p['name']} left.")
            cur = conn.execute("UPDATE cart_items SET qty = ? WHERE phone = ? AND product_id = ?",
                               (qty, ctx.phone, int(product_id)))
            if not cur.rowcount:
                raise ToolError("That product is not in the cart; use add_to_cart.")
    return view_cart(ctx)


# ---------------------------------------------------------------- customer & checkout

def save_customer_details(ctx: ToolContext, name: str | None = None, city: str | None = None,
                          address: str | None = None) -> dict:
    with connect(ctx.db_path) as conn:
        conn.execute("INSERT OR IGNORE INTO customers (phone) VALUES (?)", (ctx.phone,))
        for col, val in (("name", name), ("city", city), ("address", address)):
            if val and str(val).strip():
                conn.execute(f"UPDATE customers SET {col} = ? WHERE phone = ?", (str(val).strip()[:200], ctx.phone))
        if name:
            conn.execute("UPDATE conversations SET name = ? WHERE phone = ?", (str(name).strip()[:80], ctx.phone))
        return _customer(conn, ctx.phone)


def quote_shipping(ctx: ToolContext, city: str, subtotal: float | None = None) -> dict:
    if subtotal is None:
        subtotal = view_cart(ctx)["subtotal"]
    fee = shipping_fee(city, float(subtotal))
    return {"city": city, "fee": fee, "days": "1-2" if is_amman(city) else "2-3",
            "free_from": FREE_SHIPPING_FROM, "subtotal_used": money(subtotal)}


def prepare_checkout(ctx: ToolContext, payment: str = "cod") -> dict:
    if payment not in ("cod", "cliq"):
        raise ToolError("payment must be 'cod' (cash on delivery) or 'cliq'")
    with connect(ctx.db_path) as conn:
        items = _cart(conn, ctx.phone)
        cust = _customer(conn, ctx.phone)
        changing = _changing(conn, ctx.phone)
        if not items:
            raise ToolError("Cart is empty.")
        if changing:
            _require_changeable(conn, ctx.phone, changing)
        missing = [k for k in ("name", "city", "address") if not cust[k]]
        if missing:
            raise ToolError(f"Missing customer details: {', '.join(missing)}. Ask the customer, then call "
                            "save_customer_details.")
        short = [i["name"] for i in items if i["qty"] > i["stock"]]
        if short:
            raise ToolError(f"Not enough stock for: {', '.join(short)}")
        subtotal = money(sum(i["line_total"] for i in items))
        fee = shipping_fee(cust["city"], subtotal)
        summary = {
            "items": [{"name": i["name"], "qty": i["qty"], "price": i["price"], "line_total": i["line_total"]}
                      for i in items],
            "subtotal": subtotal, "shipping": fee, "total": money(subtotal + fee), "payment": payment,
            "name": cust["name"], "city": cust["city"], "address": cust["address"],
            "gift_sample": subtotal >= GIFT_SAMPLE_FROM,
        }
        if changing:
            summary["changes_order"] = changing
        fingerprint = _checkout_hash(items, cust, payment, changing)
        shown = conn.execute("SELECT token FROM checkouts WHERE phone = ? AND cart_hash = ? AND used = 0 "
                             "ORDER BY rowid DESC LIMIT 1", (ctx.phone, fingerprint)).fetchone()
        if shown and shown["token"] not in ctx.turn_tokens:
            # The customer already saw this exact summary in an earlier message: keep its token.
            return {"checkout_token": shown["token"], "summary": summary, "already_shown": True,
                    "next": "The customer already saw this summary. If they confirmed, call place_order now."}
        token = "CK-" + secrets.token_hex(3).upper()
        conn.execute("INSERT INTO checkouts (token, phone, cart_hash, summary_json) VALUES (?,?,?,?)",
                     (token, ctx.phone, fingerprint, json.dumps(summary, ensure_ascii=False)))
    ctx.turn_tokens.add(token)
    which = (f"This CHANGES order #{changing} and is not applied yet: say both clearly. " if changing else "")
    return {"checkout_token": token, "summary": summary,
            "next": which + "Show this summary to the customer and ask them to confirm. Call place_order only after "
                    "they confirm in their next message."}


def _require_changeable(conn, phone: str, order_id: int):
    order = conn.execute("SELECT * FROM orders WHERE id = ? AND phone = ?", (order_id, phone)).fetchone()
    if not order:
        raise ToolError(f"No order #{order_id} on this phone number.")
    if order["status"] != "confirmed":
        raise ToolError(f"Order #{order_id} is '{order['status']}' and can no longer be changed. Tell the customer, and "
                        "offer a separate order or a team member. If a change to it was started, call "
                        "drop_order_change first.")
    return order


def start_order_change(ctx: ToolContext, order_id: int) -> dict:
    """Load a placed order into the cart so it can be edited. The order itself is untouched until the
    customer confirms the new summary."""
    order_id = int(order_id)
    with connect(ctx.db_path) as conn:
        _require_changeable(conn, ctx.phone, order_id)
    _ask_change_or_second(ctx)
    with connect(ctx.db_path) as conn:
        order = _require_changeable(conn, ctx.phone, order_id)
        if _changing(conn, ctx.phone) != order_id:
            if _cart(conn, ctx.phone):
                raise ToolError("The cart already holds other items. Ask the customer about them, or empty the cart "
                                "with update_cart_item qty 0, then call this again.")
            conn.execute("INSERT INTO order_changes (phone, order_id) VALUES (?,?) "
                         "ON CONFLICT(phone) DO UPDATE SET order_id = excluded.order_id", (ctx.phone, order_id))
            conn.execute("INSERT INTO cart_items (phone, product_id, qty) SELECT ?, product_id, sum(qty) "
                         "FROM order_items WHERE order_id = ? GROUP BY product_id", (ctx.phone, order_id))
    return {"changing_order": order_id, "payment": order["payment"], "cart": view_cart(ctx),
            "next": "Apply the change with update_cart_item / add_to_cart, then prepare_checkout with the same payment "
                    "unless the customer changes it. The order stays as it was until they confirm the new summary."}


def drop_order_change(ctx: ToolContext) -> dict:
    with connect(ctx.db_path) as conn:
        changing = _changing(conn, ctx.phone)
        if not changing:
            raise ToolError("No order change is in progress.")
        conn.execute("DELETE FROM cart_items WHERE phone = ?", (ctx.phone,))
        conn.execute("DELETE FROM order_changes WHERE phone = ?", (ctx.phone,))
    return {"order_id": changing, "note": "The change was dropped; the order stays exactly as it was."}


def place_order(ctx: ToolContext, checkout_token: str) -> dict:
    token = str(checkout_token).strip()
    if token in ctx.turn_tokens:
        raise ToolError("The customer has not seen this summary yet. Send it and wait for their confirmation.")
    with connect(ctx.db_path) as conn:
        ck = conn.execute("SELECT * FROM checkouts WHERE token = ? AND phone = ?", (token, ctx.phone)).fetchone()
        if not ck:
            raise ToolError("Unknown checkout token. Call prepare_checkout first.")
        if ck["used"]:
            raise ToolError("This checkout was already used for an order.")
        items = _cart(conn, ctx.phone)
        summary = json.loads(ck["summary_json"])
        changing = _changing(conn, ctx.phone)
        if not items or _checkout_hash(items, _customer(conn, ctx.phone), summary["payment"],
                                       changing) != ck["cart_hash"]:
            raise ToolError("The cart or delivery details changed since the summary. Call prepare_checkout again "
                            "and get a new confirmation.")
        values = (summary["name"], summary["subtotal"], summary["shipping"], summary["total"], summary["payment"],
                  summary["city"], summary["address"])
        if changing:
            # Same order number, new contents. The status check is part of the update, so an order the team
            # ships at this moment is not edited. Any later failure rolls the whole change back.
            cur = conn.execute(
                "UPDATE orders SET customer_name = ?, subtotal = ?, shipping = ?, total = ?, payment = ?, city = ?, "
                "address = ?, updated_at = datetime('now') WHERE id = ? AND phone = ? AND status = 'confirmed'",
                (*values, changing, ctx.phone))
            if not cur.rowcount:
                _require_changeable(conn, ctx.phone, changing)
            for it in conn.execute("SELECT product_id, qty FROM order_items WHERE order_id = ?", (changing,)).fetchall():
                conn.execute("UPDATE products SET stock = stock + ? WHERE id = ?", (it["qty"], it["product_id"]))
            conn.execute("DELETE FROM order_items WHERE order_id = ?", (changing,))
        for i in items:
            cur = conn.execute("UPDATE products SET stock = stock - ? WHERE id = ? AND stock >= ?",
                               (i["qty"], i["product_id"], i["qty"]))
            if not cur.rowcount:
                raise ToolError(f"{i['name']} just went out of stock.")
        order_id = changing or conn.execute(
            "INSERT INTO orders (customer_name, subtotal, shipping, total, payment, city, address, phone, status) "
            "VALUES (?,?,?,?,?,?,?,?,'confirmed')", (*values, ctx.phone)).lastrowid
        conn.executemany("INSERT INTO order_items VALUES (?,?,?,?,?)",
                         [(order_id, i["product_id"], i["name"], i["qty"], i["price"]) for i in items])
        conn.execute("DELETE FROM cart_items WHERE phone = ?", (ctx.phone,))
        conn.execute("DELETE FROM order_changes WHERE phone = ?", (ctx.phone,))
        conn.execute("DELETE FROM order_questions WHERE phone = ?", (ctx.phone,))
        conn.execute("UPDATE checkouts SET used = 1 WHERE token = ?", (token,))
    return {"order_id": order_id, "status": "confirmed", "changed_existing_order": bool(changing), "total": summary["total"], "payment": summary["payment"],
            "delivery_days": "1-2" if is_amman(summary["city"]) else "2-3"}


# ---------------------------------------------------------------- orders after purchase

_STATUS_AR = {"confirmed": "مؤكد وقيد التجهيز", "shipped": "تم الشحن", "delivered": "تم التسليم",
              "cancelled": "ملغي"}


def get_order_status(ctx: ToolContext, order_id: int | None = None) -> dict:
    with connect(ctx.db_path) as conn:
        if order_id is not None:
            found = rows(conn.execute("SELECT * FROM orders WHERE id = ? AND phone = ?", (int(order_id), ctx.phone)))
            if not found:
                # Same answer whether the order does not exist or belongs to someone else.
                raise ToolError(f"No order #{order_id} on this phone number.")
        else:
            found = rows(conn.execute("SELECT * FROM orders WHERE phone = ? ORDER BY id DESC LIMIT 3", (ctx.phone,)))
        for o in found:
            o["items"] = rows(conn.execute("SELECT name, qty, unit_price FROM order_items WHERE order_id = ?",
                                           (o["id"],)))
            o["status_ar"] = _STATUS_AR[o["status"]]
            for k in ("phone", "address"):
                o.pop(k, None)
    return {"orders": found} if found else {"orders": [], "note": "No orders on this phone number."}


def cancel_order(ctx: ToolContext, order_id: int) -> dict:
    with connect(ctx.db_path) as conn:
        o = conn.execute("SELECT id, status FROM orders WHERE id = ? AND phone = ?",
                         (int(order_id), ctx.phone)).fetchone()
        if not o:
            raise ToolError(f"No order #{order_id} on this phone number.")
        if o["status"] != "confirmed":
            raise ToolError(f"Order #{order_id} is '{o['status']}' and can no longer be cancelled; see the "
                            "returns policy.")
        conn.execute("UPDATE orders SET status = 'cancelled', updated_at = datetime('now') WHERE id = ?", (o["id"],))
        for it in conn.execute("SELECT product_id, qty FROM order_items WHERE order_id = ?", (o["id"],)).fetchall():
            conn.execute("UPDATE products SET stock = stock + ? WHERE id = ?", (it["qty"], it["product_id"]))
        if _changing(conn, ctx.phone) == o["id"]:  # drop a half-finished change to the order just cancelled
            conn.execute("DELETE FROM cart_items WHERE phone = ?", (ctx.phone,))
            conn.execute("DELETE FROM order_changes WHERE phone = ?", (ctx.phone,))
    return {"order_id": int(order_id), "status": "cancelled"}


# ---------------------------------------------------------------- knowledge & handoff

def search_policies(ctx: ToolContext, query: str) -> list[dict]:
    return ctx.kb.search(query, k=3)


def handoff_to_human(ctx: ToolContext, reason: str) -> dict:
    with connect(ctx.db_path) as conn:
        conn.execute("UPDATE conversations SET mode = 'human', handoff_reason = ? WHERE phone = ?",
                     (str(reason)[:300], ctx.phone))
    ctx.handed_off = True
    return {"handed_off": True, "next": "Tell the customer a team member will reply here shortly. Do not promise "
                                        "anything the team has not approved."}


TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("search_products",
         "Search the perfume catalog. Use for recommendations and any product or price question. Filters are "
         "optional; query is free text in Arabic or English (notes, mood, occasion, season, name).",
         _obj({"query": {"type": "string"},
               "family": {"type": "string", "description": "عود، مسك، زهري، منعش، خشبي، شرقي"},
               "gender": {"type": "string", "enum": ["men", "women"]},
               "category": {"type": "string", "enum": ["perfume", "oil", "bakhoor", "mist", "gift"]},
               "max_price": {"type": "number", "description": "Budget in JOD"},
               "limit": {"type": "integer"}}), search_products),
    Tool("get_product", "Full details of one product by id.", _obj({"product_id": {"type": "integer"}},
                                                                  ["product_id"]), get_product),
    Tool("add_to_cart", "Put a product that is not yet in the cart into it. If it is already there, nothing "
         "changes; use update_cart_item to change a quantity.",
         _obj({"product_id": {"type": "integer"}, "qty": {"type": "integer"}}, ["product_id"]), add_to_cart),
    Tool("update_cart_item", "Set the total quantity of a product in the cart; qty 0 removes it.",
         _obj({"product_id": {"type": "integer"}, "qty": {"type": "integer"}}, ["product_id", "qty"]),
         update_cart_item),
    Tool("view_cart", "Show the cart with subtotal, shipping and total.", _obj({}), view_cart),
    Tool("save_customer_details", "Save the customer's name, city and delivery address as they give them.",
         _obj({"name": {"type": "string"}, "city": {"type": "string"}, "address": {"type": "string"}}),
         save_customer_details),
    Tool("quote_shipping", "Delivery fee and time for a city.", _obj({"city": {"type": "string"}}, ["city"]),
         quote_shipping),
    Tool("prepare_checkout",
         "Validate the cart and customer details and build the final order summary with a checkout_token. "
         "Always show the summary and get the customer's confirmation before place_order.",
         _obj({"payment": {"type": "string", "enum": ["cod", "cliq"]}}), prepare_checkout),
    Tool("place_order", "Create the order after the customer confirmed the summary in a later message.",
         _obj({"checkout_token": {"type": "string"}}, ["checkout_token"]), place_order),
    Tool("start_order_change", "Edit an order that was already placed but not shipped: loads its items into the cart. "
         "Only after the customer made clear they want to change that order, not to place another one.",
         _obj({"order_id": {"type": "integer"}}, ["order_id"]), start_order_change),
    Tool("drop_order_change", "The customer no longer wants the change they started: discard it and keep the placed "
         "order as it was.", _obj({}), drop_order_change),
    Tool("get_order_status", "Status of the customer's orders; omit order_id for their latest orders.",
         _obj({"order_id": {"type": "integer"}}), get_order_status),
    Tool("cancel_order", "Cancel one of the customer's orders that has not shipped yet.",
         _obj({"order_id": {"type": "integer"}}, ["order_id"]), cancel_order),
    Tool("search_policies", "Search store policies: shipping, returns, payment, samples, gift wrapping, hours, "
                            "perfume care.", _obj({"query": {"type": "string"}}, ["query"]), search_policies),
    Tool("handoff_to_human",
         "Pass the conversation to a human team member: the customer asks for a person, a complaint, a broken or "
         "wrong item, a refund, or anything you cannot solve with your tools.",
         _obj({"reason": {"type": "string", "description": "One short line for the store team, in Arabic: what happened and what the customer needs."}}, ["reason"]), handoff_to_human),
]}


def call_tool(ctx: ToolContext, name: str, args: dict[str, Any]) -> tuple[bool, Any]:
    tool = TOOLS.get(name)
    if not tool:
        return False, f"Unknown tool {name}"
    try:
        return True, tool.fn(ctx, **(args or {}))
    except ToolError as exc:
        return False, str(exc)
    except (TypeError, ValueError) as exc:
        return False, f"Bad arguments for {name}: {exc}"
