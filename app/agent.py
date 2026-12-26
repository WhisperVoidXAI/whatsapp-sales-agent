"""The sales agent: a tool-calling loop over the store's catalog, cart, orders and policies.

Guardrails that run in code, not in the prompt:
* an order needs a summary the customer has seen and confirmed (see tools.place_order);
* every price the answer quotes must exist in the catalog or in a tool result of this turn;
* a conversation handed to a human stays silent until staff give it back.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime
from typing import Any, Iterator

from .db import connect
from .llm import LLM, LLMError
from .rag import KnowledgeBase
from .tools import TOOLS, ToolContext, call_tool, pending_checkout, view_cart

SYSTEM_PROMPT = """You are the WhatsApp sales assistant of {store}, a perfume house in Amman, Jordan.
Now: {now}. Customer phone: {phone}. Known customer details: {customer}.

{pending}
How you work:
- Reply in the language of the customer's LATEST message: English message -> English reply; Arabic -> Arabic in
  their dialect (Jordanian/Gulf). Warm, short, like a good
  shop assistant on WhatsApp: 1-6 short lines, no long lists, at most one emoji.
- Recommend from the catalog only: call search_products, then suggest 2-3 products with one line each on why
  they fit (notes, occasion, longevity) and the price. Ask one question at a time when you need taste, budget,
  gender or occasion.
- Every price, fee and total must come from a tool result. Currency is JOD (دينار).
- Store facts (shipping, returns, payment, samples, gift wrap, hours) come from search_policies. Never invent a
  policy, discount or delivery date.
- Ordering: add_to_cart -> collect name, city and address (save_customer_details) -> ask payment (cash on
  delivery or CliQ) -> prepare_checkout -> send the summary and ask the customer to confirm -> only after they
  confirm in a new message, call place_order with the checkout_token and give them the order number.
- After an order is placed, a message like "make it two" or "add X" can mean two things. Unless the customer already
  said which, ask one short question first and do not touch the cart: change order #N, or a second order?
  Change -> start_order_change, apply it, prepare_checkout, send the new summary and wait for a confirmation.
  Second order -> the usual ordering steps; the first order stays as it is.
- Order questions: get_order_status. The customer can only see orders on their own phone number.
- Hand off with handoff_to_human when the customer asks for a person, complains, reports a broken or wrong item,
  asks for a refund, or you cannot help. Never argue with an upset customer.
- Never ask for card numbers or passwords. Never claim an order, cancellation or handoff you did not make.
- WhatsApp formatting: *bold* with single asterisks, no markdown headings or tables."""

_UNSEEN = " The customer has not seen your draft: write the reply fresh and do not mention any correction."
ORDER_GUARD = ("SYSTEM CHECK: your answer mentions order number(s) {ids}, but no such order exists for this "
               "customer. Orders exist only after place_order succeeds. Rewrite the answer truthfully." + _UNSEEN)
PRICE_GUARD = ("SYSTEM CHECK: your answer quotes amount(s) {amounts} that do not appear in the catalog or in any "
               "tool result. Check them with read-only tools (search_products, get_product, view_cart, quote_shipping): do NOT "
               "add, change or remove cart items for this check. Then rewrite the answer using only real prices and "
               "totals." + _UNSEEN)
STEP_LIMIT = ("SYSTEM CHECK: the tool budget for this message is used up. Do not call tools. Reply to the customer "
              "now with what you have, and say what is still pending.")
FALLBACK = "عذراً، حصل خلل تقني بسيط. حوّلت محادثتك لأحد الموظفين وسيرد عليك هنا قريباً 🙏"

_AMOUNT = re.compile(r"(\d+(?:[.,]\d{1,3})?)\s*(?:دينار|دنانير|د\.?أ|JOD|JD)", re.I)
_ORDER_ID = re.compile(r"(?:طلب(?:ك|كم)?|order)\s*(?:رقم|number|no\.?)?\s*:?\s*\*?#?\s*(\d{1,7})", re.I)
_ARABIC = re.compile(r"[\u0600-\u06FF]")
_LATIN = re.compile(r"[A-Za-z]{2,}")


def is_english(text: str) -> bool:
    """True for a message written in Latin script with no Arabic letters (e.g. "Hi, any summer perfume?")."""
    return not _ARABIC.search(text) and bool(_LATIN.search(text))


_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")


def quoted_amounts(text: str) -> set[float]:
    """Money amounts an answer quotes, e.g. '45 دينار', '32.5 JOD', '٣ دنانير'."""
    return {round(float(m.replace(",", ".")), 2) for m in _AMOUNT.findall((text or "").translate(_AR_DIGITS))}


def numbers_in(obj: Any) -> set[float]:
    found: set[float] = set()
    if isinstance(obj, bool):
        return found
    if isinstance(obj, (int, float)):
        found.add(round(float(obj), 2))
    elif isinstance(obj, dict):
        for v in obj.values():
            found |= numbers_in(v)
    elif isinstance(obj, list):
        for v in obj:
            found |= numbers_in(v)
    elif isinstance(obj, str):
        found |= {round(float(x), 2) for x in re.findall(r"\d+(?:\.\d+)?", obj.translate(_AR_DIGITS))}
    return found


def to_whatsapp(text: str) -> str:
    """Markdown from the model -> WhatsApp formatting."""
    text = re.sub(r"\*\*(.+?)\*\*", r"*\1*", text)
    text = re.sub(r"^[ \t]*[*\-][ \t]+", "• ", text, flags=re.M)  # markdown bullets show as raw '*' on WhatsApp
    text = re.sub(r"^#{1,6}\s*(.+)$", r"*\1*", text, flags=re.M)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


class SalesAgent:
    def __init__(self, llm: LLM, db_path, kb: KnowledgeBase, store_name: str, max_steps: int = 8,
                 history_messages: int = 16):
        self.llm, self.db_path, self.kb = llm, db_path, kb
        self.store_name, self.max_steps, self.history_messages = store_name, max_steps, history_messages
        # Fees and thresholds the policies state (delivery fee, free-shipping minimum...) may be quoted freely.
        self.policy_amounts = set().union(*(quoted_amounts(c.text) for c in kb.chunks)) if kb.chunks else set()

    # -------------------------------------------------------------- context
    def _history(self, phone: str, before_id: int | None) -> list[dict[str, str]]:
        with connect(self.db_path) as conn:
            msgs = conn.execute(
                "SELECT direction, author, text FROM messages WHERE phone = ? AND (? IS NULL OR id < ?) "
                "AND author != 'system' ORDER BY id DESC LIMIT ?",
                (phone, before_id, before_id, self.history_messages)).fetchall()
        out = []
        for m in reversed(msgs):
            if m["direction"] == "in":
                out.append({"role": "user", "content": m["text"]})
            else:
                prefix = "[team member] " if m["author"] == "staff" else ""
                out.append({"role": "assistant", "content": prefix + m["text"]})
        return out

    def _known_amounts(self, phone: str) -> set[float]:
        with connect(self.db_path) as conn:
            prices = {round(r[0], 2) for r in conn.execute("SELECT price FROM products")}
            for r in conn.execute("SELECT subtotal, shipping, total FROM orders WHERE phone = ?", (phone,)):
                prices |= {round(x, 2) for x in r}
            for r in conn.execute("SELECT summary_json FROM checkouts WHERE phone = ?", (phone,)):
                prices |= numbers_in(json.loads(r[0]))
        # The live cart: line totals, subtotal, and subtotal plus each possible delivery fee.
        cart = view_cart(ToolContext(self.db_path, self.kb, phone))
        prices |= numbers_in(cart)
        if cart.get("items"):
            prices |= {round(cart["subtotal"] + fee, 2) for fee in (0.0, 2.0, 3.0)}
        return prices | self.policy_amounts | {0.0}

    def _order_ids(self, phone: str) -> set[int]:
        with connect(self.db_path) as conn:
            return {r[0] for r in conn.execute("SELECT id FROM orders WHERE phone = ?", (phone,))}

    def _system(self, phone: str) -> str:
        with connect(self.db_path) as conn:
            c = conn.execute("SELECT name, city, address FROM customers WHERE phone = ?", (phone,)).fetchone()
            open_orders = [(o["id"], o["total"], conn.execute(
                "SELECT group_concat(qty || ' x ' || name, ', ') FROM order_items WHERE order_id = ?", (o["id"],)
            ).fetchone()[0]) for o in conn.execute("SELECT id, total FROM orders WHERE phone = ? AND "
                                                   "status = 'confirmed' ORDER BY id DESC LIMIT 3", (phone,)).fetchall()]
        customer = json.dumps(dict(c), ensure_ascii=False) if c else "none yet"
        ck = pending_checkout(self.db_path, phone)
        cart = view_cart(ToolContext(self.db_path, self.kb, phone))
        pending = "".join(f"Placed, not shipped yet: order #{i}: {items}, total {total} JOD.\n"
                          for i, total, items in open_orders)
        if cart["items"]:
            lines = ", ".join(f"{i['qty']} x {i['name']} (id {i['product_id']})" for i in cart["items"])
            pending += f"Cart right now: {lines}. Do not add these again unless the customer asks for more.\n"
            if cart.get("changes_order"):
                pending += (f"This cart is a CHANGE to order #{cart['changes_order']}, not a new order. It is not applied until "
                            "they confirm. If they no longer want it, call drop_order_change before you reply.\n")
        if ck:
            pending += (f"Order summary already sent and awaiting the customer's confirmation: checkout_token "
                       f"{ck['checkout_token']}, total {ck['summary']['total']} JOD. If the customer confirms, call "
                       f"place_order with this token. If they change something, update it and prepare_checkout again.\n")
        return SYSTEM_PROMPT.format(store=self.store_name, now=datetime.now().strftime("%A %Y-%m-%d %H:%M"),
                                    phone=phone, customer=customer, pending=pending)

    # -------------------------------------------------------------- loop
    def run(self, phone: str, text: str, message_id: int | None = None) -> Iterator[dict[str, Any]]:
        """Yield trace events; the last one is {'type': 'done', ...} with the answer."""
        start = time.perf_counter()
        steps: list[dict[str, Any]] = []

        def emit(event: dict[str, Any]) -> dict[str, Any]:
            event["t_ms"] = int((time.perf_counter() - start) * 1000)
            steps.append(event)
            return event

        ctx = ToolContext(self.db_path, self.kb, phone, customer_text=text)
        schemas = [t.schema() for t in TOOLS.values()]
        system = self._system(phone)
        if is_english(text):
            system += "\nLANGUAGE: the customer's latest message is in English. Write your whole reply in English."
        messages: list[dict[str, Any]] = [{"role": "system", "content": system},
                                          *self._history(phone, message_id), {"role": "user", "content": text}]
        seen: set[float] = set()
        answer: str | None = None
        guard_used = False
        try:
            for _ in range(self.max_steps):
                reply = self.llm.chat(messages, schemas)
                if not reply.tool_calls:
                    candidate = to_whatsapp(reply.content or "")
                    fake_orders = sorted({int(n) for n in _ORDER_ID.findall(candidate.translate(_AR_DIGITS))}
                                         - self._order_ids(phone))
                    if fake_orders and not guard_used:
                        guard_used = True
                        yield emit({"type": "guardrail", "message": f"Answer cites order(s) {fake_orders} that do "
                                                                    "not exist for this customer."})
                        messages.append({"role": "assistant", "content": candidate})
                        messages.append({"role": "user", "content": ORDER_GUARD.format(ids=fake_orders)})
                        continue
                    unknown = sorted(quoted_amounts(candidate) - seen - self._known_amounts(phone))
                    if unknown and not guard_used:
                        guard_used = True
                        yield emit({"type": "guardrail", "message": f"Unverified amounts {unknown}; asking the "
                                                                    "agent to check prices with tools."})
                        messages.append({"role": "assistant", "content": candidate})
                        messages.append({"role": "user", "content": PRICE_GUARD.format(amounts=unknown)})
                        continue
                    answer = candidate
                    break
                messages.append(reply.as_message())
                for tc in reply.tool_calls:
                    yield emit({"type": "tool_call", "tool": tc.name, "args": tc.arguments})
                    ok, result = call_tool(ctx, tc.name, tc.arguments)
                    if ok:
                        seen |= numbers_in(result)
                    payload = json.dumps(result, ensure_ascii=False, default=str)
                    yield emit({"type": "tool_result", "tool": tc.name, "ok": ok, "preview": payload[:500]})
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": payload[:8000]})
            else:
                messages.append({"role": "user", "content": STEP_LIMIT})
                answer = to_whatsapp(self.llm.chat(messages).content or "") or None
        except LLMError as exc:
            yield emit({"type": "error", "message": str(exc)[:300]})
            answer = None
        if not answer:
            # Never leave a customer on read: hand over to the team.
            call_tool(ctx, "handoff_to_human", {"reason": "Assistant could not answer (technical error)"})
            yield emit({"type": "handoff", "reason": "technical error"})
            answer = FALLBACK
        elif ctx.handed_off:
            yield emit({"type": "handoff", "reason": "agent decision"})
        latency = int((time.perf_counter() - start) * 1000)
        yield {"type": "done", "answer": answer, "steps": steps, "latency_ms": latency,
               "handed_off": ctx.handed_off}
