/* Wasla staff console: inbox, conversation with trace, orders ledger, simulator. Live over SSE. */
(() => {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];

  // ---------------------------------------------------------------- helpers
  function h(tag, attrs = {}, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid.nodeType ? kid : String(kid));
    return el;
  }
  /** Render WhatsApp formatting (*bold*, _italic_, ~strike~) as DOM nodes, never as HTML strings. */
  function waText(text) {
    const frag = document.createDocumentFragment();
    const re = /([*_~])([^*_~\n]+?)\1/g;
    let last = 0, m;
    while ((m = re.exec(text))) {
      if (m.index > last) frag.append(text.slice(last, m.index));
      frag.append(h({ "*": "strong", _: "em", "~": "s" }[m[1]], {}, m[2]));
      last = re.lastIndex;
    }
    frag.append(text.slice(last));
    return frag;
  }
  const money = (n) => `${Number(n || 0).toFixed(2)} JOD`;
  const fmtPhone = (p) => {
    p = String(p || "");
    return p.startsWith("962") && p.length === 12 ? `+962 ${p.slice(3, 5)} ${p.slice(5, 8)} ${p.slice(8)}` : `+${p}`;
  };
  const toDate = (ts) => (ts ? new Date(ts.replace(" ", "T") + "Z") : null);  // SQLite timestamps are UTC
  const hhmm = (ts) => { const d = toDate(ts); return d ? d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" }) : ""; };
  const dayLabel = (ts) => { const d = toDate(ts); return d ? d.toLocaleDateString("ar-JO-u-nu-latn", { weekday: "long", day: "numeric", month: "long" }) : ""; };
  const shortDate = (ts) => { const d = toDate(ts); return d ? d.toLocaleDateString("en-GB", { day: "2-digit", month: "2-digit" }) + " " + hhmm(ts) : ""; };
  const sameDay = (a, b) => toDate(a)?.toDateString() === toDate(b)?.toDateString();

  const STATUS = {
    confirmed: ["مؤكد", "chip-olive"], shipped: ["تم الشحن", "chip-saffron"],
    delivered: ["تم التسليم", "chip-olive-solid"], cancelled: ["ملغي", "chip-rose"],
  };
  const statusChip = (s) => h("span", { class: `chip ${(STATUS[s] || ["", "chip-plain"])[1]}` }, (STATUS[s] || [s])[0]);
  const PAYMENT = { cod: "عند الاستلام", cliq: "CliQ" };
  const TOOL_AR = {
    search_products: "استعلام الكتالوج", get_product: "تفاصيل منتج", add_to_cart: "تحديث السلة",
    update_cart_item: "تعديل السلة", view_cart: "عرض السلة", save_customer_details: "حفظ بيانات العميل",
    quote_shipping: "حساب التوصيل", prepare_checkout: "ملخص الطلب", place_order: "تثبيت الطلب",
    get_order_status: "تتبع طلب", cancel_order: "إلغاء طلب", start_order_change: "تعديل طلب", drop_order_change: "ترك التعديل", search_policies: "سياسات المتجر",
    handoff_to_human: "تحويل لموظف",
  };

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      ...opts, headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      body: opts.body ? JSON.stringify(opts.body) : undefined,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : `HTTP ${res.status}`);
    return data;
  }
  let toastTimer;
  function toast(text, err = false) {
    const t = $("#toast");
    t.textContent = text; t.className = "toast" + (err ? " err" : ""); t.hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(() => (t.hidden = true), 4200);
  }
  const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
  const ERR_AR = {
    "24 hours": "مرّ أكثر من 24 ساعة على آخر رسالة من العميل: واتساب لا يسمح بالرد الحر إلا بقالب معتمد.",
  };
  const arError = (msg) => Object.entries(ERR_AR).find(([k]) => msg.includes(k))?.[1] || msg;

  // ---------------------------------------------------------------- trace rendering
  /** Pair tool_call/tool_result events into rows with their own duration. */
  function traceRows(steps) {
    const out = [];
    let prevT = 0;
    for (const s of steps || []) {
      if (s.type === "tool_call") out.push({ kind: "tool", tool: s.tool, args: s.args, start: s.t_ms, ok: null });
      else if (s.type === "tool_result") {
        const row = [...out].reverse().find((r) => r.kind === "tool" && r.tool === s.tool && r.ok === null);
        if (row) { row.ok = s.ok; row.ms = Math.max(1, s.t_ms - row.start); row.preview = s.preview; }
      } else if (s.type === "guardrail") out.push({ kind: "guard", text: s.message, t: s.t_ms });
      else if (s.type === "handoff") out.push({ kind: "handoff", text: s.reason });
      else if (s.type === "error") out.push({ kind: "error", text: s.message });
      prevT = s.t_ms || prevT;
    }
    return out;
  }
  const argText = (args) => Object.entries(args || {})
    .map(([k, v]) => `${k}=${typeof v === "string" ? JSON.stringify(v) : JSON.stringify(v)}`).join(", ");

  function stepsList(rows) {
    return h("div", { class: "steps" }, rows.map((r) => {
      if (r.kind === "tool")
        return h("div", { class: "step" }, h("span", { class: "call", title: argText(r.args) }, `${r.tool}(${argText(r.args)})`),
          h("span", { class: "ms" + (r.ok === false ? " fail" : "") }, r.ok === null ? "…" : r.ok ? `${r.ms}ms` : `error · ${r.ms}ms`));
      if (r.kind === "guard")
        return h("div", { class: "step guard" }, h("span", { class: "call" }, "guardrail: " + r.text), h("span", { class: "ms" }, "recheck"));
      return h("div", { class: "step handoff" }, h("span", { class: "call" }, `${r.kind}: ${r.text}`));
    }));
  }

  function traceBlock(trace, open = false) {
    const rows = traceRows(trace.steps);
    const tools = rows.filter((r) => r.kind === "tool").length;
    const guards = rows.filter((r) => r.kind === "guard").length;
    const summary = `${tools} tool${tools === 1 ? "" : "s"}${guards ? ` · ${guards} guard` : ""} · ${(trace.latency_ms / 1000).toFixed(1)}s`;
    const d = h("details", { class: "trace", open },
      h("summary", {}, h("span", { class: "lbl" }, "كيف وصل المساعد للرد"), h("span", { class: "mono-sm", dir: "ltr" }, summary)));
    if (rows.length) d.append(stepsList(rows));
    else d.append(h("div", { class: "steps" }, h("span", { class: "note" }, "ردّ مباشر بدون أدوات.")));
    return d;
  }

  function orderCard(o) {
    return h("article", { class: "order-card" },
      h("header", {}, h("h3", {}, "ملخص الطلب ", h("span", { class: "mono", dir: "ltr" }, `#${o.id}`)), statusChip(o.status)),
      (o.items || []).map((i) => h("div", { class: "line" }, h("span", { class: "muted" }, `${i.qty} × ${i.name}`),
        h("span", { class: "mono" }, money(i.qty * i.unit_price)))),
      h("div", { class: "line" }, h("span", { class: "muted" }, `التوصيل (${o.city})`), h("span", { class: "mono" }, money(o.shipping))),
      h("div", { class: "line" }, h("span", { class: "muted" }, "الدفع"), h("span", {}, PAYMENT[o.payment] || o.payment)),
      h("div", { class: "line total" }, h("span", {}, "الإجمالي المستحق"), h("span", { class: "mono" }, money(o.total))));
  }

  // ---------------------------------------------------------------- state
  const state = {
    status: null, convs: [], filter: "all", q: "", current: null, detail: null,
    typing: {}, live: {}, orderFilter: "",
    sim: { phone: null, name: "سارة", turn: 0 },
  };

  // ---------------------------------------------------------------- masthead
  async function loadStatus() {
    state.status = await api("/api/status");
    $("#store-name").textContent = state.status.store;
    const pill = $("#live-pill");
    if (state.status.whatsapp) { pill.className = "pill pill-ok"; $("#live-text").textContent = "المساعد متصل · واتساب"; }
    else { pill.className = "pill pill-sim"; $("#live-text").textContent = "وضع المحاكي · واتساب غير مربوط"; }
  }
  const loadStats = debounce(async () => {
    const s = await api("/api/stats");
    $("#k-revenue").textContent = s.revenue_30d.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    $("#k-orders").textContent = s.orders_30d;
    $("#k-conv").textContent = `${s.conversion_rate}%`;
    $("#k-waiting").textContent = s.waiting_for_staff;
    $("#k-alert").hidden = !s.waiting_for_staff;
    $("#k-latency").textContent = s.avg_reply_ms ? `${(s.avg_reply_ms / 1000).toFixed(1)}s` : "—";
  }, 250);

  // ---------------------------------------------------------------- inbox
  async function loadConvs() {
    state.convs = await api("/api/conversations");
    renderInbox();
  }
  function upsertConv(c) {
    const i = state.convs.findIndex((x) => x.phone === c.phone);
    if (i >= 0) state.convs[i] = { ...state.convs[i], ...c }; else state.convs.unshift(c);
    state.convs.sort((a, b) => (b.last_message_at || "").localeCompare(a.last_message_at || ""));
    renderInbox();
  }
  function renderInbox() {
    const q = state.q.trim();
    const list = state.convs.filter((c) => (state.filter === "all" || c.mode === state.filter) &&
      (!q || (c.name || "").includes(q) || c.phone.includes(q.replace(/\D/g, "") || "~") || (c.last_preview || "").includes(q)));
    $("#c-all").textContent = `(${state.convs.length})`;
    $("#c-bot").textContent = `(${state.convs.filter((c) => c.mode === "bot").length})`;
    $("#c-human").textContent = `(${state.convs.filter((c) => c.mode === "human").length})`;
    const box = $("#inbox-list");
    box.replaceChildren(...list.map((c) => h("button", {
      class: "conv" + (c.phone === state.current ? " active" : ""), onclick: () => openConv(c.phone),
    },
      h("div", { class: "row between gap-sm" }, h("span", { class: "name" }, c.name || "عميل بدون اسم"),
        h("span", { class: "mono-sm muted", dir: "ltr" }, hhmm(c.last_message_at))),
      h("div", { class: "row between gap-sm" }, h("span", { class: "mono-sm muted", dir: "ltr" }, fmtPhone(c.phone)),
        h("span", { class: "row gap-xs" },
          c.channel === "simulator" ? h("span", { class: "chip chip-plain" }, "محاكي") : null,
          c.mode === "human" ? h("span", { class: "chip chip-rose" }, "موظف") : h("span", { class: "chip chip-saffron" }, "المساعد"))),
      h("div", { class: "row between gap-sm" },
        h("span", { class: "preview" }, state.typing[c.phone] ? "المساعد يكتب…" : (c.last_preview || "").replace(/[*_~]/g, "")),
        c.unread && c.phone !== state.current ? h("span", { class: "badge-n" + (c.mode === "human" ? " rose" : "") }, c.unread) : null))));
    if (!list.length) box.append(h("div", { class: "empty", style: "padding:32px 16px" }, "لا توجد محادثات هنا بعد. جرّب المحاكي."));
  }

  // ---------------------------------------------------------------- conversation
  async function openConv(phone, { keepScroll = false } = {}) {
    const changed = state.current !== phone;
    state.current = phone;
    if (!$("#view-inbox").hidden && location.hash !== `#c/${phone}`) history.replaceState(null, "", `#c/${phone}`);
    try { state.detail = await api(`/api/conversations/${phone}`); }
    catch (e) { toast(e.message, true); return; }
    renderThread(changed || !keepScroll);
    renderSide();
    const conv = state.detail.conversation;
    if (conv.unread) { api(`/api/conversations/${phone}/read`, { method: "POST" }); upsertConv({ ...conv, unread: 0 }); }
    else renderInbox();
  }
  const refreshCurrent = debounce(() => state.current && openConv(state.current, { keepScroll: true }), 150);

  function renderThread(scroll = true) {
    const d = state.detail; if (!d) return;
    const c = d.conversation;
    $("#t-name").textContent = c.name || "عميل بدون اسم";
    $("#t-phone").textContent = fmtPhone(c.phone);
    const ch = $("#t-channel"); ch.hidden = false; ch.textContent = c.channel === "whatsapp" ? "واتساب" : "محاكي";
    const hb = $("#t-handler"); hb.hidden = false;
    hb.className = "chip " + (c.mode === "human" ? "chip-ink" : "chip-saffron");
    hb.textContent = c.mode === "human" ? "يتولى الرد: موظف" : "يتولى الرد: المساعد";

    const ordersById = Object.fromEntries(d.orders.map((o) => [o.id, o]));
    const box = $("#t-messages");
    const nodes = [];
    let prev = null;
    for (const m of d.messages) {
      if (!prev || !sameDay(prev.created_at, m.created_at)) nodes.push(h("div", { class: "day" }, dayLabel(m.created_at)));
      prev = m;
      const who = m.author === "customer" ? `${c.name || "العميل"} · العميل` : m.author === "bot" ? "المساعد الذكي · وصلة"
        : m.author === "staff" ? "فريق المتجر" : "النظام";
      const tag = m.author === "bot" ? h("span", { class: "chip chip-saffron" }, who)
        : m.author === "staff" ? h("span", { class: "chip chip-ink" }, who) : h("span", { class: "label-sm muted" }, who);
      const tick = m.direction === "out" && c.channel === "whatsapp"
        ? h("span", { class: `tick ${m.status}`, title: m.status }, { sending: "…", sent: "✓", delivered: "✓✓", read: "✓✓ read", failed: "failed" }[m.status] || "")
        : null;
      const time = h("span", { class: "mono-sm muted", dir: "ltr" }, hhmm(m.created_at));
      nodes.push(h("div", { class: `msg ${m.direction} ${m.author}` },
        h("div", { class: "meta" }, ...(m.direction === "in" ? [tag, time] : [tick, time, tag])),
        h("div", { class: "bubble" }, waText(m.text)),
        m.trace ? traceBlock(m.trace) : null));
      if (m.trace) {
        for (const s of m.trace.steps) {
          if (s.type === "tool_result" && s.ok && (s.tool === "place_order")) {
            try { const o = ordersById[JSON.parse(s.preview).order_id]; if (o) nodes.push(orderCard(o)); } catch { /* preview cut */ }
          }
        }
      }
    }
    if (state.typing[c.phone]) {
      const rows = traceRows(state.live[c.phone] || []);
      nodes.push(h("div", { class: "msg out bot live-trace" },
        h("div", { class: "meta" }, h("span", { class: "chip chip-saffron" }, "المساعد يعمل الآن")),
        h("div", { class: "typing" }, h("i"), h("i"), h("i")),
        rows.length ? h("details", { class: "trace", open: true }, h("summary", {}, h("span", { class: "lbl" }, "الأدوات قيد التنفيذ")), stepsList(rows)) : null));
    }
    if (!d.messages.length) nodes.push(h("div", { class: "empty" }, "لا رسائل بعد."));
    const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 120;
    box.replaceChildren(...nodes);
    if (scroll || nearBottom) box.scrollTop = box.scrollHeight;

    const human = c.mode === "human";
    $("#btn-takeover").disabled = human;
    $("#btn-return").disabled = !human;
    $("#reply-input").disabled = $("#reply-send").disabled = false;
    const st = $("#composer-status"); st.className = "label-sm muted";
    const lastIn = toDate(c.last_inbound_at);
    if (c.channel === "whatsapp" && lastIn && Date.now() - lastIn > 24 * 3600e3) {
      st.textContent = "خارج نافذة 24 ساعة: لا يمكن الرد الحر على واتساب"; st.className = "label-sm warn";
    } else if (human) st.textContent = c.handoff_reason ? `حُوّلت للفريق: ${c.handoff_reason}` : "الموظف يتولى المحادثة — المساعد متوقف";
    else st.textContent = c.channel === "whatsapp" ? "الرد يُرسل مباشرة عبر واتساب، وإرساله يوقف المساعد" : "محادثة من المحاكي";
  }

  function renderSide() {
    const d = state.detail; if (!d) return;
    const cu = d.customer || {};
    $("#cu-name").textContent = cu.name || d.conversation.name || "—";
    $("#cu-phone").textContent = fmtPhone(d.conversation.phone);
    $("#cu-city").textContent = cu.city || "—";
    $("#cu-address").textContent = cu.address || "—";
    $("#cu-badge").textContent = d.orders.length > 1 ? "عميل دائم" : d.orders.length ? "عميل" : "عميل جديد";

    const cart = d.cart || { items: [] };
    $("#cart-count").textContent = cart.items.length ? `${cart.items.reduce((a, i) => a + i.qty, 0)} items` : "";
    const cbox = $("#cart");
    if (!cart.items.length) cbox.replaceChildren(h("p", { class: "note" }, "السلة فارغة."));
    else cbox.replaceChildren(
      ...cart.items.map((i) => h("div", { class: "cart-item" },
        h("div", { class: "col" }, h("span", {}, i.name), h("span", { class: "label-sm muted" }, `الكمية ${i.qty} · ${money(i.price)}`)),
        h("span", { class: "mono-sm", dir: "ltr" }, money(i.line_total)))),
      h("div", { class: "col gap-xs", style: "padding-top:8px;border-top:1px solid var(--rule)" },
        h("div", { class: "line" }, h("span", { class: "muted" }, "المجموع الفرعي"), h("span", { class: "mono" }, money(cart.subtotal))),
        cart.shipping != null ? h("div", { class: "line" }, h("span", { class: "muted" }, `التوصيل (${cu.city || ""})`), h("span", { class: "mono" }, money(cart.shipping))) : null,
        cart.free_shipping_gap ? h("p", { class: "note" }, `يبقى ${money(cart.free_shipping_gap)} للتوصيل المجاني`) : null,
        cart.total != null ? h("div", { class: "line total" }, h("span", {}, "الإجمالي"), h("span", { class: "mono" }, money(cart.total))) : null));

    $("#orders-count").textContent = d.orders.length || "";
    const obox = $("#cu-orders");
    obox.replaceChildren(...(d.orders.length ? d.orders.map((o) => h("div", {},
      h("div", { class: "col" }, h("span", { class: "mono-sm", dir: "ltr" }, `#${o.id} · ${shortDate(o.created_at)}`),
        h("span", { class: "mono-sm muted", dir: "ltr" }, money(o.total))), statusChip(o.status)))
      : [h("p", { class: "note" }, "لا طلبات سابقة.")]));
  }

  async function setMode(mode) {
    try { await api(`/api/conversations/${state.current}/mode`, { method: "POST", body: { mode } }); refreshCurrent(); loadStats(); }
    catch (e) { toast(arError(e.message), true); }
  }

  // ---------------------------------------------------------------- orders
  async function loadOrders() {
    const list = await api(`/api/orders?limit=200${state.orderFilter ? `&status=${state.orderFilter}` : ""}`);
    const body = $("#orders-body");
    body.replaceChildren(...list.map((o) => {
      const act = (label, status, cls) => h("button", { class: `btn small ${cls}`, onclick: () => setOrder(o.id, status, label) }, label);
      const actions = o.status === "confirmed" ? [act("شحن", "shipped", "btn-primary"), act("إلغاء", "cancelled", "btn-danger")]
        : o.status === "shipped" ? [act("تسليم", "delivered", "btn-primary")] : [h("span", { class: "note" }, "—")];
      return h("tr", {},
        h("td", { class: "mono" }, `#${o.id}`),
        h("td", {}, h("div", { class: "col" }, h("span", { style: "font-weight:500" }, o.customer_name || "—"),
          h("span", { class: "mono-sm muted", dir: "ltr" }, fmtPhone(o.phone)),
          o.via_assistant ? h("span", { class: "via" }, "عبر المساعد") : null)),
        h("td", { class: "muted" }, `${o.city} · ${o.address}`),
        h("td", {}, o.items.map((i) => `${i.name}${i.qty > 1 ? ` ×${i.qty}` : ""}`).join(" + ")),
        h("td", { class: "mono" }, money(o.total)),
        h("td", {}, PAYMENT[o.payment] || o.payment),
        h("td", { class: "mono" }, shortDate(o.created_at)),
        h("td", {}, statusChip(o.status)),
        h("td", {}, h("div", { class: "actions" }, actions)));
    }));
    if (!list.length) body.append(h("tr", {}, h("td", { colspan: 9, class: "muted", style: "text-align:center;padding:32px" }, "لا طلبات بهذه الحالة.")));
  }
  async function setOrder(id, status, label) {
    if (status === "cancelled" && !confirm(`إلغاء الطلب #${id}؟ ستعود الكميات للمخزون ويصل العميل إشعار.`)) return;
    try {
      const r = await api(`/api/orders/${id}/status`, { method: "POST", body: { status } });
      toast(`الطلب #${id}: ${label} ✓ — ${r.notification === "Customer notified" ? "وصل العميل إشعار" : "لم يُرسل إشعار (خارج نافذة 24 ساعة أو بدون محادثة)"}`);
    } catch (e) { toast(arError(e.message), true); }
    loadOrders(); loadStats(); refreshCurrent();
  }

  // ---------------------------------------------------------------- simulator
  const randomPhone = () => "96279" + String(Math.floor(1e6 + Math.random() * 9e6));
  function simNew() {
    state.sim.phone = randomPhone(); state.sim.turn = 0;
    $("#sim-phone").value = state.sim.phone;
    $("#sim-session").textContent = `session: ${state.sim.phone}`;
    $("#sim-messages").replaceChildren(h("div", { class: "empty" }, "اكتب رسالة كأنك زبون على واتساب."));
    $("#sim-trace").replaceChildren(h("div", { class: "empty" }, "ستظهر هنا الأدوات التي يستدعيها المساعد لحظة بلحظة."));
  }
  async function simLoad() {
    // Re-open an existing simulator conversation (e.g. after a page reload).
    try {
      const d = await api(`/api/conversations/${state.sim.phone}`);
      $("#sim-messages").replaceChildren(...d.messages.map(simBubble));
      const box = $("#sim-messages"); box.scrollTop = box.scrollHeight;
    } catch { /* new number */ }
  }
  const simBubble = (m) => h("div", { class: `p-msg ${m.direction} ${m.author}` }, waText(m.text), h("time", { dir: "ltr" }, hhmm(m.created_at)));

  function simTraceCard(step, durationFrom) {
    if (step.type === "tool_result") return null;
    if (step.type === "tool_call") {
      const card = h("article", { class: "tcard", "data-tool": step.tool },
        h("header", {}, h("div", { class: "row gap-sm" },
          h("span", { class: "chip chip-saffron mono-sm", dir: "ltr" }, step.tool),
          h("span", { class: "label-sm muted" }, TOOL_AR[step.tool] || "")),
          h("span", { class: "chip chip-plain mono-sm stat", dir: "ltr" }, "running…")),
        h("div", { class: "io" },
          h("div", {}, h("span", { class: "label-sm muted" }, "المعطيات (Input)"), h("pre", {}, JSON.stringify(step.args, null, 1))),
          h("div", {}, h("span", { class: "label-sm muted" }, "النتيجة (Output)"), h("pre", { class: "out" }, "…"))));
      card.dataset.start = step.t_ms;
      return card;
    }
    const tone = step.type === "guardrail" ? "chip-saffron" : "chip-rose";
    const label = step.type === "guardrail" ? "تدخّل الضوابط" : step.type === "handoff" ? "تحويل لموظف" : "خطأ";
    return h("div", { class: `tnote ${tone}` }, h("strong", {}, label + ": "), step.message || step.reason);
  }
  function simStep(step) {
    const list = $("#sim-trace");
    $(".empty", list)?.remove();
    if (step.type === "tool_result") {
      const card = $$(`.tcard[data-tool="${step.tool}"]`, list).reverse().find((c) => !c.dataset.done);
      if (!card) return;
      card.dataset.done = "1";
      let pretty = step.preview;
      try { pretty = JSON.stringify(JSON.parse(step.preview), null, 1); } catch { /* truncated preview */ }
      $(".out", card).textContent = pretty;
      const ms = Math.max(1, step.t_ms - Number(card.dataset.start));
      const stat = $(".stat", card);
      stat.className = `chip mono-sm stat ${step.ok ? "chip-olive" : "chip-rose"}`;
      stat.textContent = `${ms}ms · ${step.ok ? "ok" : "error"}`;
      return;
    }
    const card = simTraceCard(step);
    if (card) list.append(card);
    list.parentElement.scrollTop = list.parentElement.scrollHeight;
  }
  async function simSend(text) {
    text = text.trim(); if (!text) return;
    state.sim.phone = $("#sim-phone").value.replace(/\D/g, "") || state.sim.phone;
    state.sim.name = $("#sim-name").value.trim() || null;
    const box = $("#sim-messages");
    $(".empty", box)?.remove();
    box.append(h("div", { class: "p-msg in" }, text, h("time", { dir: "ltr" }, hhmm(new Date().toISOString().slice(0, 19).replace("T", " ")))));
    const typing = h("div", { class: "typing", style: "align-self:flex-end" }, h("i"), h("i"), h("i"));
    box.append(typing); box.scrollTop = box.scrollHeight;
    state.sim.turn += 1;
    $(".empty", $("#sim-trace"))?.remove();
    $("#sim-trace").append(h("div", { class: "turn-head" }, `الرسالة ${state.sim.turn}: «${text.length > 40 ? text.slice(0, 40) + "…" : text}»`));
    try {
      const r = await api("/api/simulator/messages", { method: "POST", body: { phone: state.sim.phone, name: state.sim.name, text } });
      typing.remove();
      if (r.reply) box.append(simBubble(r.reply));
      else box.append(h("div", { class: "note", style: "align-self:center" }, "المحادثة مع موظف الآن: المساعد لا يرد. أعدها للمساعد من صفحة المحادثات."));
      if (r.latency_ms) $("#sim-trace").append(h("div", { class: "label-sm muted" }, `الرد خلال ${(r.latency_ms / 1000).toFixed(1)}s`));
    } catch (e) { typing.remove(); toast(e.message, true); }
    box.scrollTop = box.scrollHeight;
  }

  // ---------------------------------------------------------------- live events
  function connect() {
    const es = new EventSource("/api/stream");
    es.onmessage = (ev) => {
      const e = JSON.parse(ev.data);
      if (e.type === "message") {
        upsertConv(e.conversation);
        if (e.message.author !== "customer") { delete state.typing[e.conversation.phone]; delete state.live[e.conversation.phone]; }
        if (e.conversation.phone === state.current) refreshCurrent();
        if (e.conversation.phone === state.sim.phone && e.message.author === "staff") {
          $("#sim-messages").append(simBubble(e.message));
        }
        loadStats();
      } else if (e.type === "typing") {
        state.typing[e.phone] = true; state.live[e.phone] = [];
        renderInbox(); if (e.phone === state.current) renderThread(false);
      } else if (e.type === "trace_step") {
        (state.live[e.phone] ||= []).push(e.step);
        if (e.phone === state.current) renderThread(false);
        if (e.phone === state.sim.phone) simStep(e.step);
      } else if (e.type === "conversation") {
        upsertConv(e.conversation);
        if (e.conversation.phone === state.current) refreshCurrent();
        loadStats();
      } else if (e.type === "orders_changed") {
        if (!$("#view-orders").hidden) loadOrders();
        loadStats(); refreshCurrent();
      } else if (e.type === "status" && e.phone === state.current) refreshCurrent();
    };
    es.onerror = () => { $("#live-pill").className = "pill pill-off"; $("#live-text").textContent = "انقطع الاتصال… إعادة المحاولة"; };
    es.onopen = () => loadStatus();
  }

  // ---------------------------------------------------------------- routing & wiring
  function route() {
    const hash = location.hash.slice(1) || "inbox";
    const view = hash.startsWith("c/") ? "inbox" : ["inbox", "orders", "sim"].includes(hash) ? hash : "inbox";
    for (const v of ["inbox", "orders", "sim"]) $(`#view-${v}`).hidden = v !== view;
    $$(".tabs a").forEach((a) => a.classList.toggle("active", a.dataset.view === view));
    if (view === "orders") loadOrders();
    if (view === "inbox") {
      const phone = hash.startsWith("c/") ? hash.slice(2) : state.current || state.convs[0]?.phone;
      if (phone && phone !== state.current) openConv(phone);
    }
  }

  $$(".subtabs button").forEach((b) => b.addEventListener("click", () => {
    state.filter = b.dataset.filter;
    $$(".subtabs button").forEach((x) => x.classList.toggle("active", x === b));
    renderInbox();
  }));
  $("#inbox-search").addEventListener("input", (e) => { state.q = e.target.value; renderInbox(); });
  $("#btn-takeover").addEventListener("click", () => setMode("human"));
  $("#btn-return").addEventListener("click", () => setMode("bot"));
  $("#reply-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = $("#reply-input"); const text = input.value.trim();
    if (!text || !state.current) return;
    try { await api(`/api/conversations/${state.current}/reply`, { method: "POST", body: { text } }); input.value = ""; refreshCurrent(); }
    catch (err) { toast(arError(err.message), true); }
  });
  $$("#order-filters button").forEach((b) => b.addEventListener("click", () => {
    state.orderFilter = b.dataset.status;
    $$("#order-filters button").forEach((x) => x.classList.toggle("active", x === b));
    loadOrders();
  }));
  $("#sim-form").addEventListener("submit", (e) => { e.preventDefault(); const i = $("#sim-input"); simSend(i.value); i.value = ""; });
  $$("#sim-quick button").forEach((b) => b.addEventListener("click", () => simSend(b.textContent)));
  $("#sim-new").addEventListener("click", simNew);
  $("#sim-phone").addEventListener("change", (e) => {
    state.sim.phone = e.target.value.replace(/\D/g, ""); state.sim.turn = 0;
    $("#sim-session").textContent = `session: ${state.sim.phone}`;
    $("#sim-trace").replaceChildren(); simLoad();
  });
  window.addEventListener("hashchange", route);

  (async () => {
    simNew();
    await Promise.all([loadStatus(), loadConvs()]);
    loadStats();
    route();
    connect();
  })().catch((e) => toast(e.message, true));
})();
