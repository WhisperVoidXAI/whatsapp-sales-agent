# Wasla — WhatsApp AI Sales Agent

**وصلة** is an AI sales and support assistant that answers a store's customers on WhatsApp, and a staff console where the team watches every conversation live and takes over when needed.

The demo store is **دار الريحان للعطور**, a fictional perfume house in Amman with 23 products, real shipping and return policies, and 36 past orders. The assistant recommends perfumes, builds the cart, takes the delivery details, confirms the order, tracks it, and passes angry or unusual cases to a person.

![Staff console: a real order placed by the assistant, with the tools it used under each reply](docs/screenshots/01-console.png)

| Handoff to the team | Orders ledger |
|---|---|
| ![A complaint handed to a person](docs/screenshots/02-handoff.png) | ![Orders](docs/screenshots/03-orders.png) |
| **Simulator with live tool trace** | **English customer** |
| ![Simulator](docs/screenshots/04-simulator.png) | ![English](docs/screenshots/05-english.png) |

All conversations in the screenshots are real runs of the assistant (Gemini) through the simulator.

## What it does

| For customers (on WhatsApp) | For the team (staff console) |
|---|---|
| Recommends perfumes by taste, occasion, gender and budget | Live inbox: every message appears the moment it arrives |
| Answers shipping, return and payment questions from the store's own policies | Each assistant reply shows *how* it got there: the tools it called and their timings |
| Adds to cart, collects name, city and address, quotes delivery | Take over a conversation with one click; the assistant goes silent until you hand it back |
| Sends an order summary and places the order only after the customer confirms | Orders ledger: ship, deliver or cancel; the customer gets a WhatsApp update automatically |
| Tracks or cancels the customer's own orders | Figures: revenue, orders, conversion rate, waiting for staff, reply time |
| Hands off to a person on complaints, damaged items or a direct request | A built-in simulator to test the assistant without a phone |

Arabic (Jordanian/Gulf dialect) and English; the assistant replies in the language of the customer's latest message.

## Guardrails enforced in code, not only in the prompt

A sales assistant that invents a price or places an order nobody confirmed is worse than none. These rules are checked by the server:

- **No order without confirmation.** `prepare_checkout` returns a summary and a token. `place_order` refuses a token issued in the same turn, so the customer must see the summary and reply before the order exists. If the cart, the address or the payment method changes after the summary, the token is void.
- **"Make it two" is asked about, not guessed.** Right after an order, a message like that can mean *change my order* or *a second order*. Unless the customer already said which, the server refuses to start a cart until the assistant has asked. A change keeps the same order number, needs its own summary and confirmation, and is applied in one transaction: if the order ships or an item sells out first, the order stays exactly as it was.
- **No invented prices.** Every amount in a reply written as `دينار` / `JOD` is checked against the catalog, the store's policy files and this turn's tool results. An unknown amount sends the draft back to the model to recheck with its tools.
- **The right language.** A message written in English gets an explicit instruction to answer in English.
- **No invented order numbers.** A reply that cites an order number this customer does not have is sent back the same way.
- **Privacy between customers.** The tools are bound to the sender's phone number: a customer can only see, confirm or cancel their own cart and orders; asking about someone else's order number gets the same answer as a number that does not exist.
- **Stock.** Out-of-stock items cannot be added, quantities are capped by stock, stock is taken at order time and returned on cancel.
- **Fail safe.** If the model is down or loops, the customer gets a polite message and the conversation moves to the staff queue instead of going silent.

## WhatsApp Cloud API

- `GET /webhook` answers Meta's verification challenge.
- `POST /webhook` verifies the `X-Hub-Signature-256` HMAC of every call with the app secret; without a secret configured the webhook refuses to run (503).
- Messages are deduplicated by WhatsApp message id (Meta retries), marked as read, answered in the background so Meta gets its 200 at once.
- Delivery statuses (sent, delivered, read, failed) are shown on each message in the console.
- Staff replies and order notifications respect WhatsApp's 24-hour customer-service window.
- Long replies are split at 4096 characters; markdown is converted to WhatsApp formatting.

Without WhatsApp credentials, everything runs on the simulator.

## Run it

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # Windows: .venv\Scripts\pip
cp .env.example .env                              # add LLM_API_KEY
.venv/bin/uvicorn app.main:create_app --factory --port 8000
```

Open http://localhost:8000. The database is created and seeded on first start (`data/wasla.db`).

The model is any OpenAI-compatible endpoint; the default is Google Gemini (`gemini-3.1-flash-lite`).

Docker:

```bash
docker build -t wasla .
docker run -p 8000:8000 --env-file .env -v wasla-data:/data wasla
```

### Connect a real WhatsApp number

1. In Meta for Developers, create an app with the WhatsApp product.
2. Put `WHATSAPP_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_APP_SECRET` and a `WHATSAPP_VERIFY_TOKEN` of your choice in `.env`.
3. Expose the server over HTTPS (for a test: `cloudflared tunnel --url http://localhost:8000`).
4. In the app's WhatsApp > Configuration, set the callback URL to `https://<your-host>/webhook` with the same verify token, and subscribe to `messages`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests run offline: the model is replaced by a scripted one and WhatsApp by a fake transport. They cover the confirmation flow, changing a placed order, cart and address changes, privacy between customers, stock, the price and order-number guards, handoff, model failure, the webhook signature, retries, delivery statuses, the 24-hour window and order notifications.

## Layout

```
app/
  agent.py      tool-calling loop, system prompt, guardrails
  tools.py      catalog, cart, checkout, orders, policies, handoff
  service.py    conversations: receive, reply, take over, order updates, live events
  whatsapp.py   webhook parsing, signature check, Cloud API client, simulator
  main.py       FastAPI app: webhook, console API, live stream (SSE)
  rag.py        policy search (BM25 with Arabic normalization)
  db.py seed.py SQLite schema and demo data
knowledge/      store policies the assistant answers from
static/         staff console (single page, no build step)
docs/stitch/    the original screens designed in Google Stitch
tests/
```

## License

MIT
