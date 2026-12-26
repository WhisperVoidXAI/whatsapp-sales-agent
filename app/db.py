"""SQLite storage: catalog, customers, carts, orders and the conversation log."""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS products (
    id INTEGER PRIMARY KEY,
    sku TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    name_en TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('perfume','oil','bakhoor','mist','gift')),
    family TEXT NOT NULL,
    gender TEXT NOT NULL CHECK (gender IN ('men','women','unisex')),
    top_notes TEXT NOT NULL,
    heart_notes TEXT NOT NULL,
    base_notes TEXT NOT NULL,
    occasion TEXT NOT NULL,
    season TEXT NOT NULL,
    longevity_hours INTEGER NOT NULL,
    size_ml INTEGER NOT NULL,
    price REAL NOT NULL,
    stock INTEGER NOT NULL,
    description TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS customers (
    phone TEXT PRIMARY KEY,
    name TEXT,
    city TEXT,
    address TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS cart_items (
    phone TEXT NOT NULL,
    product_id INTEGER NOT NULL REFERENCES products(id),
    qty INTEGER NOT NULL CHECK (qty > 0),
    PRIMARY KEY (phone, product_id)
);
CREATE TABLE IF NOT EXISTS checkouts (
    token TEXT PRIMARY KEY,
    phone TEXT NOT NULL,
    cart_hash TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    used INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY,
    phone TEXT NOT NULL,
    customer_name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('confirmed','shipped','delivered','cancelled')),
    subtotal REAL NOT NULL,
    shipping REAL NOT NULL,
    total REAL NOT NULL,
    payment TEXT NOT NULL CHECK (payment IN ('cod','cliq')),
    city TEXT NOT NULL,
    address TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS order_items (
    order_id INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    name TEXT NOT NULL,
    qty INTEGER NOT NULL,
    unit_price REAL NOT NULL
);
-- A cart that edits an existing order instead of creating a new one.
CREATE TABLE IF NOT EXISTS order_changes (
    phone TEXT PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(id)
);
-- The customer was asked "change this order or place a second one?" about order_id.
CREATE TABLE IF NOT EXISTS order_questions (
    phone TEXT PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(id)
);
CREATE TABLE IF NOT EXISTS conversations (
    phone TEXT PRIMARY KEY,
    name TEXT,
    channel TEXT NOT NULL DEFAULT 'simulator' CHECK (channel IN ('whatsapp','simulator')),
    mode TEXT NOT NULL DEFAULT 'bot' CHECK (mode IN ('bot','human')),
    handoff_reason TEXT,
    unread INTEGER NOT NULL DEFAULT 0,
    last_inbound_at TEXT,
    last_message_at TEXT,
    last_preview TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    phone TEXT NOT NULL,
    direction TEXT NOT NULL CHECK (direction IN ('in','out')),
    author TEXT NOT NULL CHECK (author IN ('customer','bot','staff','system')),
    text TEXT NOT NULL,
    wa_id TEXT UNIQUE,
    status TEXT NOT NULL DEFAULT 'stored',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_messages_phone ON messages(phone, id);
CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY,
    phone TEXT NOT NULL,
    message_id INTEGER,
    reply_id INTEGER,
    steps_json TEXT NOT NULL,
    latency_ms INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA)


def rows(cursor) -> list[dict]:
    return [dict(r) for r in cursor.fetchall()]
