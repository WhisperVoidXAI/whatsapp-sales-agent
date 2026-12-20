"""Demo store: a perfume house in Amman. Every name and number here is fictional."""
from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .db import connect

# name, name_en, category, family, gender, top, heart, base, occasion, season, hours, ml, price (JOD), stock, description
PRODUCTS = [
    ("عود ملكي", "Royal Oud", "perfume", "عود", "men", "زعفران، هيل", "عود كمبودي، ورد", "عنبر، جلد", "سهرات ومناسبات", "شتاء", 12, 100, 45.0, 14,
     "عود فاخر ثقيل بلمسة زعفران، ثباته عالٍ جداً وفوحانه قوي."),
    ("عود الصباح", "Morning Oud", "perfume", "عود", "unisex", "برغموت، فلفل وردي", "عود خفيف، ياسمين", "مسك أبيض، صندل", "يومي ودوام", "كل الفصول", 8, 75, 32.0, 22,
     "عود ناعم مناسب للدوام، غير مزعج في الأماكن المغلقة."),
    ("دهن عود هندي", "Indian Oud Oil", "oil", "عود", "unisex", "-", "عود هندي معتّق", "-", "سهرات ومناسبات", "شتاء", 24, 3, 38.0, 9,
     "دهن عود طبيعي مركّز، نقطة واحدة تكفي ليوم كامل."),
    ("مسك الطهارة", "Pure White Musk", "perfume", "مسك", "unisex", "مسك أبيض", "زهر القطن", "مسك نظيف", "يومي ودوام", "كل الفصول", 6, 50, 12.0, 40,
     "مسك نظيف ناعم، الأكثر طلباً للاستخدام اليومي."),
    ("مسك الغزال", "Gazelle Musk", "perfume", "مسك", "unisex", "يوسفي", "مسك، ورد", "عنبر، فانيليا", "يومي ودوام", "شتاء", 9, 100, 22.0, 25,
     "مسك دافئ بلمسة حلوة، ثباته جيد على الملابس."),
    ("مسك الرمان", "Pomegranate Musk", "perfume", "مسك", "women", "رمان، توت", "مسك، فاوانيا", "فانيليا", "يومي ودوام", "صيف", 6, 50, 15.0, 30,
     "مسك فواكه منعش وخفيف، محبوب عند الطالبات."),
    ("ورد طائفي", "Taifi Rose", "perfume", "زهري", "women", "ورد طائفي، ليمون", "ورد، فاوانيا", "مسك، باتشولي", "مناسبات وأعراس", "ربيع", 8, 100, 36.0, 12,
     "ورد طائفي حقيقي بفوحان راقٍ، مناسب للأعراس والمناسبات."),
    ("ياسمين الليل", "Night Jasmine", "perfume", "زهري", "women", "ياسمين، كمثرى", "مسك الروم، زهر البرتقال", "عنبر، صندل", "سهرات ومناسبات", "صيف", 9, 75, 29.0, 18,
     "ياسمين ليلي جذاب بقاعدة دافئة."),
    ("زهرة الكرز", "Cherry Blossom", "perfume", "زهري", "women", "كرز، برغموت", "زهر الكرز، فريزيا", "مسك أبيض", "يومي ودوام", "ربيع", 5, 50, 18.0, 27,
     "رائحة ناعمة بناتية خفيفة."),
    ("نسيم البحر", "Sea Breeze", "perfume", "منعش", "men", "ليمون، نعناع", "ملح بحري، لافندر", "أخشاب بيضاء", "يومي ودوام", "صيف", 6, 100, 24.0, 33,
     "عطر منعش مائي للصيف والرياضة والدوام."),
    ("حمضيات صيفية", "Summer Citrus", "perfume", "منعش", "unisex", "برتقال، جريب فروت", "نيرولي", "مسك", "يومي ودوام", "صيف", 4, 75, 16.0, 26,
     "حمضيات خفيفة جداً، مناسبة لحر الصيف."),
    ("أرض الأرز", "Cedar Land", "perfume", "خشبي", "men", "هيل، فلفل أسود", "أرز، فيتيفر", "جلد، عنبر", "دوام ومقابلات", "خريف", 9, 100, 34.0, 15,
     "عطر خشبي رجولي أنيق، مناسب للعمل والاجتماعات."),
    ("صندل وبخور", "Sandal & Incense", "perfume", "خشبي", "unisex", "بخور", "صندل، لبان", "عود، مسك", "سهرات ومناسبات", "شتاء", 10, 100, 39.0, 11,
     "مزيج شرقي خشبي بطابع البخور، ثباته ممتاز."),
    ("ليالي العنبر", "Amber Nights", "perfume", "شرقي", "unisex", "قرفة، زعفران", "عنبر، بخور", "فانيليا، تونكا", "سهرات ومناسبات", "شتاء", 11, 100, 42.0, 10,
     "شرقي دافئ حلو، الأقوى ثباتاً في الشتاء."),
    ("فانيلا شرقية", "Oriental Vanilla", "perfume", "شرقي", "women", "لوز، كمثرى", "فانيليا، ياسمين", "تونكا، مسك", "سهرات ومناسبات", "شتاء", 9, 75, 27.0, 20,
     "فانيليا دافئة جذابة، رائحة حلوة غير مزعجة."),
    ("بخور الريحان الفاخر", "Rayhan Luxury Bakhoor", "bakhoor", "عود", "unisex", "-", "عود، ورد", "عنبر", "البيت والضيوف", "كل الفصول", 0, 0, 14.0, 35,
     "بخور معطّر للبيت والمجالس، علبة 40 غرام."),
    ("معمول البخور", "Bakhoor Maamoul", "bakhoor", "شرقي", "unisex", "-", "مسك، عنبر", "صندل", "البيت والضيوف", "كل الفصول", 0, 0, 9.0, 50,
     "بخور معمول اقتصادي برائحة مسك وعنبر، 50 غرام."),
    ("معطر جسم مسك وورد", "Musk & Rose Body Mist", "mist", "مسك", "women", "ورد", "مسك", "مسك أبيض", "يومي ودوام", "كل الفصول", 3, 250, 8.0, 60,
     "معطر جسم وشعر خفيف، 250 مل."),
    ("معطر جسم حمضيات", "Citrus Body Mist", "mist", "منعش", "unisex", "ليمون", "نعناع", "مسك", "رياضة", "صيف", 2, 250, 7.5, 48,
     "معطر جسم منعش بعد الرياضة، 250 مل."),
    ("مجموعة عينات الريحان", "Rayhan Discovery Set", "gift", "متنوع", "unisex", "-", "6 عينات من الأكثر مبيعاً", "-", "تجربة وهدايا", "كل الفصول", 0, 30, 10.0, 70,
     "6 عينات 5 مل لتجربة الروائح قبل شراء الحجم الكامل، وتُخصم قيمتها عند شراء عطر كامل خلال شهر."),
    ("صندوق هدية العروس", "Bridal Gift Box", "gift", "زهري", "women", "-", "ورد طائفي 100 مل + مسك الطهارة 50 مل + بخور", "-", "مناسبات وأعراس", "كل الفصول", 0, 0, 55.0, 8,
     "صندوق هدية فاخر مع تغليف وكرت إهداء مجاني."),
    ("صندوق هدية الرجل", "Gentleman Gift Box", "gift", "عود", "men", "-", "عود ملكي 100 مل + دهن عود + بخور", "-", "هدايا", "كل الفصول", 0, 0, 79.0, 6,
     "أفخم هدية رجالية مع تغليف وكرت إهداء مجاني."),
    ("عود ملكي حجم سفر", "Royal Oud Travel", "perfume", "عود", "men", "زعفران، هيل", "عود كمبودي، ورد", "عنبر، جلد", "سهرات ومناسبات", "شتاء", 12, 30, 18.0, 0,
     "نفس عود ملكي بحجم سفر. نفد من المخزون حالياً."),
]

CITIES = ["عمّان", "إربد", "الزرقاء", "السلط", "مادبا", "العقبة"]
NAMES = ["سارة", "أحمد", "ليلى", "محمد", "نور", "عمر", "رهف", "يزن", "دانة", "خالد", "هبة", "فراس"]


def seed(db_path: Path, demo_history: bool = True, rng_seed: int = 7) -> None:
    with connect(db_path) as conn:
        if conn.execute("SELECT count(*) FROM products").fetchone()[0]:
            return
        for i, p in enumerate(PRODUCTS, start=1):
            conn.execute(
                "INSERT INTO products (sku, name, name_en, category, family, gender, top_notes, heart_notes, "
                "base_notes, occasion, season, longevity_hours, size_ml, price, stock, description) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (f"RH-{i:03d}", *p))
        if demo_history:
            _demo_orders(conn, random.Random(rng_seed))


def _demo_orders(conn, rng: random.Random) -> None:
    """Past orders so the dashboard has a history. Phones use the 0799 000 xxx demo range."""
    products = conn.execute("SELECT id, name, price FROM products WHERE stock > 0").fetchall()
    now = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)  # SQLite datetime('now') is UTC
    for n in range(36):
        phone = f"96279900{n:04d}"
        name, city = rng.choice(NAMES), rng.choice(CITIES)
        created = now - timedelta(days=rng.randint(1, 29), hours=rng.randint(0, 23))
        items = rng.sample(products, rng.choice([1, 1, 2, 3]))
        lines = [(p["id"], p["name"], rng.choice([1, 1, 2]), p["price"]) for p in items]
        subtotal = round(sum(q * pr for _, _, q, pr in lines), 2)
        shipping = 0.0 if subtotal >= 50 else (2.0 if city == "عمّان" else 3.0)
        status = rng.choices(["delivered", "shipped", "confirmed", "cancelled"], [62, 14, 14, 10])[0]
        conn.execute("INSERT INTO customers (phone, name, city, address, created_at) VALUES (?,?,?,?,?)",
                     (phone, name, city, "عنوان تجريبي", created.isoformat(sep=" ")))
        cur = conn.execute(
            "INSERT INTO orders (phone, customer_name, status, subtotal, shipping, total, payment, city, address, "
            "created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (phone, name, status, subtotal, shipping, round(subtotal + shipping, 2), rng.choice(["cod", "cliq"]),
             city, "عنوان تجريبي", created.isoformat(sep=" "), created.isoformat(sep=" ")))
        conn.executemany("INSERT INTO order_items VALUES (?,?,?,?,?)",
                         [(cur.lastrowid, pid, nm, q, pr) for pid, nm, q, pr in lines])
