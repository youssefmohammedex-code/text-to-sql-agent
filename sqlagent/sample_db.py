"""Builds the sample database: a small online shop with seeded, reproducible data.

    python -m sqlagent.sample_db            # writes data/shop.db
    python -m sqlagent.sample_db other.db   # writes somewhere else

The same seed always gives the same database, so evaluation runs are comparable.
"""

from __future__ import annotations

import random
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "shop.db"
SEED = 42

# Comments inside CREATE TABLE are kept by SQLite, so the model sees them in the schema.
SCHEMA = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    first_name TEXT NOT NULL,
    last_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    country TEXT NOT NULL,
    city TEXT NOT NULL,
    signup_date TEXT NOT NULL  -- 'YYYY-MM-DD'
);
CREATE TABLE categories (
    category_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category_id INTEGER NOT NULL REFERENCES categories(category_id),
    price REAL NOT NULL,                     -- current list price
    stock INTEGER NOT NULL,                  -- units in the warehouse
    discontinued INTEGER NOT NULL DEFAULT 0  -- 1 if no longer sold, else 0
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date TEXT NOT NULL,  -- 'YYYY-MM-DD'
    status TEXT NOT NULL       -- delivered, shipped, pending, cancelled or returned
);
CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL   -- price paid per unit, after any discount
);
CREATE TABLE reviews (
    review_id INTEGER PRIMARY KEY,
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    rating INTEGER NOT NULL,   -- 1 to 5 stars
    review_date TEXT NOT NULL, -- 'YYYY-MM-DD'
    comment TEXT               -- NULL when the customer left only a rating
);
"""

COUNTRIES = {  # country: (relative share of customers, cities)
    "Egypt": (30, ["Cairo", "Alexandria", "Giza", "Mansoura"]),
    "United States": (24, ["New York", "Chicago", "Austin"]),
    "United Kingdom": (15, ["London", "Manchester", "Leeds"]),
    "Germany": (11, ["Berlin", "Munich", "Hamburg"]),
    "France": (8, ["Paris", "Lyon"]),
    "Canada": (6, ["Toronto", "Vancouver"]),
    "India": (4, ["Mumbai", "Bangalore"]),
    "Brazil": (2, ["Sao Paulo"]),
}

FIRST_NAMES = [
    "Omar", "Mariam", "Youssef", "Salma", "Ahmed", "Nour", "Karim", "Laila", "James", "Emma",
    "Oliver", "Sophia", "Liam", "Mia", "Lukas", "Hannah", "Lea", "Hugo", "Chloe", "Noah",
    "Aarav", "Priya", "Lucas", "Ana", "Ethan", "Grace", "Adam", "Sara", "Felix", "Ines",
]
LAST_NAMES = [
    "Hassan", "Ibrahim", "Mahmoud", "Farouk", "Mostafa", "Smith", "Johnson", "Brown", "Taylor",
    "Wilson", "Muller", "Schmidt", "Weber", "Martin", "Bernard", "Dubois", "Tremblay", "Roy",
    "Sharma", "Patel", "Silva", "Santos", "Evans", "Walker", "Khalil", "Nasser", "Fischer",
]

PRODUCTS = {  # category: ((low, high) price range, product names)
    "Books": ((8, 45), ["The Silent River", "Data Science Basics", "Cairo Nights", "Learning SQL",
                        "The Last Orchard", "Mountains of Salt", "A Brief History of Maps"]),
    "Electronics": ((15, 260), ["Wireless Earbuds", "USB-C Charger", "Bluetooth Speaker", "Smartwatch",
                                "Mechanical Keyboard", "HD Webcam", "Portable SSD 1TB"]),
    "Home & Kitchen": ((10, 120), ["Chef Knife", "Non-stick Pan", "Coffee Grinder", "Glass Teapot",
                                   "Bamboo Cutting Board", "Electric Kettle", "Spice Rack"]),
    "Toys": ((6, 80), ["Wooden Puzzle", "Remote Control Car", "Building Blocks Set", "Plush Bear",
                       "Board Game Night", "Kite", "Science Kit"]),
    "Sports": ((5, 150), ["Yoga Mat", "Running Shoes", "Dumbbell Pair", "Football", "Water Bottle",
                          "Tennis Racket", "Jump Rope"]),
    "Clothing": ((8, 120), ["Cotton T-Shirt", "Denim Jacket", "Wool Scarf", "Rain Coat", "Linen Shirt",
                            "Sneakers", "Baseball Cap"]),
    "Beauty": ((4, 90), ["Face Cream", "Shampoo", "Lip Balm", "Perfume", "Sunscreen SPF 50", "Hair Dryer"]),
    "Garden": ((3, 60), ["Garden Hose", "Pruning Shears", "Flower Seeds Pack", "Watering Can", "Plant Pot Set"]),
}

COMMENTS = {
    1: ["Broke after a week.", "Not as described.", "Would not buy again."],
    2: ["Disappointing quality.", "Arrived late and damaged.", "Too expensive for what it is."],
    3: ["It is okay.", "Does the job.", "Average, nothing special."],
    4: ["Good value.", "Works well.", "Happy with it."],
    5: ["Excellent!", "Exactly what I needed.", "Great quality, highly recommend."],
}

FIRST_ORDER_DAY = date(2023, 1, 1)
LAST_ORDER_DAY = date(2024, 12, 31)
N_CUSTOMERS = 220
N_ORDERS = 1600


def _day_between(rng: random.Random, start: date, end: date) -> date:
    return start + timedelta(days=rng.randint(0, (end - start).days))


def build(path: str | Path = DEFAULT_DB, seed: int = SEED) -> Path:
    """Create (or overwrite) the database at `path` and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    rng = random.Random(seed)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA)
        _fill(conn, rng)
        conn.commit()
    finally:
        conn.close()
    return path


def _fill(conn: sqlite3.Connection, rng: random.Random) -> None:
    # Customers. About 15% never order, so "customers without orders" has an answer.
    countries = list(COUNTRIES)
    shares = [COUNTRIES[c][0] for c in countries]
    customers = []  # (id, signup_date, order weight)
    for cid in range(1, N_CUSTOMERS + 1):
        first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
        country = rng.choices(countries, weights=shares)[0]
        city = rng.choice(COUNTRIES[country][1])
        signup = _day_between(rng, date(2022, 1, 1), date(2024, 11, 30))
        email = f"{first}.{last}{cid}@example.com".lower()
        conn.execute(
            "INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?)",
            (cid, first, last, email, country, city, signup.isoformat()),
        )
        weight = 0.0 if rng.random() < 0.15 else rng.uniform(0.3, 3.0)
        customers.append((cid, signup, weight))

    # Categories and products. A few products are never ordered; each has a hidden "quality"
    # that drives its ratings, so some products are clearly liked and others clearly not.
    products = []  # (id, price, popularity, quality)
    pid = 0
    for cat_id, (category, ((low, high), names)) in enumerate(PRODUCTS.items(), start=1):
        conn.execute("INSERT INTO categories VALUES (?, ?)", (cat_id, category))
        for name in names:
            pid += 1
            price = round(rng.randint(low, high) - 0.01, 2)
            stock = rng.randint(0, 25) if rng.random() < 0.2 else rng.randint(26, 300)
            discontinued = 1 if rng.random() < 0.1 else 0
            conn.execute(
                "INSERT INTO products VALUES (?, ?, ?, ?, ?, ?)",
                (pid, name, cat_id, price, stock, discontinued),
            )
            popularity = 0.0 if rng.random() < 0.06 else rng.uniform(0.2, 3.0)
            quality = rng.uniform(1.8, 4.9)
            products.append((pid, price, popularity, quality))

    # Orders, their items and reviews of delivered items.
    order_customers = [c for c in customers if c[2] > 0]
    sellable = [p for p in products if p[2] > 0]
    recent = LAST_ORDER_DAY - timedelta(days=30)
    item_id = review_id = 0
    for oid in range(1, N_ORDERS + 1):
        cid, signup, _ = rng.choices(order_customers, weights=[c[2] for c in order_customers])[0]
        day = _day_between(rng, max(signup, FIRST_ORDER_DAY), LAST_ORDER_DAY)
        if day > recent:
            status = rng.choices(["delivered", "shipped", "pending", "cancelled"], weights=[30, 35, 25, 10])[0]
        else:
            status = rng.choices(["delivered", "cancelled", "returned"], weights=[80, 11, 9])[0]
        conn.execute("INSERT INTO orders VALUES (?, ?, ?, ?)", (oid, cid, day.isoformat(), status))

        n_items = rng.choices([1, 2, 3, 4], weights=[50, 30, 15, 5])[0]
        chosen = {p[0]: p for p in rng.choices(sellable, weights=[p[2] for p in sellable], k=n_items)}
        for prod_id, price, _, quality in chosen.values():
            item_id += 1
            quantity = rng.choice([1, 1, 1, 1, 2, 2, 3, 5])
            unit_price = round(price * 0.9, 2) if rng.random() < 0.15 else price
            conn.execute(
                "INSERT INTO order_items VALUES (?, ?, ?, ?, ?)",
                (item_id, oid, prod_id, quantity, unit_price),
            )
            if status == "delivered" and rng.random() < 0.35:
                review_id += 1
                rating = min(5, max(1, round(rng.gauss(quality, 0.9))))
                comment = None if rng.random() < 0.4 else rng.choice(COMMENTS[rating])
                review_day = day + timedelta(days=rng.randint(3, 30))
                conn.execute(
                    "INSERT INTO reviews VALUES (?, ?, ?, ?, ?, ?)",
                    (review_id, prod_id, cid, rating, review_day.isoformat(), comment),
                )


if __name__ == "__main__":
    out = build(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DB)
    print(f"Wrote {out}")
