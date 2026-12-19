"""Phase 1 check 1: load Chinook into in-memory SQLite and count rows."""
import os
import sqlite3

import requests
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

load_dotenv()
url = os.environ["CHINOOK_SQL_URL"]

resp = requests.get(url, timeout=60)
resp.raise_for_status()
script = resp.content.decode("utf-8-sig")
print(f"Downloaded {len(script):,} characters from {url}")

engine = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
raw = engine.raw_connection()
try:
    raw.driver_connection.executescript(script)
finally:
    raw.close()

expected = {"Customer": 59, "Track": 3503, "Invoice": 412}
ok = True
with engine.connect() as conn:
    for table, want in expected.items():
        got = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one()
        status = "OK" if got == want else "MISMATCH"
        ok &= got == want
        print(f"{table:<10} {got:>6}  (expected {want})  {status}")
    row = conn.execute(
        text("SELECT CustomerId, FirstName, LastName FROM Customer WHERE CustomerId = :cid"),
        {"cid": 5},
    ).one()
    print(f"Parameterised lookup, customer 5: {row.FirstName} {row.LastName}")

print("CHECK 1 PASSED" if ok else "CHECK 1 FAILED")
