"""Read-only SQLite database built from the public dashboard data, with guards around every query."""
from __future__ import annotations
import json, re, sqlite3, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = {
    "hourly": {"hour": "hour of the day, 0 to 23, averaged over all 55 days", "in_co2_ppm": "mean indoor CO2, ppm",
               "out_co2_ppm": "mean outdoor CO2, ppm", "in_temp_c": "mean indoor temperature, deg C",
               "out_temp_c": "mean outdoor temperature, deg C", "in_rh_pct": "mean indoor relative humidity, %",
               "occupied_share": "share of readings with the room in use, 0 to 1"},
    "daily": {"date": "day as text, YYYY-MM-DD", "in_co2_mean": "mean indoor CO2, ppm", "in_co2_max": "peak indoor CO2, ppm",
              "out_co2_mean": "mean outdoor CO2, ppm", "in_temp_mean": "mean indoor temperature, deg C",
              "in_temp_max": "highest indoor temperature, deg C", "out_temp_mean": "mean outdoor temperature, deg C",
              "out_temp_max": "highest outdoor temperature, deg C", "in_rh_mean": "mean indoor relative humidity, %",
              "occupied_hours": "hours the room was in use that day"}}
SCHEMA = "\n".join(f"TABLE {t} (one row per {'hour of day' if t == 'hourly' else 'day'})\n" +
                   "\n".join(f"  {c}: {d}" for c, d in cols.items()) for t, cols in COLUMNS.items())
ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, 33}  # 33 = recursive CTE


class QueryError(ValueError):
    pass


def connect() -> sqlite3.Connection:
    s = (ROOT / "dashboard/data.js").read_text(encoding="utf-8")
    d = json.loads(s[s.index("{"):s.rindex("}") + 1])
    con = sqlite3.connect(":memory:")
    for t, cols in COLUMNS.items():
        con.execute(f"CREATE TABLE {t} ({', '.join(cols)})")
        con.executemany(f"INSERT INTO {t} VALUES ({', '.join('?' * len(cols))})", [[r[c] for c in cols] for r in d[t]])
    con.commit()
    con.set_authorizer(lambda a, *_: sqlite3.SQLITE_OK if a in ALLOWED else sqlite3.SQLITE_DENY)
    return con


def clean(sql: str) -> str:
    m = re.search(r"```(?:sql|sqlite)?\s*(.+?)```", sql, re.S | re.I)
    return (m.group(1) if m else sql).strip().rstrip(";").strip()


def run(con: sqlite3.Connection, sql: str, max_rows: int = 200, seconds: float = 2.0) -> tuple[list[str], list[tuple]]:
    """Run one SELECT. Writes, schema changes, several statements and slow queries are refused by the database itself."""
    sql = clean(sql)
    if not re.match(r"(select|with)\b", sql, re.I):
        raise QueryError("only SELECT queries are allowed")
    stop = time.monotonic() + seconds
    con.set_progress_handler(lambda: time.monotonic() > stop, 2000)
    try:
        cur = con.execute(sql)
        return [c[0] for c in cur.description], cur.fetchmany(max_rows)
    except (sqlite3.Error, sqlite3.Warning) as e:
        raise QueryError(str(e)) from None
    finally:
        con.set_progress_handler(None, 0)
