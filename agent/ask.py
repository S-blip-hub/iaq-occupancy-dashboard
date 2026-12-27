"""Ask the sensor data a question in plain English.

    python -m agent.ask "Which day had the worst peak CO2?"

Steps: the model writes SQL from the schema -> the database runs it read-only -> errors go back to the model, which
repairs its query (at most three tries) -> the model puts the result into words -> every number is checked against the rows.
"""
from __future__ import annotations
import argparse, re
from dataclasses import dataclass, field
from .database import SCHEMA, QueryError, clean, connect, run
from .llm import ChatModel, LLMError

CANNOT = "CANNOT_ANSWER"
WRITE = f"""You write SQLite queries for a room-sensor database covering 55 days in 2023.
{SCHEMA}
Rules: return one SELECT query and nothing else. Use only these tables and columns. Return only the columns the question
asks for. For "which day" return the date; for "what time" return the hour. If the data cannot answer the question, return {CANNOT}."""
EXPLAIN = "Answer the question in one or two plain sentences using only the query result. Copy numbers exactly. Do not add causes or advice."


@dataclass
class Result:
    question: str
    sql: str = ""
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    answer: str = ""
    tries: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _nums(t: str) -> list[float]:
    return [float(x) for x in re.findall(r"(?<![\w.\-])-?\d+(?:\.\d+)?", re.sub(r"\d{4}-\d{2}-\d{2}", " ", re.sub(r"(?<=\d),(?=\d{3})", "", t)))]


def ungrounded(answer: str, rows: list[tuple], question: str) -> list[float]:
    """Numbers in the answer that are in neither the result nor the question (rounding and percentages allowed)."""
    known = [float(v) for r in rows for v in r if isinstance(v, (int, float))] + _nums(question) + [float(len(rows))]
    known += _nums(" ".join(str(v) for r in rows for v in r if isinstance(v, str)))
    known += [100 * k for k in known if 0 <= k <= 1]
    return [n for n in _nums(answer) if not any(abs(n - k) <= max(0.5 if n == int(n) and abs(k) > 20 else 0.051, 0.002 * abs(k)) for k in known)]


def write_sql(question: str, model, con, max_tries: int = 3) -> Result:
    res = Result(question)
    messages = [{"role": "system", "content": WRITE}, {"role": "user", "content": question}]
    for res.tries in range(1, max_tries + 1):
        text = model.chat(messages).get("content") or ""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        if CANNOT in text:
            res.answer = "The data cannot answer that."
            return res
        res.sql = clean(text)
        try:
            res.columns, res.rows = run(con, res.sql)
            return res
        except QueryError as e:
            res.errors.append(str(e))
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": f"That query failed: {e}. Return a corrected query only."}]
    res.answer = "I could not write a working query for that."
    return res


def ask(question: str, model, con=None) -> Result:
    res = write_sql(question, model, con or connect())
    if res.answer:
        return res
    if not res.rows:
        res.answer = "No rows match that question."
        return res
    table = " | ".join(res.columns) + "\n" + "\n".join(" | ".join(map(str, r)) for r in res.rows[:30])
    text = model.chat([{"role": "system", "content": EXPLAIN},
                       {"role": "user", "content": f"Question: {question}\nQuery result:\n{table}"}]).get("content") or ""
    res.answer = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    bad = ungrounded(res.answer, res.rows, question)
    if bad:
        res.warnings.append(f"numbers not in the query result: {bad}")
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Ask the sensor data a question"); ap.add_argument("question"); a = ap.parse_args(argv)
    model = ChatModel.from_env() or ap.error("set LLM_BASE_URL and LLM_MODEL first (see agent/README.md)")
    try:
        r = ask(a.question, model)
    except LLMError as e:
        raise SystemExit(str(e))
    print(r.answer)
    if r.sql:
        print("\nSQL:", r.sql)
    for w in r.warnings:
        print("Check:", w)


if __name__ == "__main__":
    main()
