"""Execution accuracy: does the model's query return the same values as a hand-written one?

    python -m agent.evaluate            # needs LLM_BASE_URL and LLM_MODEL
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
from .ask import ask
from .database import connect, run
from .llm import ChatModel, LLMError

HERE = Path(__file__).parent


def _same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=0.005, abs_tol=0.051)
    return str(a) == str(b)


def matches(gold: list[tuple], got: list[tuple]) -> bool:
    """Same rows in any order; every gold column must be present, extra columns are allowed."""
    if len(gold) != len(got) or not gold:
        return len(gold) == len(got)
    key = lambda c: sorted(c, key=str)
    cols = [key(c) for c in zip(*got)]
    return all(any(all(_same(x, y) for x, y in zip(key(g), c)) for c in cols) for g in zip(*gold))


def evaluate(model, log=print) -> dict:
    con, rows = connect(), []
    for q in json.loads((HERE / "questions.json").read_text(encoding="utf-8")):
        t = time.time()
        try:
            r = ask(q["question"], model, con)
        except LLMError as e:  # no answer counts as a wrong answer
            rows.append({"question": q["question"], "answerable": bool(q["sql"]), "correct": False, "tries": 0, "sql": "", "answer": "",
                         "warnings": [str(e)], "seconds": round(time.time() - t, 2)})
            log("FAIL", q["question"], e); continue
        ok = matches(run(con, q["sql"])[1], r.rows) if q["sql"] else not r.rows
        rows.append({"question": q["question"], "answerable": bool(q["sql"]), "correct": ok, "tries": r.tries, "sql": r.sql,
                     "answer": r.answer, "warnings": r.warnings, "seconds": round(time.time() - t, 2)})
        log("ok  " if ok else "MISS", q["question"])
    yes, no = [r for r in rows if r["answerable"]], [r for r in rows if not r["answerable"]]
    share = lambda rs, f: round(sum(map(f, rs)) / max(len(rs), 1), 3)
    return {"model": model.model, "questions": len(rows), "execution_accuracy": share(yes, lambda r: r["correct"]),
            "ran_without_error": share(yes, lambda r: bool(r["sql"]) and bool(r["answer"]) and "could not" not in r["answer"]),
            "fixed_by_retry": sum(r["correct"] and r["tries"] > 1 for r in yes),
            "refused_when_unanswerable": share(no, lambda r: r["correct"]),
            "answers_passing_number_check": share([r for r in yes if r["sql"]], lambda r: not r["warnings"]),
            "median_seconds": sorted(r["seconds"] for r in rows)[len(rows) // 2] if rows else None, "rows": rows}


if __name__ == "__main__":
    m = ChatModel.from_env() or sys.exit("set LLM_BASE_URL and LLM_MODEL first (see agent/README.md)")
    out = evaluate(m)
    f = HERE / "results"; f.mkdir(exist_ok=True)
    (f / (m.model.replace("/", "_").replace(":", "_") + ".json")).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print({k: v for k, v in out.items() if k != "rows"})
