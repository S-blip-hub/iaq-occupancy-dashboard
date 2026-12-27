import json
import pytest
from agent.ask import ask, ungrounded
from agent.database import QueryError, connect, run
from agent.evaluate import HERE, evaluate, matches


class Scripted:
    """Stands in for the language model, so tests need no network and no key."""
    model = "scripted"

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, tools=None):
        self.seen.append(list(messages))
        return {"role": "assistant", "content": self.replies.pop(0)}


def test_database_matches_the_dashboard():
    con = connect()
    assert run(con, "SELECT COUNT(*) FROM daily")[1] == [(55,)]
    assert run(con, "SELECT MAX(in_co2_max) FROM daily")[1] == [(1496.0,)]


@pytest.mark.parametrize("sql", ["DROP TABLE daily", "DELETE FROM daily", "SELECT 1; DELETE FROM daily", "PRAGMA table_info(daily)",
                                 "ATTACH DATABASE 'x.db' AS x", "WITH x AS (SELECT 1) DELETE FROM daily", "SELECT nope FROM daily"])
def test_unsafe_or_broken_sql_is_refused(sql):
    con = connect()
    with pytest.raises(QueryError):
        run(con, sql)
    assert run(con, "SELECT COUNT(*) FROM daily")[1] == [(55,)]


def test_runaway_query_is_stopped():
    with pytest.raises(QueryError):
        run(connect(), "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) SELECT COUNT(*) FROM n", seconds=0.3)


def test_agent_repairs_a_failed_query():
    m = Scripted("SELECT day FROM daily", "```sql\nSELECT MAX(in_co2_max) FROM daily;\n```", "The peak was 1,496 ppm.")
    r = ask("What was the highest indoor CO2?", m)
    assert r.tries == 2 and "no such column" in r.errors[0]
    assert r.rows == [(1496.0,)] and r.warnings == []
    assert "no such column" in m.seen[1][-1]["content"]


def test_invented_number_is_flagged():
    assert ungrounded("The peak was 1,496 ppm.", [(1496.0,)], "") == []
    assert ungrounded("The peak was 1,900 ppm.", [(1496.0,)], "") == [1900.0]
    assert ungrounded("The room was in use 25% of the time.", [(0.25,)], "") == []


def test_question_set_is_valid_and_perfect_model_scores_full_marks():
    con = connect(); qs = json.loads((HERE / "questions.json").read_text())
    assert all(run(con, q["sql"])[1] for q in qs if q["sql"])

    class Gold:
        model = "gold"
        def chat(self, messages, tools=None):
            u = messages[-1]["content"]
            if u.startswith("Question:"):
                return {"content": "Done."}
            return {"content": next(q["sql"] or "CANNOT_ANSWER" for q in qs if q["question"] == u)}
    out = evaluate(Gold(), log=lambda *a: None)
    assert out["execution_accuracy"] == 1 and out["refused_when_unanswerable"] == 1


def test_matching_ignores_row_order_and_extra_columns():
    assert matches([("a",), ("b",)], [("b", 2), ("a", 1)])
    assert not matches([("a",)], [("b",)])
