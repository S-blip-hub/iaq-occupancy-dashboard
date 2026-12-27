"""Ask the room-sensor data in plain English: streamlit run demo/streamlit_app.py

With a language model (LLM_BASE_URL, LLM_MODEL and LLM_API_KEY as environment variables or Streamlit secrets) it turns
any question into SQL. Without one, choose an example question or write the SQL yourself.
"""
import json, os, sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
        if name in st.secrets:
            os.environ.setdefault(name, str(st.secrets[name]))
except FileNotFoundError:
    pass  # no secrets file: the examples still work

from agent.ask import ask
from agent.database import SCHEMA, QueryError, connect, run
from agent.llm import ChatModel, LLMError

EXAMPLES = {q["question"]: q["sql"] for q in json.loads((ROOT / "agent/questions.json").read_text(encoding="utf-8")) if q.get("sql")}

st.set_page_config(page_title="Ask the sensor data", page_icon="📊", layout="centered")
st.title("Ask the sensor data")
st.write("55 days of indoor air readings from one room. Ask in plain English; the answer comes from a read-only SQL query that you can inspect.")


def show(sql: str, columns: list[str], rows: list[tuple]) -> None:
    st.code(sql, language="sql")
    table = pd.DataFrame(rows, columns=columns)
    if table.shape == (1, 1):
        value = table.iat[0, 0]
        st.metric(columns[0], f"{value:,.2f}".rstrip("0").rstrip(".") if isinstance(value, float) else value)
    else:
        st.dataframe(table, hide_index=True, width="stretch")


model = ChatModel.from_env()
names = ["Examples", "Write SQL"]
if model:
    model.timeout = 60
    names.insert(0, "Ask")
tabs = dict(zip(names, st.tabs(names)))

if model:
    with tabs["Ask"]:
        question = st.text_input("Your question", max_chars=300, placeholder="Which day had the worst peak CO2?").strip()
        if question:
            try:
                with st.spinner("Writing the query"):
                    r = ask(question, model, connect())
                st.write(r.answer)
                for w in r.warnings:
                    st.warning(f"Check this answer: {w}")
                if r.columns:
                    show(r.sql, r.columns, r.rows)
            except LLMError:
                st.info("The language model is not answering right now. The other tabs still work.")

with tabs["Examples"]:
    pick = st.selectbox("Question", list(EXAMPLES))
    show(EXAMPLES[pick], *run(connect(), EXAMPLES[pick]))
    st.caption("These are the hand-written queries that the language model is tested against.")

with tabs["Write SQL"]:
    sql = st.text_area("One SELECT query", "SELECT hour, in_co2_ppm FROM hourly ORDER BY in_co2_ppm DESC LIMIT 5", max_chars=1000)
    try:
        show(sql, *run(connect(), sql))
    except QueryError as e:
        st.error(f"The database refused that: {e}")
    with st.expander("Tables and columns"):
        st.text(SCHEMA)

st.caption("On 36 answerable test questions, Qwen 2.5 7B wrote the right query for 33. "
           "[Code and test results](https://github.com/S-blip-hub/iaq-occupancy-dashboard/tree/main/agent)")
