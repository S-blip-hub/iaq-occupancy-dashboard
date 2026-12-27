# Ask the data: an LLM agent that writes safe SQL

Ask a question in plain English. A language model writes the SQL, the database runs it read-only, failed queries go back to the model to be repaired, and every number in the answer is checked against the rows that came back.

```
question ─► model writes SQL ─► guarded, read-only SQLite ─► rows ─► model explains ─► number check
                    ▲                      │ error
                    └──────────────────────┘ at most 3 tries
```

| Safeguard | How |
|---|---|
| Read-only | SQLite's own authorizer refuses everything except SELECT, so a prompt cannot delete or change data |
| No runaway queries | Stopped after 2 seconds; at most 200 rows are read |
| No guessing | The model must say when the data cannot answer; numbers that are not in the result are flagged |

```bash
export LLM_BASE_URL=http://127.0.0.1:11434/v1     # a local Ollama server, or any OpenAI-compatible service
export LLM_MODEL=qwen2.5:7b
export LLM_API_KEY=                               # only for hosted services; never commit a key
python -m agent.ask "Which day had the worst peak CO2?"
python -m agent.evaluate                          # 42 questions with hand-written SQL to compare against
```

The database holds the public hourly and daily summaries in `dashboard/data.js` (55 days), not the raw sensor log.

## Results

36 answerable and 6 unanswerable questions, compared with hand-written SQL. Run on a free Colab T4 GPU with 4-bit models from Ollama:

| Model | Execution accuracy | Queries that ran | Unanswerable questions refused | Answers passing the number check | Median time |
|---|---:|---:|---:|---:|---:|
| Qwen 2.5 7B | 91.7% (33 of 36) | 100% | 5 of 6 | 100% | 1.3 s |
| Llama 3.1 8B | 77.8% (28 of 36) | 100% | 4 of 6 | 97.2% | 1.3 s |

An answer counts as right only when the returned rows match, and a question the model server fails to answer counts as wrong. Both models tried to answer "Who used the room most?", which the data cannot tell. The questions were written for this test, so expect lower scores on questions from real users.
