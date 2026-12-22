# Transaction analytics agent

Which payment channel leads by total amount, and does the answer change when you consider the average instead? This app uses two read-only tools to rank channels and investigate a result. It shows the tool calls and calculates the numbers in Python.

[Agent](agent.py) · [Streamlit app](app.py) · [Demo dataset](summary.csv) · [Tests](test_agent.py) · [Portfolio](https://github.com/flame2498)

## Example results

| Question | First result | Breakdown within that channel |
| --- | --- | --- |
| Which channel had the highest total amount for completed transactions? | Online · $3,455,257.94 across 521 transactions | Interest accounted for $1,192,243.30. |
| Which channel had the highest average completed transaction amount? | Branch · $7,035.95 | Credit had the highest average at $8,364.98. |
| Which channel had the most failed transactions? | Online · 473 | Interest accounted for 135 failed transactions. |

The results come from 5,000 records in the [retail banking project](https://github.com/flame2498/retail-bank-sql-analytics). The demo includes only 48 grouped rows. Amounts are unsigned, so they cannot establish net cash flow. Failed and pending amounts represent attempts.

## Run the demo

Use Python 3.12 on macOS or Linux.

```bash
git clone https://github.com/flame2498/flame2498.git
cd flame2498/projects/analytics-agent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python agent.py "Which channel had the most failed transactions?"
python -m unittest -v
python -m streamlit run app.py
```

Local mode works without a key. It uses rules to interpret common ranking questions. Choose a metric (count, total amount or average amount) and optionally a status (completed, pending or failed).

## How the agent chooses tools

1. **RankChannels** takes the metric and status. Python groups the records by channel, calculates the result and returns a ranking. Averages use the total amount divided by the number of transactions.
2. **InspectChannel** takes a channel from that ranking and groups its records by transaction type. The first result guides the second call.
3. Python renders the final answer using the tool results. **Clarify** handles unsupported requests. The agent accepts at most two actions and validates each one against an allowed schema.

In Gemini mode, a language model chooses the tool arguments and sees the ranking before deciding which channel to inspect. The model receives the question and aggregate ranking. It cannot submit SQL or choose files.

### Enable Gemini

Install `python -m pip install -r requirements-gemini.txt`. Set `GEMINI_API_KEY` and `GEMINI_MODEL` in your local environment, restart the app and enable **Use Gemini for tool selection**. The CLI also accepts `--gemini`. Keep the API key outside source control.

## Reproduce and test

[aggregate.py](aggregate.py) reads the public [transaction CSV](https://github.com/flame2498/retail-bank-sql-analytics/blob/main/data/transactions.csv) and outputs counts and integer cents by channel, status and transaction type. To regenerate the example from a local copy, run `python aggregate.py path/to/transactions.csv`.

The offline tests check totals, weighted averages, unsupported questions and drill-down results. With the optional dependencies installed, they also simulate both model calls and verify rejection of an unexpected tool. No live API key is required to run the tests.
