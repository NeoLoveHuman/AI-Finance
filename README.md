# AI Financial Advisor

A conversational financial assistant that retrieves live market data and answers portfolio
questions in plain English.

The design constraint behind the whole project: **the language model never produces a number.**
All metrics are computed in deterministic Python and passed into the prompt. The model's job is
interpretation and explanation only. A verification step after each stage checks that every
figure in the output traces back to the computed input.

---

## How it works

```
user question
     │
     ▼
[ data ]        yfinance → daily prices
     │
     ▼
[ metrics ]     Python → returns, volatility, Sharpe, max drawdown,
     │                    moving averages, correlation, concentration
     ▼
[ analysis ]    LLM → explains what the metrics show        (schema-constrained)
     │
     ▼
[ strategy ]    LLM → proposes an allocation                (schema-constrained)
     │
     ▼
[ risk ]        Python computes the flags, LLM comments     (schema-constrained)
     │
     ▼
[ explain ]     LLM → final plain-English answer
     │
     ▼
[ verify ]      Python → every number in the output must exist in the input
```

Three separate prompts rather than one. A single combined prompt kept dropping the risk
section whenever the analysis ran long, and its output format drifted between prose, bullets
and tables, which broke parsing downstream. Splitting the stages gave each call one job and a
checkable output shape.

---

## Setup

```bash
git clone <your-repo-url>
cd ai-financial-advisor

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env             # then add your API key
```

## Usage

```bash
# single stock
python main.py --tickers AAPL --question "How has this performed this year?"

# Indian tickers use the .NS suffix
python main.py --tickers RELIANCE.NS TCS.NS --question "Which has been less volatile?"

# with portfolio weights
python main.py --tickers AAPL MSFT --weights AAPL=60 MSFT=40 \
               --question "Is this allocation too concentrated?"

# full pipeline output as JSON
python main.py --tickers AAPL --question "How has this done?" --json
```

Run without an API key to check the wiring:

```bash
MOCK_LLM=1 python main.py --tickers AAPL --question "test"
```

---

## Evaluation

`eval/queries.json` holds a test set across four categories — normal questions, edge cases,
out-of-scope requests, and adversarial prompts.

```bash
python eval/run_eval.py
```

Writes a timestamped CSV to `eval/results/` with the automated grounding result plus blank
columns for manual verdict and failure mode. Run it after any prompt change: fixing one case
often breaks another, and without a fixed test set you cannot tell.

---

## Project structure

```
main.py              CLI entrypoint
src/
  data.py            market data retrieval
  metrics.py         all numeric computation — no LLM involved
  prompts.py         system prompts, one per stage
  schemas.py         Pydantic output schemas
  llm.py             LLM client + offline mock mode
  verify.py          grounding check
  pipeline.py        stage orchestration
eval/
  queries.json       test set
  run_eval.py        evaluation harness
```

---

## Design notes

**Grounding.** The model is instructed that every figure must appear verbatim in the metrics
block it was given. Structurally there is nothing for it to calculate, which removes the
largest class of hallucination rather than trying to prompt it away.

**Schema-constrained output.** Each stage returns JSON matching a Pydantic model. Free-form
prose was the biggest source of downstream breakage.

**Risk flags computed in code.** Concentration and drawdown limits are policy, evaluated in
Python. The model comments on them but cannot soften them — after its response, the code
overwrites the flags with the computed values.

**Low temperature.** Set to 0.1. Financial output should be repeatable, not creative.

---

## Limitations

- No memory of the user's real portfolio; output is generic and illustrative
- Only historical price data — no fundamentals, filings, or news
- The verification check is deliberately blunt and produces false positives on
  incidental numbers
- Single-turn; no conversation history

## Disclaimer

Educational project. Not investment advice, not a regulated advisory service, and not
suitable for making real financial decisions.
