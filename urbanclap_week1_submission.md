# UrbanClap (Urban Company): Week 1, Research and Architecture Design

## 1. The brief in my own words

The only brief text used here is the list of acceptance criteria.

| Point | From the brief |
|---|---|
| Urban Company needs a forecast of bookings for the next 7 days. | "7-day forecast per city+service" |
| Each city and service combination needs its own forecast. I assume operations teams will use it to plan staffing. | "per city+service" |
| Success means an average percentage error of 12% or less on unseen data. | "MAPE ≤12% on 4-week hold-out" |
| The forecast must be available to other systems and stay up to date. | "Flask API"; "weekly retraining cron works" |
| Others must be able to understand it and notice when it gets worse. | "documented in README"; "simple drift alert" |

## 2. Acceptance criteria plan

| Criterion | Week | Evidence | Open risk |
|---|---|---|---|
| MAPE ≤12% on 4-week hold-out | 3–6 | Backtest report against a baseline | **Flag:** not known to be achievable until the data is checked |
| Flask API returns 7-day forecast per city+service | 7–8 | Sample request and response, API tests | Handling of new city+service pairs |
| Weekly retraining cron works | 9 | Cron entry and run logs | **Flag:** hosting and source of new data undecided |
| Pipeline documented in README | 1, updated to 12 | README that runs from a clean clone | None major |
| Monitored via a simple drift alert | 10 | Test that triggers the alert | **Flag:** alert channel and threshold to be agreed |

## 3. Data inventory: aiml_urbanclap_bookings.csv

**Not yet inspected in this document.** Run `python inspect_data.py` (section 7) and record the results here.

| Item | Finding |
|---|---|
| Rows, columns, date range | |
| Number of cities and services | |
| Missing values and duplicate rows | |
| Missing dates and zero-booking days | |

Intended use: model training, the 4-week hold-out, API forecasts, retraining and drift checks. README documentation will describe its columns.

## 4. Research review

| Work | Main idea | What I take from it |
|---|---|---|
| Hochreiter and Schmidhuber (1997), *Long Short-Term Memory*, Neural Computation 9(8) | Gated memory cells learn long-range patterns | Use an LSTM to learn weekly patterns |
| Salinas et al., *DeepAR*, arXiv:1704.04110 | One recurrent model trained across many related series, with probabilistic output | Train one shared model for all city+service pairs |
| Oreshkin et al., *N-BEATS*, arXiv:1905.10437 | Deep fully connected blocks forecast without recurrence | A later comparison if the LSTM misses the target |

## 5. Model architecture

Assumes daily booking counts.

- **Input:** previous 28 days of bookings (log-scaled), day of week, city and service embeddings
- **Model:** 2-layer LSTM, 64 hidden units, dropout 0.2
- **Output:** 7 values, one for each of the next 7 days
- **Baseline:** seasonal naive (same weekday last week)
- **Flow:** CSV → validation → features → train → evaluate → saved model → Flask API → drift check

## 6. Evaluation

- **Split:** by time. The last 4 weeks are the hold-out, the 4 weeks before are validation, the rest is training.
- **Backtest:** four 7-day forecasts across the hold-out.
- **Metrics:** MAPE (target ≤12%), MAE and RMSE. MAPE is undefined for zero bookings, so zero days are excluded from it, counted, and also covered by WAPE.
- **Drift alert (proposed):** alert when the latest week's MAPE is above 12%.

## 7. Repository

### README.md

    # Urban Company demand forecasting
    7-day booking forecasts per city and service.

    ## Setup
    pip install pandas
    ## Data
    Place aiml_urbanclap_bookings.csv in data/
    ## Run
    python inspect_data.py
    ## Status
    Week 1: design and data checks. Model, API, cron and alert not yet built.

### Layout

    data/   inspect_data.py   src/{features,train,evaluate,drift}.py   api/app.py   README.md

### inspect_data.py (pipeline skeleton)

```python
import pandas as pd

df = pd.read_csv("data/aiml_urbanclap_bookings.csv")
print(df.shape)
print(df.dtypes)
print(df.head())
print("Missing values:\n", df.isna().sum())
print("Duplicate rows:", df.duplicated().sum())

# Next: confirm the date, city, service and bookings column names,
# then check date gaps and make the time-based split.
```
