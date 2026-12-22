[![Charan Teja Siliveru · Machine learning, NLP and analytics. Monthly mean flight delays peaked in February at 9.77 minutes.](assets/portfolio.svg)](https://github.com/flame2498/flight-delay-analytics/blob/main/sprint2.ipynb)

I’m **Charan**, an AI and machine learning graduate. I build Python tools that help people investigate equipment failures, search documents and explore data. I also use SQL to analyze retail banking activity.

## Featured work

### [Smart Drive · Predicting hard drive failures](https://github.com/flame2498/smart-drive-failure-mlops)

How many false alarms come with each correct warning? On 811,585 held-out daily readings, tuning the alert threshold on earlier data cut false alarms from 4,466 to 1,532 (**65.7% fewer**). Recall held at 25.44%. Precision reached only 2.73%, so I kept the new threshold experimental.

**LightGBM · FastAPI · MLflow** &nbsp; [Experiment results](https://github.com/flame2498/smart-drive-failure-mlops/blob/main/reports/threshold_comparison.json) · [Dashboard](https://github.com/flame2498/smart-drive-failure-mlops/blob/main/src/dashboard/app.py) · [Tests](https://github.com/flame2498/smart-drive-failure-mlops/tree/main/tests)

### [Consumer protection · Document assistant](https://github.com/flame2498/flame2498/tree/main/projects/consumer-protection-rag)

Ask about a returns policy, then ask “Who signed it?” The assistant searches the same notice, even if it’s a scanned PDF. The demo runs offline with fictional notices. For retrieval-augmented generation (RAG), you can enable Gemini and add semantic search with MiniLM.

**Python · SQLite FTS5 · OCR · Streamlit** &nbsp; [Try the example](https://github.com/flame2498/flame2498/tree/main/projects/consumer-protection-rag#try-a-conversation) · [Retrieval code](https://github.com/flame2498/flame2498/blob/main/projects/consumer-protection-rag/consumer_search.py)

### [Retail banking · Transaction analytics agent](https://github.com/flame2498/flame2498/tree/main/projects/analytics-agent)

Online led by total completed transaction value, while branches led by average amount. The agent ranks channels and breaks down the result by transaction type. Python calculates each figure from 48 summary rows covering **5,000 transactions**.

**Python · Streamlit · Optional Gemini tool calling** &nbsp; [Agent code](https://github.com/flame2498/flame2498/blob/main/projects/analytics-agent/agent.py) · [Demo data](https://github.com/flame2498/flame2498/blob/main/projects/analytics-agent/summary.csv)

### [Amazon reviews · Sentiment analysis](https://github.com/flame2498/amazon-reviews-sentiment)

A linear SVM identified 33% of neutral reviews, compared with 13% for the most accurate random forest. I selected the SVM for its balance across all three classes. It achieved **0.629 macro F1** and **82.66% accuracy** on 12,000 test reviews.

**TF-IDF · scikit-learn · Streamlit** &nbsp; [Evaluation notebook](https://github.com/flame2498/amazon-reviews-sentiment/blob/main/Model_Building%20and%20Evaluation.ipynb) · [Transformer experiment](https://github.com/flame2498/amazon-reviews-sentiment/blob/main/compare_transformer.py)

## Data analytics

| Project | Finding | Explore |
| --- | --- | --- |
| [Flight delays](https://github.com/flame2498/flight-delay-analytics) · Python | The median arrival was five minutes early, yet the average was four minutes late. The chart above shows the monthly averages. | [Statistical tests](https://github.com/flame2498/flight-delay-analytics/blob/main/reports/Sprint3_Reports.md) |
| [Retail banking](https://github.com/flame2498/retail-bank-sql-analytics) · MySQL | Only 37 of 600 cards were active. I compared activity by card type and investigated differences between customer segments. | [28 queries](https://github.com/flame2498/retail-bank-sql-analytics/blob/main/sql/01_schema_and_analysis.sql) |

[Browse all repositories](https://github.com/flame2498?tab=repositories)
