[![Charan Teja Siliveru • Machine learning, NLP and data analytics. The chart shows age and traffic for 592 bridges.](assets/portfolio.svg)](https://github.com/flame2498/bridge-prediction-system)

I’m **Charan**, an AI and machine learning graduate. I build Python applications and use SQL and Power BI to explore business data. In my ML projects, I compare models by looking at the mistakes each one makes.

## Machine learning

### [Smart Drive · Hard drive failure prediction](https://github.com/flame2498/smart-drive-failure-mlops)

I used over **5 million daily sensor readings** from Backblaze to study which drives might fail within a week. I built a dashboard where you can change sensor readings, inspect individual drives and see how the model rankings change when you prioritize recall or precision.

[Compare four models](https://github.com/flame2498/smart-drive-failure-mlops/blob/main/reports/model_benchmark.json) · [Explore the FastAPI service](https://github.com/flame2498/smart-drive-failure-mlops/blob/main/src/serving/api.py) · [View tests](https://github.com/flame2498/smart-drive-failure-mlops/tree/main/tests)

### [Amazon reviews · Sentiment analysis](https://github.com/flame2498/amazon-reviews-sentiment)

Nearly 78% of the sample was positive. I compared six classifiers using two text representations and chose **TF-IDF with a linear SVM**. It scored **0.629 macro F1** and **82.66% accuracy** on 12,000 reviews. Random forest had higher accuracy, but missed more neutral reviews.

[Read the evaluation notebook](https://github.com/flame2498/amazon-reviews-sentiment/blob/main/Model_Building%20and%20Evaluation.ipynb) · [Explore the Streamlit app](https://github.com/flame2498/amazon-reviews-sentiment/blob/main/app.py)

### [Bridge condition · Classification and monitoring](https://github.com/flame2498/bridge-prediction-system)

The chart above shows a pattern I found in the data. All **101 bridges labelled good** (in mint) were over 50 years old and carried more than 2,000 vehicles a day. A simple rule using age and traffic matched the tuned decision tree’s **0.690 F1** for that class. I added prediction logging and drift checks to track how the model behaves on new inputs.

[See the model metrics](https://github.com/flame2498/bridge-prediction-system/blob/main/metrics.json) · [Explore monitoring](https://github.com/flame2498/bridge-prediction-system/blob/main/src/monitor.py)

## Data analytics

| Project | What I found | Explore |
| --- | --- | --- |
| [Flight delays](https://github.com/flame2498/flight-delay-analytics) · Python | Across 50,000 flight records, the median arrival was five minutes early. Severe delays pulled the average four minutes late. | [Statistical tests](https://github.com/flame2498/flight-delay-analytics/blob/main/reports/Sprint3_Reports.md) |
| [Retail banking](https://github.com/flame2498/retail-bank-sql-analytics) · MySQL | Only 37 of 600 cards were active. I compared card activity by type and customer activity by segment. | [SQL queries](https://github.com/flame2498/retail-bank-sql-analytics/blob/main/sql/01_schema_and_analysis.sql) |
| [E-commerce sales](https://github.com/flame2498/ecommerce-sales-powerbi-analysis) · Power BI | A group of 24 customers accounted for about 45% of revenue from delivered orders. | [Dashboard PDF](https://github.com/flame2498/ecommerce-sales-powerbi-analysis/blob/main/dashboards.pdf) |

[Browse all repositories](https://github.com/flame2498?tab=repositories)
