# Credit Card Fraud Detection & Risk Monitoring

A machine learning project that scores credit card transactions for fraud risk,
chooses the alert threshold using a business cost, and shows the results in a
Streamlit monitoring app.

## Problem

A bank must catch fraudulent transactions without blocking genuine customers.
Fraud is very rare, so a model can look accurate while catching nothing: in
this dataset, a model that always answers "genuine" is 99.83% accurate.

## Dataset

Credit Card Fraud Detection (Kaggle, from the ULB Machine Learning Group).

- 284,807 transactions made over two days by European cardholders
- Columns: `Time` (seconds since the first transaction), `Amount`,
  `V1` to `V28` (anonymised PCA features) and `Class` (1 = fraud)
- After removing duplicates: **283,726 transactions, 473 frauds (0.167%)**

## Data cleaning

| Check | Result | Action |
|---|---|---|
| Missing values | None | Nothing to fill |
| Data types | All numeric | No conversion needed |
| Duplicate rows | 1,081 (1,062 genuine, 19 fraud) | **Removed before splitting**, so the same transaction cannot be in both train and test |
| Zero-amount transactions | 1,825 | Kept, because nothing shows they are errors |
| Amount skew | Skewness 17 | Kept. Large amounts can be real fraud, and tree models are not sensitive to skew |

In an earlier run that kept the duplicates, the Random Forest PR-AUC was 0.860.
After removing them it was 0.796, so the duplicates had inflated the score.

## Exploratory analysis

![Amount](eda_amount.png)
![Time](eda_time.png)
![Features](eda_features.png)

- **Imbalance:** only 0.17% of transactions are fraud.
- **Amount:** very skewed, with most transactions small and a long tail up to
  25,691. About half of the frauds (238 of 473) are under 10.
- **Time:** genuine traffic follows a clear day and night rhythm, with two
  quiet overnight periods. Fraud is spread more evenly, so it makes up a
  larger share of night traffic. The pattern suggests the data starts near
  midnight, but the dataset does not say so.
- **Features:** V17, V14, V12 and V10 have the strongest correlation with
  fraud (0.33, 0.30, 0.26 and 0.22). For frauds they are clearly lower than
  for genuine transactions. They are anonymised, so they have no business
  meaning.

### SQL analysis (SQLite)

| Amount band | Transactions | Frauds | Fraud rate |
|---|---|---|---|
| under 10 | 96,873 | 238 | 0.25% |
| 10 to 100 | 129,577 | 110 | 0.09% |
| 100 to 500 | 47,817 | 91 | 0.19% |
| 500 and above | 9,459 | 34 | 0.36% |

Fraud is most common in very small and very large transactions. By hour block
(hours since the first transaction, modulo 24), block 2 has a 1.45% fraud
rate, about nine times the average.

## Approach

1. **Split:** 80% train and 20% test (226,980 / 56,746), stratified so both
   keep the same fraud share. The test set has 95 frauds.
2. **Scaling:** `Time` and `Amount` were standardised. The scaler learned from
   the training data only. `V1` to `V28` are already scaled.
3. **Models:** Logistic Regression (baseline) and Random Forest, both with
   class weights to handle the imbalance.
4. **Metrics:** precision, recall and PR-AUC. Accuracy is not used, because it
   is misleading here.
5. **Threshold:** chosen by minimising a business cost.
6. **App:** a Streamlit app that scores transactions and shows the trade-off.

## Results

Test set: 56,746 transactions, 95 frauds, threshold 0.5.

| | Logistic Regression | Random Forest |
|---|---|---|
| Frauds caught (of 95) | 83 | 68 |
| Genuine transactions flagged | 1,393 | 2 |
| Precision (fraud) | 0.056 | 0.971 |
| Recall (fraud) | 0.874 | 0.716 |
| ROC-AUC | 0.966 | 0.925 |
| **PR-AUC** | 0.672 | **0.796** |

![Precision-Recall curve](pr_curve.png)

- Logistic Regression catches more fraud, but about 94% of its alerts are
  false alarms (1,476 flagged to find 83 frauds), which would block real
  customers.
- Random Forest has much higher precision and PR-AUC, so it is the chosen model.
- Logistic Regression has the higher ROC-AUC even though it is the worse model
  in practice. ROC-AUC looks good when there are many genuine transactions, so
  PR-AUC is the better measure for this problem.
- The most important features of the Random Forest are V14, V10, V4, V12 and V17.

### Choosing the threshold with a business cost

A missed fraud costs the transaction amount. A false alarm costs a fixed 5
(an assumption for review effort and customer annoyance).

| Strategy (test set) | Cost |
|---|---|
| No model | 14,766 |
| Logistic Regression, threshold 0.5 | 9,564 |
| Random Forest, threshold 0.5 | 5,884 |
| **Random Forest, threshold 0.15** | **3,822** |

At threshold 0.15 the model catches 76 of 95 frauds (recall 0.80) with 7 false
alarms (precision 0.92). That is about 74% lower cost than having no model.
Any threshold between 0.10 and 0.20 gives almost the same cost, so the choice
is not sensitive within that range.

## Streamlit app

- Scores a sample file or an uploaded CSV with a risk score and a level
  (High, Medium, Low)
- Threshold slider, with frauds caught, missed and false alarms when the file
  has true labels
- List of the highest-risk transactions and a download of all scores
- Chart of cost against threshold

The sample file holds every fraud from the test set and 300 genuine
transactions, so false alarms in the app look smaller than on the full test set.

<!-- Add your own screenshots to the screenshots/ folder and keep these lines -->
![App overview](screenshots/app_overview.png)
![Transactions to review](screenshots/app_review.png)

## Limitations

- The test set has only 95 frauds, so each fraud changes recall by about one
  point. Results are noisy.
- The threshold of 0.15 was chosen on the same test set that reports the cost,
  so the cost saving is optimistic. A separate validation set would be better.
  The cost is also driven by a few large frauds, which is why it jumps between
  thresholds 0.25 and 0.30.
- The false alarm cost of 5 is an assumption.
- The split is random, not by time. A real system is tested on later
  transactions, and fraud patterns change over time.
- The data comes from two days in 2013 and the features are anonymised, so the
  app scores rows in the dataset format only. It is a demo, not a production
  system.

## Future improvements

- Choose the threshold on a validation set
- Split by time instead of randomly
- Try gradient boosting (XGBoost / LightGBM) and class balancing methods
- Add an anomaly detection model (Isolation Forest) for unlabelled fraud
- Log-transform `Amount` for Logistic Regression

## Project structure

```text
credit-card-fraud-detection/
├── Credit_Card_Fraud_Detection.ipynb   EDA, cleaning, models, SQL, threshold
├── app.py                              Streamlit app
├── fraud_model.joblib                  Trained Random Forest
├── scaler.joblib                       Fitted scaler
├── model_info.json                     Threshold and metrics used by the app
├── threshold_table.csv                 Cost for each threshold
├── sample_transactions.csv             Demo file for the app
├── fraud_risk_scores.csv               Risk scores for the test set
├── eda_*.png, pr_curve.png             Charts
├── screenshots/
├── requirements.txt
└── README.md
```

## How to run

1. Clone the repository and open the folder.
2. Install the libraries:

```bash
pip install -r requirements.txt
```

3. Start the app:

```bash
streamlit run app.py
```

To retrain, download `creditcard.csv` from Kaggle, put it in a `data/` folder
and run the notebook. The dataset is not included because of its size.

## Tools

Python, Pandas, NumPy, scikit-learn, SQLite, Matplotlib, Streamlit, joblib

## Author

Sagar Bhawal — [GitHub](https://github.com/Sagar-Bhawal) |
[LinkedIn](https://www.linkedin.com/in/sagar-bhawal-957638245/)
