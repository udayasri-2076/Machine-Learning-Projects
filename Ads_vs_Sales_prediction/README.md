# Ads vs Sales Prediction

Predicts product sales from advertising spend on TV, Radio and Newspaper using Multiple Linear Regression. Deployed as a Streamlit web app.

**Live app:** https://machine-learning-projects-8wcu9vepkzqkjjapm8gdgc.streamlit.app/

## Dataset

The classic Advertising dataset: 200 markets with `TV`, `Radio` and `Newspaper` budgets and the resulting `Sales`.

## Method

1. Dropped the index column.
2. Features: `TV`, `Radio`, `Newspaper`. Target: `Sales`.
3. Split the data 70/30 (`random_state=50`).
4. Trained a `LinearRegression` model and evaluated it with R².

## Results

| Metric | Score |
| --- | --- |
| R² on the 30% hold-out set | **≈ 0.86** |

Fitted on all 200 rows, the coefficients are Radio 0.189, TV 0.046 and Newspaper about 0. In this dataset, Newspaper spend adds almost nothing once TV and Radio are included. This shows correlation in this dataset, not proven cause and effect.

## App features

- Enter TV, Radio and Newspaper budgets in the sidebar
- Click **Predict Sales** to see the expected sales instantly

## Files

```text
Ads_vs_Sales_prediction/
├── app.py                          # Streamlit app (trains the model on load)
├── Advertising.csv                 # dataset
├── Ads vs Sales Prediction.ipynb   # exploration and experiments
├── requirements.txt
└── README.md
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- Assumes each channel adds to sales independently, with no interaction between channels.
- 200 rows from a standard teaching dataset, not real company data.
