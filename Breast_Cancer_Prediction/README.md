# Breast Cancer Prediction

Classifies a breast tumor as **malignant** or **benign** from 30 diagnostic measurements, using Logistic Regression. Deployed as a Streamlit web app.

> Educational project only. Not medical advice.

**Live app:** https://machine-learning-projects-juunphabldu7nv6rhzatqy.streamlit.app/

## Dataset

Breast Cancer Wisconsin (Diagnostic): 569 samples and 30 numeric features such as radius, texture, perimeter and area. 357 tumors are benign and 212 are malignant. The target is encoded as `M = 1` (malignant) and `B = 0` (benign).

## Method

1. Dropped the `id` column and encoded `diagnosis` with `LabelEncoder`.
2. Split the data 80/20 (`random_state=42`).
3. Trained a `LogisticRegression` model.
4. Evaluated on the 20% hold-out set (114 samples).

## Results

| Metric | Score |
| --- | --- |
| Accuracy | **95.6%** (109 of 114 correct) |
| Recall (malignant) | 90.7% (39 of 43 caught) |

Recall is listed separately because missing a malignant tumor is the costlier mistake. Feature scaling is the natural next step to improve it.

## App features

- Choose a random test sample, or enter all 30 values manually with sliders
- Get a Benign / Malignant prediction with a confidence percentage
- Model accuracy shown in the sidebar

## Files

```text
Breast_Cancer_Prediction/
├── breastcancer.py                 # Streamlit app (trains the model on load)
├── breast cancer.csv               # dataset
├── Breast cancer prediction.ipynb  # exploration and model building
├── requirements.txt
└── README.md
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run breastcancer.py
```

## Limitations

- One train-test split on a small dataset (only 43 malignant cases in the test set).
- No feature scaling yet.
- The model retrains whenever the app starts instead of loading a saved model.
