# Titanic Survival Prediction

Predicts whether a Titanic passenger would have survived, using passenger details such as class, sex, age, fare and family size. Built with Logistic Regression and deployed as a Streamlit web app.

**Live app:** https://machine-learning-projects-kkx3db2ndasus6cuaosx8e.streamlit.app/

## Dataset

Kaggle Titanic training set: 891 passengers. Target: `Survived` (1 = survived, 0 = did not survive).

## Method

1. **Missing values:** filled `Age` with the median and `Embarked` with the mode. Dropped `Cabin`, which is mostly empty.
2. **Feature engineering:**
   - `FamilySize = SibSp + Parch + 1`
   - `IsAlone = 1` when `FamilySize == 1`
3. **Encoding:** mapped `Sex` and `Embarked` to numbers. Dropped `Name`, `Ticket` and `PassengerId`.
4. **Model:** 80/20 train-test split (`random_state=42`), `StandardScaler`, then `LogisticRegression`.

## Results

| Metric | Score |
| --- | --- |
| Accuracy on the 20% hold-out set (179 passengers) | **≈ 80%** |

## App features

- Enter passenger class, sex, age, siblings/spouse count, parents/children count, fare and port of embarkation
- Click **Predict** to see whether the passenger would have survived

## Files

```text
Titanic_Prediction/
├── train.py           # Streamlit app (trains the model on load)
├── train.csv          # Kaggle Titanic training data
├── requirements.txt
└── README.md
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run train.py
```

## Limitations

- One train-test split, so accuracy could move a few points with a different split.
- A basic Logistic Regression baseline with no tuning or comparison against other models.
