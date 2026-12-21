# Machine Learning Projects

Three small ML projects, each trained on a public dataset with Scikit-learn and deployed as a Streamlit web app.

| Project | Task | Model | Result | Live app |
| --- | --- | --- | --- | --- |
| [Breast Cancer Prediction](./Breast_Cancer_Prediction) | Binary classification | Logistic Regression | 95.6% accuracy | [Open](https://machine-learning-projects-juunphabldu7nv6rhzatqy.streamlit.app/) |
| [Ads vs Sales Prediction](./Ads_vs_Sales_prediction) | Regression | Multiple Linear Regression | R² 0.86 (hold-out), 0.89 (5-fold CV) | [Open](https://machine-learning-projects-8wcu9vepkzqkjjapm8gdgc.streamlit.app/) |
| [Titanic Survival Prediction](./Titanic_Prediction) | Binary classification | Logistic Regression (with scaling) | 79.9% accuracy | [Open](https://machine-learning-projects-kkx3db2ndasus6cuaosx8e.streamlit.app/) |

Free Streamlit apps go to sleep when unused. If you see a "wake up" screen, click the button and wait about 30 seconds.

## What each project covers

- **Data cleaning:** missing-value handling, encoding, feature scaling
- **Feature engineering:** `FamilySize` and `IsAlone` (Titanic)
- **Evaluation:** hold-out test set, cross-validation, and recall where false negatives matter (breast cancer)
- **Deployment:** Streamlit Community Cloud

## Run any project locally

```bash
git clone https://github.com/udayasri-2076/Machine-Learning-Projects.git
cd Machine-Learning-Projects/<project-folder>
pip install -r requirements.txt
streamlit run <app-file>
```

| Folder | App file |
| --- | --- |
| `Breast_Cancer_Prediction` | `breastcancer.py` |
| `Ads_vs_Sales_prediction` | `app.py` |
| `Titanic_Prediction` | `train.py` |

## Tech

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Streamlit

## Author

Udayasri Simma · [GitHub](https://github.com/udayasri-2076)
