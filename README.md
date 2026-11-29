# Health System Capacity & Strain Predictor

This project explores health-system performance and workforce data, groups health systems into operational archetypes, and builds a supervised model to estimate elective treatment waiting times. A Streamlit app provides interactive prediction and clustering interfaces.

> **Data note:** The performance, workforce, spending, and health-system-region values are synthetic training data. They are not real-world health-system measurements and should not be cited as evidence. See [DATA_DICTIONARY.md](./DATA_DICTIONARY.md) for definitions and caveats.

## Repository contents

| File | Purpose |
| --- | --- |
| `CHALLENGE_BRIEF.docx` | Hackathon challenge brief |
| `DATA_DICTIONARY.md` | Dataset definitions, grain, relationships, and caveats |
| `country.csv` | Country reference attributes |
| `date.csv` | Quarterly dates and pandemic phases |
| `health_system.csv` | Fictional health-system region attributes |
| `fact_health_performance.csv` | Quarterly health-performance measures |
| `workforce.csv` | Annual workforce survey measures |
| `healthcare.ipynb` | Data exploration, feature preparation, model training, and artifact export |
| `app.py` | Streamlit user interface |
| `kmeans_health_clusters.pkl` | Saved scaler and K-Means clustering pipeline |
| `best_model_supervised.pkl` | Saved supervised prediction pipeline |

## Work completed

### 1. Loaded and explored the source data

The notebook loads the five CSV tables and reviews their shapes, sample rows, and key distributions. Exploratory charts cover country population by WHO region, healthcare model, and income group; pandemic phases; performance measures; region population and hospital counts; and workforce measures.

### 2. Joined and checked the data

The notebook builds a performance dataset by joining:

1. Quarterly performance to health-system regions using `system_id` and `country_id`.
2. Country attributes using `country_id`.
3. Calendar and pandemic attributes using `date_id`.
4. Annual workforce measures using `system_id`, `country_id`, and year.

The notebook records a combined dataset of 5,936 rows and 44 columns, with no missing values or duplicate rows found in its checks.

### 3. Prepared features and examined distributions

The notebook reviews summary statistics, pandemic-phase averages, elective waiting-time distribution, a numeric correlation matrix, and numeric-column boxplots. Outliers were observed in multiple columns; the notebook does not show a subsequent outlier-removal step.

Categorical fields (including WHO region, income group, healthcare model, pandemic phase, and area type) are mapped to integer codes. Boolean columns are converted to integers for modeling.

### 4. Trained the clustering model

Health-system records are averaged by system, then the notebook selects 13 performance and workforce measures. It standardizes these features, compares candidate cluster counts from 2 through 6 using silhouette scores and inertia, and proceeds with three K-Means clusters. A PCA projection is used to visualize the clusters.

The fitted scaler and K-Means estimator are saved as `kmeans_health_clusters.pkl`. In the app, users enter values for the same 13 measures to receive a cluster assignment.

### 5. Trained the waiting-time model

The supervised target is `elective_wait_weeks`. The notebook compares Ridge Regression, Random Forest, and Gradient Boosting in pipelines, using grouped cross-validation on the training split. The saved notebook output selects Gradient Boosting (R² 0.7811, RMSE 2.19 weeks, MAE 1.59 weeks). These are results on the synthetic dataset, not real-world performance.

The best pipeline is saved as `best_model_supervised.pkl`.

### 6. Built the interactive app

`app.py` provides two tabs:

- **Predict Elective Wait Time:** enter capacity, workforce, health, demographic, and categorical scenario values to request an estimate.
- **Classify System Archetype:** enter 13 operational measures to request a K-Means cluster assignment.

The Streamlit import uses the `st` alias, which is used by the app throughout.

## Run the project

Use the `py` launcher from the repository root so relative CSV and model paths resolve correctly.

### Install dependencies

Install the libraries used by the notebook and app into the Python environment you intend to use:

```powershell
py -m pip install pandas numpy matplotlib seaborn scikit-learn joblib streamlit
```

The saved scikit-learn models are version-sensitive. Use the scikit-learn version compatible with the environment that created the `.pkl` files; installing a different version may prevent model loading.

### Run the notebook

Open `healthcare.ipynb` in Jupyter or VS Code and run its cells from top to bottom. Running the training and export cells recreates both model files in the repository root.

### Run the app

```powershell
py -m streamlit run app.py

Check the scikit-learn version used to train the model and use a compatible version to load it, or retrain and export the models in the app's Python environment.
```
