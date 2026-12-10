# California Housing Price Prediction

My first machine learning project, built as a learning exercise with
AI assistance. It predicts the median house value for districts in
California from census-style features.

## Dataset

- Source: `sklearn.datasets.fetch_california_housing` (20,640 districts)
- Target: `MedHouseVal` — median house value, in units of $100,000
- Features: median income, house age, average rooms, average bedrooms,
  population, average occupancy, latitude, longitude
- The dataset has no missing values; I checked this in the script
  (`df.isna().sum()`) and still use a median imputer in the pipelines
  so the code is robust if the data changes.

## What I did

1. Loaded the dataset with scikit-learn.
2. Added three simple ratio features from the existing columns:
   - `rooms_per_household` = AveRooms / AveOccup
   - `bedrooms_per_room` = AveBedrms / AveRooms
   - `population_per_household` = Population / AveOccup
3. Split the data 80% train / 20% test (`random_state=42`).
4. Trained two models on the same split and compared them on the
   held-out test set:
   - **Linear Regression** — with median imputation and standardisation
     (scaling matters for this model).
   - **Random Forest Regressor** — 100 trees, `random_state=42`
     (no scaling needed for a tree model).

## Results (test set, 4,128 districts)

| Model | RMSE | R² |
| --- | --- | --- |
| Linear Regression | 0.6738 | 0.6535 |
| Random Forest | 0.5050 | 0.8054 |

RMSE is in the same units as the target ($100,000), so the Random
Forest is off by about $50,500 on average, versus about $67,400 for
Linear Regression. The Random Forest clearly fits this data better,
which makes sense: house prices do not depend linearly on these
features (for example, location and income interact).

These numbers are from a real run of `main.py` (see `results.csv`).

## How to reproduce

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The dataset is downloaded automatically by scikit-learn on the
first run. Results are printed to the console and saved to
`results.csv`.

## Files

- `main.py` — the full pipeline: load, clean, add features, split,
  train, evaluate
- `requirements.txt` — scikit-learn, pandas, numpy
- `results.csv` — RMSE and R² from the run above

## What I learned

- How to do a train/test split and why you evaluate on data the
  model has not seen.
- Why feature scaling matters for Linear Regression but not for
  Random Forest.
- How to compare models honestly with the same test set and the
  same metrics, instead of picking the number that looks best.
