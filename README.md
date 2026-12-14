# Flight Cancellation Prediction (UW CSS 581 Machine Learning)

Class project for CSS 581 Machine Learning at the University of Washington Bothell, Autumn 2019, with Dr. Dong Si.

Written in December 2019 and uploaded here in December 2026. The commit dates match when each version of the code was saved.

## Goal

Predict whether a U.S. domestic flight will be cancelled, using only information a traveler has at booking time. The idea was a booking site feature that warns you when a flight has a high chance of being cancelled.

## Data

U.S. Bureau of Transportation Statistics "Reporting Carrier On-Time Performance" data (via Kaggle), 2017 and 2018, about 5 million flights. The raw data and trained model pickles are not included in this repo because of size.

- Only about 2% of flights are cancelled, so the non-cancelled class was undersampled to get a balanced set (about 201k flights per class).
- Cut from 56 columns to 19 booking-time features: airline, flight number, date fields, origin and destination airport and state, scheduled departure and arrival times and blocks, distance.
- Dropped columns that leak the answer, such as AirTime (empty for cancelled flights) and actual departure and arrival times.
- Label encoding for high-cardinality categorical columns, and downcast column types to fit the data in memory.
- Also tried PCA (3 components, about 90% explained variance) with 2016 data added. It made every model worse, so the final models use the full feature set.

## Models

Each model was tuned with `GridSearchCV`, scoring on ROC AUC and accuracy. Test set results on the full feature set:

| Model | Test ROC AUC | Test accuracy |
|---|---|---|
| LightGBM (dart) | 0.93 | 0.85 |
| Random forest | 0.91 | 0.84 |
| MLP | 0.84 | 0.76 |
| k-NN (k=10) | 0.81 | 0.73 |
| Decision tree | 0.78 | 0.78 |
| XGBoost | 0.69 | 0.69 |

XGBoost only had its learning rate tuned (default tree depth), which likely explains most of its gap to LightGBM.

## Aggregator

`aggregator()` in `Cancellation_Classification.py` combines the saved models:

1. If LightGBM and random forest agree, use their prediction.
2. If they disagree, take a majority vote of decision tree, MLP and k-NN.

A second version takes a straight majority vote across all five models.

## Files

| File | What it is |
|---|---|
| `Cancellation_Classification.py` | Main script: data loading and balancing, feature analysis, model training and tuning, aggregator |
| `Cancellation_Classification_colab.py` | Version adapted to run on Google Colab |
| `1.py` | Early exploration: chunked CSV loading, sampling, cross-tab plots of each feature against cancellations |
| `3.py` | Side experiment predicting arrival delays of 15+ minutes (`ArrDel15`) on a balanced 700k sample |
| `lbgm.txt` | Output log from the LightGBM, random forest and XGBoost tuning runs |
| `docs/Ahmed Nada Progress Report.docx` | Progress report (draft) with full method and results |

## Stack

Python, pandas, scikit-learn, LightGBM, XGBoost, matplotlib, seaborn
