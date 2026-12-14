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
| `docs/Ahmed Nada Progress Report.docx` | Original progress report (Word), also included in full below |

## Stack

Python, pandas, scikit-learn, LightGBM, XGBoost, matplotlib, seaborn

---

# Project Report (December 2019)

**Flights schedule classification using U.S. Bureau of Transportation statistics datasets**

Ahmed Nada, Dong Si
Computing and Software Systems Department, University of Washington Bothell

*Converted from the original progress report in [`docs/`](docs/). Template placeholders and notes to myself were removed, and the two diagrams were redrawn because the originals were Word shapes.*

## Abstract

The Bureau of Transportation Statistics, as part of the United States Department of Transportation, compiles, analyzes, and makes accessible information on the nation's transportation systems. This paper analyzes the "Reporting Carrier On-Time Performance" dataset. The dataset and its features are analyzed to predict flight status regarding delays or cancellation using various classification algorithms like eXtreme Gradient Boosting (XGB), Multi-layer Perceptron (MLP), Light Gradient Boosting Model (LGBM), Random Forest Classifier (RFC), Decision Tree Classifier (DTC) and k-Nearest Neighbors (kNN). The paper starts by describing the techniques used for data preprocessing. The data is then exposed to various classifiers and their results are passed to an aggregator that gets the output from various models and then applies majority voting to get the best result.

Since the dataset is huge, preprocessing of data was an essential part where dataset features were reduced while preserving the information content, maintaining accurate classification predictions and keeping low processing times.

The results show that some algorithms do converge fast and provide accurate results, and that the aggregator can enhance the results by giving them a slight boost in accuracy.

**Keywords:** Flights, Flight Status, Flight Cancellation, Flight Delays, Feature Selection, Classification, Logistic Regression, Gaussian NB, XGB, MLP, LGBM, RFC, DTC, kNN

## 1 Introduction

Reporting carriers are required to (or voluntarily) report on-time data for flights they operate: on-time arrival and departure data for non-stop domestic flights by month and year, by carrier and by origin and destination airport. This includes scheduled and actual departure and arrival times, canceled and diverted flights, taxi-out and taxi-in times, causes of delay and cancellation, airtime, and non-stop distance.

Data was first reported in 1987 and is updated monthly. On-time data has more than 190 million records.

The main target of this paper is to demonstrate how we used the on-time data reported by airline carriers to predict the chances of a flight getting either delayed or cancelled. An accurate classification model could later be used to add a feature that predicts the chances of a flight getting delayed or cancelled at the time of booking.

**Figure 1: Flow chart of dataset processing**

```mermaid
flowchart LR
    A[BTS On-Time Performance CSVs<br/>2017-2018, 56 features] --> B[Drop redundant and<br/>post-flight columns<br/>19 features + label]
    B --> C[Undersample non-cancelled<br/>to balance classes]
    C --> D[Downcast types +<br/>label encoding]
    D --> E{PCA?}
    E -->|No| F[Full 19 features]
    E -->|Yes, 3 components<br/>+ 2016 data| G[Reduced dataset]
    F --> H[GridSearchCV per model<br/>LGBM, RF, XGB, DT, MLP, kNN]
    G --> H
    H --> I[Aggregator]
    I --> J[Cancelled / Not cancelled]
```

In the next section we discuss the methods of preprocessing and the traditional algorithms used. Section 3 shows the results obtained from the various methods. Section 4 offers a discussion on these results and finally what future work is still needed.

## 2 Methods of Preprocessing

### 2.1 Preprocessing

The Bureau of Transportation Statistics "Reporting Carrier On-Time Performance" dataset had 56 different features. The main focus of this paper is to simulate a classification engine to be used on flight booking websites to give customers a prediction of whether a flight is going to be cancelled or delayed. Therefore, the features used were the ones a user knows while booking a flight (for example: flight day, airline, month, year, flight time, duration, origin airport, destination airport, distance).

For these reasons, and because the dataset had a lot of redundant info, 36 features were eliminated and only 20 were considered. For example, Carrier and UniqueCarrier are just identifications referring to the AirlineID. AirTime was also dropped because it is "NaN" when a flight is cancelled, which if kept would always mark that sample as a cancelled flight.

The project uses flight information from 2017 and 2018, almost 5 million flights in total. The classes were highly imbalanced: non-cancelled flights were close to 98% of the sampled flights and only 2% were cancelled. This shows how well the national flight system performs, but it is not a good fit for machine learning algorithms. To resolve a highly imbalanced dataset, one can over-sample the underrepresented class using data replication or the more sophisticated Synthetic Minority Oversampling Technique (SMOTE). The other approach is under-sampling, which means randomly selecting fewer samples of the over-represented class until the desired percentage is achieved.

The problem with traditional over-sampling is that an algorithm trained on the dataset can overfit and lead to inaccurate predictions on test data. SMOTE is also not very practical with high dimensional data like this dataset and might end up adding noisy samples that hurt accuracy. The problem with under-sampling is data loss, since it intentionally removes samples.

We decided to go with under-sampling to avoid overfitting, while recovering the lost data by using k-fold cross validation, tuning the algorithms' hyperparameters, and using an aggregator to get better accuracy. The two classes in the train and test sets were equally balanced. The dataset had about 201,162 cancelled flights, so the non-cancelled flights were under-sampled to 201,000.

```
Cancellation counts
1    201162
0    201000
Percentage of no-cancellation: 49.98
Percentage of cancellation:    50.02
```

After balancing the dataset, and to reduce the memory needed to run the algorithms, the columns were downcast to use fewer bytes without losing any data. Categorical columns represented by strings were label encoded and converted to integers, saving more memory. Label encoding was used instead of the usually preferred one-hot encoding because the features that needed encoding had high cardinality. For example, OriginCityName had almost 357 unique values, which would mean 357 new columns.

The final 20 columns were Year, Quarter, Month, DayofMonth, DayOfWeek, AirlineID, FlightNum, OriginAirportID, Origin, OriginState, DestAirportID, Dest, DestState, CRSDepTime, DepTimeBlk, CRSArrTime, ArrTimeBlk, Cancelled, Distance and DistanceGroup. The binary class feature "Cancelled" is separated from the rest to form the label, leaving 19 features.

Plotting the cross tabulation of each feature against cancellations showed that OriginAirportID, DestAirportID, Airline, Month, DayOfMonth, OriginState and DestState had the most influence on the Cancelled label.

![Cross tabulation of OriginAirportID vs Cancellations](docs/images/origin_airport_vs_cancellations.png)

*Figure 2: Cross tabulation of OriginAirportID vs Cancellations*

![Cross tabulation of DestAirportID vs Cancellations](docs/images/dest_airport_vs_cancellations.png)

*Figure 3: Cross tabulation of DestAirportID vs Cancellations*

After evaluating the cross tabulation results, we decided to do further dimensionality reduction. This can be done with feature selection (exhaustive or random search), which keeps a subset of the existing features, or feature extraction, which creates a new dataset with reduced dimensions (Principal Component Analysis). Since we planned to use several ML algorithms, feature selection was not recommended, as no single feature subset is optimal for all of them. Therefore PCA was used.

PCA speeds up the convergence of the learning algorithms while preserving most of the information. The explained variance ratios show that with only three components, the dataset still keeps about 90% of its information.

```
PCA Explained Variance Ratio [0.39451925 0.25619468 0.24527388]
```

After applying PCA, more samples were added by including flight information from 2016, to compensate for the information lost to feature extraction.

```
Cancellation counts
1    267023
0    267000
Percentage of no cancellation: 49.9978
Percentage of cancellation:    50.0022
```

## 3 Data Processing

This paper compares the performance of various ML algorithms for binary classification of U.S. domestic flight cancellations and delays using the "Reporting Carrier On-Time Performance" dataset. The algorithms used were:

1. Light Gradient Boosting Model
2. Random Forest Classifier
3. Extreme Gradient Boosting Classifier
4. Decision Tree Classifier
5. Multi-Layer Perceptron (MLP)
6. K Nearest Neighbors (k-NN)

| Dataset | Class 0 (no cancellation) | Class 1 (cancellation) | CV folds |
|---|---|---|---|
| Without PCA | 201,000 | 201,162 | 3 |
| With PCA | 267,000 | 267,023 | 10 |

Each algorithm was trained and validated over a small range of hyperparameters. Defaults and hyperparameters were the same for the runs with and without PCA. The algorithms were optimized with two scoring metrics, "accuracy" and "roc_auc". F1 score was not used for validation since the dataset was balanced.

After getting results with and without PCA, we decided which models would feed an aggregator to improve on each model's individual results.

**Figure 4: Aggregator approach for predicted classifications**

```mermaid
flowchart LR
    X[Flight sample] --> LGBM & RF & DT & MLP & KNN[k-NN]
    LGBM --> Q{LGBM and RF agree?}
    RF --> Q
    Q -->|Yes| OUT1[Use RF / LGBM prediction]
    Q -->|No| V[Majority vote:<br/>DT, MLP, k-NN]
    DT --> V
    MLP --> V
    KNN --> V
    V --> OUT2[Final prediction]
```

### 3.1 Classification Methods Used for Cancellation Prediction

#### 3.1.1 Light Gradient Boosting Model (LGBM)

LGBM used `boosting_type='dart'`, `learning_rate=0.5` and these hyperparameters:

```
num_leaves = [500, 650, 800]
max_depth  = [15, 20, 30]
max_bin    = [20, 50, 200]
```

**Complete dataset (19 features), no PCA:**

```
LGBM ROC_AUC Scoring Best: 0.920222 using {'max_bin': 50, 'max_depth': 15, 'num_leaves': 800}
RoC_AUC of LGBM classifier on training set: 0.99043
RoC_AUC of LGBM classifier on test set: 0.92791
LGBM Accuracy Scoring Best: 0.841649 using {'max_bin': 50, 'max_depth': 15, 'num_leaves': 800}
Accuracy of LGBM classifier on training set: 0.95040
Accuracy of LGBM classifier on test set: 0.85062

Confusion Matrix:
[[34244  5892]
 [ 6123 34174]]

              precision    recall  f1-score   support
           0       0.85      0.85      0.85     40136
           1       0.85      0.85      0.85     40297
    accuracy                           0.85     80433
   macro avg       0.85      0.85      0.85     80433
weighted avg       0.85      0.85      0.85     80433
```

**PCA (3 components), more samples, CV=10:**

```
LGBM ROC_AUC Scoring Best: 0.692001 using {'learning_rate': 0.5, 'max_bin': 200, 'max_depth': 20, 'num_leaves': 800}
RoC_AUC of LGBM classifier on training set: 0.78778
RoC_AUC of LGBM classifier on test set: 0.69473
LGBM Accuracy Scoring Best: 0.638721 using {'learning_rate': 0.5, 'max_bin': 200, 'max_depth': 20, 'num_leaves': 800}
Accuracy of LGBM classifier on training set: 0.71253
Accuracy of LGBM classifier on test set: 0.64120

Confusion Matrix:
[[34242 19288]
 [19034 34241]]

              precision    recall  f1-score   support
           0       0.64      0.64      0.64     53530
           1       0.64      0.64      0.64     53275
    accuracy                           0.64    106805
   macro avg       0.64      0.64      0.64    106805
weighted avg       0.64      0.64      0.64    106805
```

#### 3.1.2 Random Forest Classifier (RFC)

Random forest used `max_depth=None` and these hyperparameters:

```
bootstrap    = [True, False]
n_estimators = [10, 50, 100]
criterion    = ['gini', 'entropy']
```

**Complete dataset (19 features), no PCA:**

```
RF RoC_AUC Scoring Best: 0.902906 using {'bootstrap': False, 'criterion': 'entropy', 'n_estimators': 100}
ROC_AUC of Random Forest classifier on training set: 1.00000
ROC_AUC of Random Forest classifier on test set: 0.91339
RF Accuracy Scoring Best: 0.821828 using {'bootstrap': False, 'criterion': 'entropy', 'n_estimators': 100}
Accuracy of Random Forest classifier on training set: 1.00000
Accuracy of Random Forest classifier on test set: 0.83537

Confusion matrix:
[[34070  6066]
 [ 7211 33086]]

              precision    recall  f1-score   support
           0       0.83      0.85      0.84     40136
           1       0.84      0.82      0.83     40297
    accuracy                           0.84     80433
   macro avg       0.84      0.84      0.84     80433
weighted avg       0.84      0.84      0.84     80433
```

**PCA (3 components), more samples, CV=10:**

```
RF RoC_AUC Scoring Best: 0.693924 using {'bootstrap': True, 'criterion': 'entropy', 'n_estimators': 100}
ROC_AUC of Random Forest classifier on training set: 0.98177
ROC_AUC of Random Forest classifier on test set: 0.70063
RF Accuracy Scoring Best: 0.644498 using {'bootstrap': True, 'criterion': 'gini', 'n_estimators': 100}
Accuracy of Random Forest classifier on training set: 0.92442
Accuracy of Random Forest classifier on test set: 0.64587

Confusion Matrix:
[[33938 19572]
 [17732 35563]]

              precision    recall  f1-score   support
           0       0.66      0.63      0.65     53510
           1       0.65      0.67      0.66     53295
    accuracy                           0.65    106805
   macro avg       0.65      0.65      0.65    106805
weighted avg       0.65      0.65      0.65    106805
```

#### 3.1.3 eXtreme Gradient Boosting Classifier (XGB)

XGB does not support "accuracy" as an evaluation metric. XGB used `eval_metric='auc'`, `objective='binary:logistic'` and this hyperparameter:

```
eta = [0.1, 0.15, 0.2]
```

**Complete dataset (19 features), no PCA:**

```
XGB RoC_AUC Scoring Best: 0.689117 using {'eta': 0.1}
RoC_AUC of XGB classifier on training set: 0.69088
RoC_AUC of XGB classifier on test set: 0.68982

Confusion matrix:
[[27658 12679]
 [12270 27826]]

              precision    recall  f1-score   support
           0       0.69      0.69      0.69     40337
           1       0.69      0.69      0.69     40096
    accuracy                           0.69     80433
   macro avg       0.69      0.69      0.69     80433
weighted avg       0.69      0.69      0.69     80433
```

**PCA (3 components), more samples, CV=10:**

```
XGB RoC_AUC Scoring Best: 0.581092 using {'eta': 0.1}
RoC_AUC of XGB classifier on training set: 0.58271
RoC_AUC of XGB classifier on test set: 0.58155

Confusion matrix:
[[35837 17527]
 [27166 26275]]

              precision    recall  f1-score   support
           0       0.57      0.67      0.62     53364
           1       0.60      0.49      0.54     53441
    accuracy                           0.58    106805
   macro avg       0.58      0.58      0.58    106805
weighted avg       0.58      0.58      0.58    106805
```

#### 3.1.4 Decision Tree Classifier (DTC)

Hyperparameters:

```
criterion = ['gini', 'entropy']
splitter  = ['best', 'random']
presort   = [True, False]
```

**Complete dataset (19 features), no PCA:**

```
DT ROC_AUC Scoring Best: 0.763327 using {'criterion': 'entropy', 'presort': False, 'splitter': 'best'}
ROC_AUC of DT classifier on training set: 1.00000
ROC_AUC of DT classifier on test set: 0.77971
DT Accuracy Scoring Best: 0.763761 using {'criterion': 'entropy', 'presort': False, 'splitter': 'best'}
Accuracy of DT classifier on training set: 1.00000
Accuracy of DT classifier on test set: 0.77989

Confusion matrix:
[[30945  9392]
 [ 8330 31766]]

              precision    recall  f1-score   support
           0       0.79      0.77      0.78     40337
           1       0.77      0.79      0.78     40096
    accuracy                           0.78     80433
   macro avg       0.78      0.78      0.78     80433
weighted avg       0.78      0.78      0.78     80433
```

**PCA (3 components), more samples, CV=10:** not run.

#### 3.1.5 Multi-Layer Perceptron (MLP)

Defaults: `alpha=0.1`, `max_iter=100`, `n_iter_no_change=50`, `early_stopping=True`. Hyperparameters:

```
activation         = ['tanh', 'relu']
hidden_layer_sizes = [(50,50,50), (50,100,50), (100,)]
solver             = ['adam', 'sgd']
learning_rate      = ['constant', 'adaptive']
```

**Complete dataset (19 features), no PCA:**

```
MLP ROC_AUC Scoring Best: 0.832748 using {'hidden_layer_sizes': (50, 100, 50), 'learning_rate': 'constant', 'solver': 'adam'}
ROC_AUC of MLP classifier on training set: 0.84827
ROC_AUC of MLP classifier on test set: 0.84306
MLP Accuracy Scoring Best: 0.754355 using {'hidden_layer_sizes': (50, 100, 50), 'learning_rate': 'constant', 'solver': 'adam'}
Accuracy of MLP classifier on training set: 0.76885
Accuracy of MLP classifier on test set: 0.76443

Confusion matrix:
[[31528  8672]
 [10276 29957]]

              precision    recall  f1-score   support
           0       0.75      0.78      0.77     40200
           1       0.78      0.74      0.76     40233
    accuracy                           0.76     80433
   macro avg       0.76      0.76      0.76     80433
weighted avg       0.76      0.76      0.76     80433
```

**PCA (3 components), more samples, CV=10:** not run.

#### 3.1.6 k-Nearest Neighbors (k-NN)

Default `algorithm='auto'`. Hyperparameters:

```
n_neighbors = [5, 10]
```

**Complete dataset (19 features), no PCA:**

```
KNN ROC_AUC Scoring Best: 0.794695 using {'n_neighbors': 10}
ROC_AUC of KNN classifier on training set: 0.87574
ROC_AUC of KNN classifier on test set: 0.80855
KNN Accuracy Scoring Best: 0.723301 using {'n_neighbors': 10}
Accuracy of KNN classifier on training set: 0.78886
Accuracy of KNN classifier on test set: 0.73488

Confusion matrix:
[[28275 12048]
 [ 9276 30834]]

              precision    recall  f1-score   support
           0       0.75      0.70      0.73     40323
           1       0.72      0.77      0.74     40110
    accuracy                           0.73     80433
   macro avg       0.74      0.73      0.73     80433
weighted avg       0.74      0.73      0.73     80433
```

**PCA (3 components), more samples, CV=10:** not run.

### 3.2 Aggregator Function

From the results in section 3.1, the models trained on the complete 19-feature dataset outperformed the models with PCA (3 components).

LGBM and RF were the two best performing classifiers in both accuracy and ROC AUC. XGB performed the worst.

Since LGBM and RF are already ensembles internally, the aggregator uses majority voting on DT, MLP and k-NN only when LGBM and RF predict different classes.

```
function Aggregator()
    y_pred_RF   = RF model prediction for the sample
    y_pred_LGBM = LGBM model prediction for the sample
    y_pred_DT   = DT model prediction for the sample
    y_pred_MLP  = MLP model prediction for the sample
    y_pred_kNN  = kNN model prediction for the sample
    if y_pred_RF == y_pred_LGBM:
        choose y_pred_RF
    else:
        take majority vote of y_pred_DT, y_pred_MLP, y_pred_kNN
```

## 4 Results

After the cross tabulation showed that some features were not contributing to cancellations, we tried removing them: CRSElapsedTime, AirTime, DayOfWeek, Quarter and DepTimeBlk.

Removing those features freed space to increase the sample size. We re-ran the same algorithms with 1,200,000 samples instead of 900,000, so the dataset in the second run was 1,200,000 rows by 16 columns.

![Results of LR and DTC on 1,200,000 samples x 16 features](docs/images/lr_dt_results_1_2M_samples.png)

*Figure 5: Results of LR and DTC on 1,200,000 samples x 16 features*

Figure 5 shows that removing those 5 features allowed us to increase the sample size and still get better results.

## 5 Future Work

Due to computational capacity, I was not able to run PCA on the entire dataset, only on a sample of 100,000 records. Because cancellations are only around 1.5% of flights compared to 98.5% not cancelled, model accuracy looks high simply because non-cancelled flights dominate the dataset.

I will need to optimize the input dataset further to increase the samples where cancellations happen and decrease those where they don't. I will also use the confusion matrix to better tune the algorithms, or use test sets with more cancelled flights to get a better idea of their performance.

Future work will also include looking at airtime more closely and applying regression algorithms to see how airtime trends change each year and between origin and destination airports.
