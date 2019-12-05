import pickle
import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.decomposition import PCA
from sklearn.feature_selection.tests.test_base import feature_names
from sklearn.metrics import mean_squared_error, confusion_matrix
import matplotlib.pyplot as plt
from sklearn.svm import SVR

plt.rc("font", size=14)
import seaborn as sns

sns.set(style="white")
sns.set(style="whitegrid", color_codes=True)
import os
import glob
from typing import List

pd.set_option('display.max_rows', 500)
pd.set_option('display.max_columns', 500)
pd.set_option('display.width', 1000)
import sys

if not sys.warnoptions:
    import warnings

    warnings.simplefilter("ignore")


def optimize_floats(df: pd.DataFrame) -> pd.DataFrame:
    floats = df.select_dtypes(include=['float64']).columns.tolist()
    df[floats] = df[floats].apply(pd.to_numeric, downcast='float')
    return df


def optimize_ints(df: pd.DataFrame) -> pd.DataFrame:
    ints = df.select_dtypes(include=['int64']).columns.tolist()
    df[ints] = df[ints].apply(pd.to_numeric, downcast='integer')
    return df


def optimize_objects(df: pd.DataFrame, datetime_features: List[str]) -> pd.DataFrame:
    for col in df.select_dtypes(include=['object']):
        if col not in datetime_features:
            num_unique_values = len(df[col].unique())
            num_total_values = len(df[col])
            if float(num_unique_values) / num_total_values < 0.5:
                df[col] = df[col].astype('category')
        else:
            df[col] = pd.to_datetime(df[col])
    return df


def optimize(df: pd.DataFrame, datetime_features: List[str] = []):
    return optimize_floats(optimize_ints(optimize_objects(df, datetime_features)))


mylist1 = []
mylist0 = []
mylist = []
data_final= []
extension = 'csv'

os.chdir(r"C:\Users\ahmed_nada\Desktop\CSS 581 -  Machine Learning\Project\Data for Project\On Time Data\hoytick-fy-2017-q-2-ontime-flight-data-for-domestic-us-flights")
# all_filenames = [i for i in glob.glob('*.{}'.format(extension))]
# for f in all_filenames:
#     for chunk1 in pd.read_csv(f, sep=',', chunksize=20000, dtype={'CancellationCode': str}):
#         chunk1.drop(['CancellationCode',  'FlightDate',  'UniqueCarrier', 'TailNum', 'Carrier',  'OriginAirportSeqID',
#         'OriginCityMarketID',  'OriginCityName',  'OriginStateFips' ,  'OriginStateName' ,  'OriginWac' ,
#         'DestAirportSeqID' ,  'DestCityMarketID' ,  'DestCityName' ,  'DestStateFips' ,  'DestStateName' ,  'DestWac',
#         'DepTime' ,  'DepDelay' ,  'DepDelayMinutes' ,  'DepDel15' ,  'DepartureDelayGroups' ,  'TaxiOut' ,
#         'WheelsOff' ,  'WheelsOn' ,  'TaxiIn' ,  'ArrTime' ,  'ArrDelay' ,  'ArrDelayMinutes' ,  'ArrivalDelayGroups',
#         'ActualElapsedTime' ,  'Flights', 'DistanceGroup'], axis=1, inplace=True)
#         #chunk1.drop(['FlightDate'], axis=1, inplace=True)
#         chunk1 = chunk1.loc[chunk1['Cancelled'] == 0]
#         chunk1 = chunk1.loc[chunk1['Diverted'] == 0]
#         mylist1.append(chunk1)
#
# data1 = pd.concat(mylist1, axis=0)
#
# print(data1)
# print(data1.shape)
#
# del mylist1
#
# mylist.append(data1)
# #mylist.append(data0)
#
# data = pd.concat(mylist)
#
# data = optimize(data, [])
#
# data.to_pickle('on_time_delay.pickle')

data = pd.read_pickle('on_time_delay.pickle')

data_delay= data.loc[data['ArrDel15'] == 1]
data_delay = data_delay.sample(n=350000)
data_no_delay= data.loc[data['ArrDel15'] == 0]
data_no_delay = data_no_delay.sample(n=350000)

print(data_delay.shape)
print(data_no_delay.shape)

data_final.append(data_delay)
data_final.append(data_no_delay)

data = pd.concat(data_final)
from sklearn.utils import shuffle
data = shuffle(data)
print(data)

le = preprocessing.LabelEncoder()
data['Origin'] = le.fit_transform(data['Origin'])
data['OriginState'] = le.fit_transform(data['OriginState'])
data['Dest'] = le.fit_transform(data['Dest'])
data['DestState'] = le.fit_transform(data['DestState'])
data['DepTimeBlk'] = le.fit_transform(data['DepTimeBlk'])
data['ArrTimeBlk'] = le.fit_transform(data['ArrTimeBlk'])
# data['TailNum'] = le.fit_transform(data['TailNum'])

print("Total cancelled flights in sample", data['Cancelled'].sum())
print("Cancellation counts\n", data['Cancelled'].value_counts())
print("Total Diverted flights in sample", data['Diverted'].sum())
print("Divert counts\n", data['Diverted'].value_counts())
print("Total Delayed flights in sample", data['ArrDel15'].sum())
print("Delayed counts\n", data['ArrDel15'].value_counts())


y = data.loc[:, "ArrDel15"]
X = data.drop(['ArrDel15'], axis=1)
print("Data Shape after drop is ", data.shape)
print("X Shape after drop is ", X.shape)
print("y shape is ", y.shape)

from sklearn.model_selection import train_test_split, cross_val_predict, cross_val_score, KFold, GridSearchCV, StratifiedKFold

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, test_size=0.2)
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


from lightgbm import LGBMClassifier

# #lgbm = LGBMClassifier(num_leaves=500, max_depth=10, learning_rate=0.05, max_bin=5000)
# lgbm = LGBMClassifier(boosting_type='dart')
# num_leaves = [400, 500, 650]
# max_depth = [10, 15, 20]
# learning_rate = [0.05, 0.5, 0.9]
# #learning_rate = [0.5]
# max_bin = [70, 200, 250]
# #boosting = ['dart']
# param_grid = dict(num_leaves=num_leaves, max_depth=max_depth, learning_rate=learning_rate, max_bin=max_bin)
# grid = GridSearchCV(estimator=lgbm, param_grid=param_grid, cv=3, n_jobs=-1, scoring='accuracy')
# grid_result = grid.fit(X_train, y_train)
#
# print("Accuracy Scoring Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
# y_pred = grid.predict(X_test)
# print(confusion_matrix(y_test, y_pred))
# print('Accuracy of LGBM classifier on training set: {:.5f}'.format(grid.score(X_train, y_train)))
# print('Accuracy of LGBM classifier on test set: {:.5f}'.format(grid.score(X_test, y_test)))
#
# from sklearn import model_selection
filename = 'finalized_Delay_LGBM_model.pickle'
# pickle.dump(grid, open(filename, 'wb'))


# # Calculate the accuracy score and predict target values
#
LGBM_loaded_model = pickle.load(open(filename, 'rb'))
y_pred = LGBM_loaded_model.predict(X_test)
print(confusion_matrix(y_test, y_pred))
print("Loaded LGBM Test set score: {0:.2f}".format(LGBM_loaded_model.score(X_test, y_test)))


# from sklearn.ensemble import RandomForestClassifier
# clf = RandomForestClassifier(n_estimators=100, max_depth=2, random_state=0)
# n_estimators = [50, 100, 150]
# criterion = ['gini', 'entropy']
# #splitter = ['best', 'random']
# param_grid = dict(criterion=criterion, n_estimators=n_estimators)
# grid = GridSearchCV(estimator=clf, param_grid=param_grid, cv=10, n_jobs=-1, scoring='accuracy')
# grid_result = grid.fit(X_train, y_train)
# print("ROC_AUC Scoring Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
# #clf.fit(X_train, y_train)
# y_pred = grid.predict(X_test)
# print(confusion_matrix(y_test, y_pred))
# print('Accuracy of Random Forest classifier on training set: {:.5f}'.format(grid.score(X_train, y_train)))
# print('Accuracy of Random Forest classifier on test set: {:.5f}'.format(grid.score(X_test, y_test)))
# filename = 'finalized_Delay_Random_Forest_model.pickle'
# pickle.dump(grid, open(filename, 'wb'))

# from sklearn.tree import DecisionTreeClassifier
#
# clf = DecisionTreeClassifier()
# criterion = ['gini', 'entropy']
# splitter = ['best', 'random']
#
# param_grid = dict(criterion=criterion, splitter=splitter)
# grid = GridSearchCV(estimator=clf, param_grid=param_grid, cv=10, n_jobs=-1, scoring='accuracy')
# grid_result = grid.fit(X_train, y_train)
#
# print("ROC_AUC Scoring Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
# y_pred = grid.predict(X_test)
# print(confusion_matrix(y_test, y_pred))
# print('Accuracy of Decision Tree classifier on training set: {:.5f}'.format(grid.score(X_train, y_train)))
# print('Accuracy of Decision Tree classifier on test set: {:.5f}'.format(grid.score(X_test, y_test)))
filename = 'finalized_Delay_Decision_Tree_model.pickle'
# pickle.dump(grid, open(filename, 'wb'))
decision_tree_model = pickle.load(open(filename, 'rb'))
y_pred = decision_tree_model.predict(X_test)
print(confusion_matrix(y_test, y_pred))
print("Loaded decision tree Test set score: {0:.2f}".format(decision_tree_model.score(X_test, y_test)))



from xgboost import XGBClassifier
from xgboost.sklearn import XGBClassifier
from xgboost.sklearn import XGBRegressor

# XGB = XGBClassifier()
# XGB.fit(X_train, y_train)
# y_pred = XGB.predict(X_test)
# print(confusion_matrix(y_test, y_pred))
# print('Accuracy of XGB classifier on training set: {:.5f}'.format(XGB.score(X_train, y_train)))
# print('Accuracy of XGB classifier on test set: {:.5f}'.format(XGB.score(X_test, y_test)))
filename = 'finalized_Delay_XGB_model.pickle'
# pickle.dump(XGB, open(filename, 'wb'))
XGB = pickle.load(open(filename, 'rb'))
y_pred = XGB.predict(X_test)
print(confusion_matrix(y_test, y_pred))
print("Loaded XGB Test set score: {0:.2f}".format(XGB.score(X_test, y_test)))

# from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
#
# lda = LinearDiscriminantAnalysis()
# lda.fit(X_train, y_train)
# print('Accuracy of LDA classifier on training set: {:.5f}'.format(lda.score(X_train, y_train)))
# print('Accuracy of LDA classifier on test set: {:.5f}'.format(lda.score(X_test, y_test)))

from sklearn.naive_bayes import GaussianNB

gnb = GaussianNB()
gnb.fit(X_train, y_train)
print('Accuracy of GNB classifier on training set: {:.5f}'.format(gnb.score(X_train, y_train)))
print('Accuracy of GNB classifier on test set: {:.5f}'.format(gnb.score(X_test, y_test)))

from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier()
knn.fit(X_train, y_train)
print('Accuracy of K-NN classifier on training set: {:.5f}'.format(knn.score(X_train, y_train)))
print('Accuracy of K-NN classifier on test set: {:.5f}'.format(knn.score(X_test, y_test)))

from sklearn.svm import SVC
svm = SVC()
svm.fit(X_train, y_train)
print('Accuracy of SVM classifier on training set: {:.5f}'.format(svm.score(X_train, y_train)))
print('Accuracy of SVM classifier on test set: {:.5f}'.format(svm.score(X_test, y_test)))

from sklearn.ensemble import RandomForestClassifier
num_leaves = [500, 650, 800]
max_depth = [15, 20, 30]
#learning_rate = [0.05, 0.5, 0.9]
learning_rate = [0.5]
max_bin = [20, 50, 200]
rf = RandomForestClassifier()
param_grid = dict(num_leaves=num_leaves, max_depth=max_depth, learning_rate=learning_rate, max_bin=max_bin)
grid = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, n_jobs=-1, scoring='roc_auc')
grid_result = grid.fit(X_train, y_train)
print("Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))