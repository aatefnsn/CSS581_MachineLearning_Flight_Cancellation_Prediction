import pickle
import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.decomposition import PCA
from sklearn.feature_selection.tests.test_base import feature_names
from sklearn.metrics import mean_squared_error, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.metrics import classification_report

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


##################################################################################################
def aggregator():
    os.chdir(r"C:\Users\ahmed_nada\Desktop\CSS 581 -  Machine Learning\Project\Data for Project\On Time Data\hoytick-fy-2017-q-2-ontime-flight-data-for-domestic-us-flights")
    # data = pd.read_pickle('on_time_402.pickle')
    #
    # from sklearn.utils import shuffle
    # data = shuffle(data)
    # print(data)
    # le = preprocessing.LabelEncoder()
    # data['Origin'] = le.fit_transform(data['Origin'])
    # data['OriginState'] = le.fit_transform(data['OriginState'])
    # data['Dest'] = le.fit_transform(data['Dest'])
    # data['DestState'] = le.fit_transform(data['DestState'])
    # data['DepTimeBlk'] = le.fit_transform(data['DepTimeBlk'])
    # data['ArrTimeBlk'] = le.fit_transform(data['ArrTimeBlk'])
    # y = data.loc[:, "Cancelled"]
    # X = data.drop(['Cancelled'], axis=1)
    # X = X.drop(['CRSElapsedTime'], axis=1)
    # X = X.drop(['AirTime'], axis=1)
    #
    # from sklearn.model_selection import train_test_split
    # X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, test_size=0.9)
    # from sklearn.preprocessing import MinMaxScaler
    #
    # scaler = MinMaxScaler()
    # scaler.fit(X_train)
    # X_test = scaler.transform(X_test)
    #
    # filename = 'LGBM_Cancellation_Accuracy_LGBM_model.pickle'
    # LGBM_loaded_model = pickle.load(open(filename, 'rb'))
    # print(X_test)
    # y_pred = LGBM_loaded_model.predict(X_test)
    # from sklearn.metrics import accuracy_score
    # score = accuracy_score(y_test, y_pred)
    # print("LGBM Accuracy Score", score)
    # auc = roc_auc_score(y_test, y_pred)
    # print("LGBM AUC Score", auc)
    # print("LGBM Confusion Matrix \n", confusion_matrix(y_test, y_pred))
    #
    # filename = 'RF_Cancellation_Accuracy_RF_model.pickle'
    # RF_loaded_model = pickle.load(open(filename, 'rb'))
    # y_pred = RF_loaded_model.predict(X_test)
    # score = accuracy_score(y_test, y_pred)
    # print("RF Accuracy Score", score)
    # auc = roc_auc_score(y_test, y_pred)
    # print("RF AUC Score", auc)
    # print("RF Confusion Matrix \n", confusion_matrix(y_test, y_pred))
    #
    # filename = 'XGB_Cancellation_RoC_AUC_XGB_model.pickle'
    # XGB_loaded_model = pickle.load(open(filename, 'rb'))
    # y_pred = XGB_loaded_model.predict(X_test)
    # score = accuracy_score(y_test, y_pred)
    # print("XGB Accuracy Score", score)
    # auc = roc_auc_score(y_test, y_pred)
    # print("XGB AUC Score", auc)
    # print("XGB Confusion Matrix \n", confusion_matrix(y_test, y_pred))
    #
    # filename = 'DT_Cancellation_Accuracy_DT_model.pickle'
    # DT_loaded_model = pickle.load(open(filename, 'rb'))
    # y_pred = DT_loaded_model.predict(X_test)
    # score = accuracy_score(y_test, y_pred)
    # print("DT Accuracy Score", score)
    # auc = roc_auc_score(y_test, y_pred)
    # print("DT AUC Score", auc)
    # print("DT Confusion Matrix \n", confusion_matrix(y_test, y_pred))
    #
    # filename = 'MLP_Cancellation_Accuracy_MLP_model.pickle'
    # MLP_loaded_model = pickle.load(open(filename, 'rb'))
    # y_pred = MLP_loaded_model.predict(X_test)
    # score = accuracy_score(y_test, y_pred)
    # print("MLP Accuracy Score", score)
    # auc = roc_auc_score(y_test, y_pred)
    # print("MLP AUC Score", auc)
    # print("MLP Confusion Matrix \n", confusion_matrix(y_test, y_pred))
    #
    # filename = 'KNN_Cancellation_Accuracy_MLP_model.pickle'
    # KNN_loaded_model = pickle.load(open(filename, 'rb'))
    # y_pred = KNN_loaded_model.predict(X_test)
    # score = accuracy_score(y_test, y_pred)
    # print("KNN Accuracy Score", score)
    # auc = roc_auc_score(y_test, y_pred)
    # print("KNN AUC Score", auc)
    # print("KNN Confusion Matrix: \n", confusion_matrix(y_test, y_pred))



    # mylist1 = []
    # mylist0 = []
    # mylist = []
    # extension = 'csv'
    # all_filenames = [i for i in glob.glob('*.{}'.format(extension))]
    # os.chdir(r"C:\Users\ahmed_nada\Desktop\CSS 581 -  Machine Learning\Project\Data for Project\On Time Data\hoytick-fy-2017-q-2-ontime-flight-data-for-domestic-us-flights\New_test_data_2015")
    # for f in all_filenames:
    #     for chunk1 in pd.read_csv(f, sep=',', chunksize=90000, dtype={'CancellationCode': str}):
    #         chunk1.drop(['CancellationCode',  'FlightDate',  'UniqueCarrier', 'TailNum', 'Carrier',  'OriginAirportSeqID', 'OriginCityMarketID',  'OriginCityName',  'OriginStateFips' ,  'OriginStateName' ,  'OriginWac' ,  'DestAirportSeqID' ,  'DestCityMarketID' ,  'DestCityName' ,  'DestStateFips' ,  'DestStateName' ,  'DestWac' ,  'DepTime' ,  'DepDelay' ,  'DepDelayMinutes' ,  'DepDel15' ,  'DepartureDelayGroups' ,  'TaxiOut' ,  'WheelsOff' ,  'WheelsOn' ,  'TaxiIn' ,  'ArrTime' ,  'ArrDelay' ,  'ArrDelayMinutes' ,  'ArrDel15' ,  'ArrivalDelayGroups' ,  'Diverted' ,  'ActualElapsedTime' ,  'Flights'], axis=1, inplace=True)
    #         #chunk1.drop(['FlightDate'], axis=1, inplace=True)
    #         chunk1 = chunk1.loc[chunk1['Cancelled'] == 1]
    #         mylist1.append(chunk1)
    #
    # data1 = pd.concat(mylist1, axis=0)
    #
    # all_filenames = [i for i in glob.glob('*.{}'.format(extension))]
    # for f in all_filenames:
    #     for chunk0 in pd.read_csv(f, sep=',', chunksize=40000, dtype={'CancellationCode': str}):
    #         chunk0.drop(['CancellationCode',  'FlightDate',  'UniqueCarrier', 'TailNum', 'Carrier', 'OriginAirportSeqID', 'OriginCityMarketID',  'OriginCityName',  'OriginStateFips' ,  'OriginStateName' ,  'OriginWac' ,  'DestAirportSeqID' ,  'DestCityMarketID' ,  'DestCityName' ,  'DestStateFips' ,  'DestStateName' ,  'DestWac' ,  'DepTime' ,  'DepDelay' ,  'DepDelayMinutes' ,  'DepDel15' ,  'DepartureDelayGroups' ,  'TaxiOut' ,  'WheelsOff' ,  'WheelsOn' ,  'TaxiIn' ,  'ArrTime' ,  'ArrDelay' ,  'ArrDelayMinutes' ,  'ArrDel15' ,  'ArrivalDelayGroups' ,  'Diverted' ,  'ActualElapsedTime' ,  'Flights'], axis=1, inplace=True)
    #         #chunk0.drop(['FlightDate'], axis=1, inplace=True)
    #         chunk0 = chunk0.loc[chunk0['Cancelled'] == 0]
    #         #chunk0 = optimize(chunk0, [])
    #         chunk0 = chunk0.sample(n=500, replace=False)
    #         mylist0.append(chunk0)
    #
    # data0 = pd.concat(mylist0, axis=0)
    # data0 = data0.sample(n=267000, replace=False)
    # del mylist1
    # del mylist0
    # mylist.append(data1)
    # mylist.append(data0)
    # data = pd.concat(mylist)
    # data = optimize(data, [])
    #data.to_pickle('on_time_new_2015.pickle')
    data = pd.read_pickle('on_time_530.pickle')
    data = data.loc[data['Year'] == 2016]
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
    y = data.loc[:, "Cancelled"]
    X = data.drop(['Cancelled'], axis=1)
    X = X.drop(['CRSElapsedTime'], axis=1)
    X = X.drop(['AirTime'], axis=1)

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, test_size=0.9)
    from sklearn.preprocessing import MinMaxScaler

    scaler = MinMaxScaler()
    scaler.fit(X_train)
    X_test = scaler.transform(X_test)

    filename = 'LGBM_Cancellation_Accuracy_LGBM_model.pickle'
    LGBM_loaded_model = pickle.load(open(filename, 'rb'))
    print(X_test)
    y_pred_LGBM = LGBM_loaded_model.predict(X_test)
    from sklearn.metrics import accuracy_score
    score = accuracy_score(y_test, y_pred_LGBM)
    print("LGBM Accuracy Score", score)
    auc = roc_auc_score(y_test, y_pred_LGBM)
    print("LGBM AUC Score", auc)
    print("LGBM Confusion Matrix \n", confusion_matrix(y_test, y_pred_LGBM))

    filename = 'RF_Cancellation_Accuracy_RF_model.pickle'
    RF_loaded_model = pickle.load(open(filename, 'rb'))
    y_pred_RF = RF_loaded_model.predict(X_test)
    score = accuracy_score(y_test, y_pred_RF)
    print("RF Accuracy Score", score)
    auc = roc_auc_score(y_test, y_pred_RF)
    print("RF AUC Score", auc)
    print("RF Confusion Matrix \n", confusion_matrix(y_test, y_pred_RF))

    filename = 'XGB_Cancellation_RoC_AUC_XGB_model.pickle'
    XGB_loaded_model = pickle.load(open(filename, 'rb'))
    y_pred_XGB = XGB_loaded_model.predict(X_test)
    score = accuracy_score(y_test, y_pred_XGB)
    print("XGB Accuracy Score", score)
    auc = roc_auc_score(y_test, y_pred_XGB)
    print("XGB AUC Score", auc)
    print("XGB Confusion Matrix \n", confusion_matrix(y_test, y_pred_XGB))

    filename = 'DT_Cancellation_Accuracy_DT_model.pickle'
    DT_loaded_model = pickle.load(open(filename, 'rb'))
    y_pred_DT = DT_loaded_model.predict(X_test)
    score = accuracy_score(y_test, y_pred_DT)
    print("DT Accuracy Score", score)
    auc = roc_auc_score(y_test, y_pred_DT)
    print("DT AUC Score", auc)
    print("DT Confusion Matrix \n", confusion_matrix(y_test, y_pred_DT))

    filename = 'MLP_Cancellation_Accuracy_MLP_model.pickle'
    MLP_loaded_model = pickle.load(open(filename, 'rb'))
    y_pred_MLP = MLP_loaded_model.predict(X_test)
    score = accuracy_score(y_test, y_pred_MLP)
    print("MLP Accuracy Score", score)
    auc = roc_auc_score(y_test, y_pred_MLP)
    print("MLP AUC Score", auc)
    print("MLP Confusion Matrix \n", confusion_matrix(y_test, y_pred_MLP))

    filename = 'KNN_Cancellation_Accuracy_MLP_model.pickle'
    KNN_loaded_model = pickle.load(open(filename, 'rb'))
    y_pred_KNN = KNN_loaded_model.predict(X_test)
    score = accuracy_score(y_test, y_pred_KNN)
    print("KNN Accuracy Score", score)
    auc = roc_auc_score(y_test, y_pred_KNN)
    print("KNN AUC Score", auc)
    print("KNN Confusion Matrix: \n", confusion_matrix(y_test, y_pred_KNN))
    y_pred_final = []
    #y_pred_all = np.append(y_pred_LGBM, y_pred_RF, y_pred_DT, y_pred_MLP, y_pred_KNN, axis=0)
    #print(y_pred_all)
    for i in range(0, len(y_pred_MLP)):
        if y_pred_LGBM[i] == y_pred_RF[i]:
            y_pred_final.append(y_pred_RF[i])
        else:
            sum = y_pred_DT[i] + y_pred_MLP[i] + y_pred_KNN[i]
            if sum == 0 or sum == 1:
                y_pred_final.append(0)
            else:
                y_pred_final.append(1)
    print(y_pred_final)
    print("Final1 Confusion Matrix is: \n", confusion_matrix(y_test, y_pred_final))
    print("Final1 Classification Report \n", classification_report(y_test, y_pred_final))

    y_pred_final2 = []
    for i in range(0, len(y_pred_MLP)):
        sum = y_pred_DT[i] + y_pred_MLP[i] + y_pred_KNN[i] + y_pred_RF[i] + y_pred_LGBM[i]
        if sum == 0 or sum == 1 or sum ==2:
            y_pred_final2.append(0)
        else:
            y_pred_final2.append(1)
    print(y_pred_final2)
    print("Final2 Confusion Matrix is: \n", confusion_matrix(y_test, y_pred_final2))
    print("Final2 Classification Report \n", classification_report(y_test, y_pred_final2))

def main():
    print("Hello from main")
    aggregator()


if __name__ == "__main__":
    main()
########################################################################################################################
mylist1 = []
mylist0 = []
mylist = []
extension = 'csv'

os.chdir(
    r"C:\Users\ahmed_nada\Desktop\CSS 581 -  Machine Learning\Project\Data for Project\On Time Data\hoytick-fy-2017-q-2-ontime-flight-data-for-domestic-us-flights")
# all_filenames = [i for i in glob.glob('*.{}'.format(extension))]
# for f in all_filenames:
#     for chunk1 in pd.read_csv(f, sep=',', chunksize=20000, dtype={'CancellationCode': str}):
#         chunk1.drop(['CancellationCode',  'FlightDate',  'UniqueCarrier', 'TailNum', 'Carrier',  'OriginAirportSeqID', 'OriginCityMarketID',  'OriginCityName',  'OriginStateFips' ,  'OriginStateName' ,  'OriginWac' ,  'DestAirportSeqID' ,  'DestCityMarketID' ,  'DestCityName' ,  'DestStateFips' ,  'DestStateName' ,  'DestWac' ,  'DepTime' ,  'DepDelay' ,  'DepDelayMinutes' ,  'DepDel15' ,  'DepartureDelayGroups' ,  'TaxiOut' ,  'WheelsOff' ,  'WheelsOn' ,  'TaxiIn' ,  'ArrTime' ,  'ArrDelay' ,  'ArrDelayMinutes' ,  'ArrDel15' ,  'ArrivalDelayGroups' ,  'Diverted' ,  'ActualElapsedTime' ,  'Flights'], axis=1, inplace=True)
#         #chunk1.drop(['FlightDate'], axis=1, inplace=True)
#         chunk1 = chunk1.loc[chunk1['Cancelled'] == 1]
#         mylist1.append(chunk1)
#
# data1 = pd.concat(mylist1, axis=0)
#
# all_filenames = [i for i in glob.glob('*.{}'.format(extension))]
# for f in all_filenames:
#     for chunk0 in pd.read_csv(f, sep=',', chunksize=20000, dtype={'CancellationCode': str}):
#         chunk0.drop(['CancellationCode',  'FlightDate',  'UniqueCarrier', 'TailNum', 'Carrier', 'OriginAirportSeqID', 'OriginCityMarketID',  'OriginCityName',  'OriginStateFips' ,  'OriginStateName' ,  'OriginWac' ,  'DestAirportSeqID' ,  'DestCityMarketID' ,  'DestCityName' ,  'DestStateFips' ,  'DestStateName' ,  'DestWac' ,  'DepTime' ,  'DepDelay' ,  'DepDelayMinutes' ,  'DepDel15' ,  'DepartureDelayGroups' ,  'TaxiOut' ,  'WheelsOff' ,  'WheelsOn' ,  'TaxiIn' ,  'ArrTime' ,  'ArrDelay' ,  'ArrDelayMinutes' ,  'ArrDel15' ,  'ArrivalDelayGroups' ,  'Diverted' ,  'ActualElapsedTime' ,  'Flights'], axis=1, inplace=True)
#         #chunk0.drop(['FlightDate'], axis=1, inplace=True)
#         chunk0 = chunk0.loc[chunk0['Cancelled'] == 0]
#         #chunk0 = optimize(chunk0, [])
#         chunk0 = chunk0.sample(n=500, replace=False)
#         mylist0.append(chunk0)
#
# data0 = pd.concat(mylist0, axis=0)
# data0 = data0.sample(n=267000, replace=False)
#
# del mylist1
# del mylist0
#
# mylist.append(data1)
# mylist.append(data0)
#
# data = pd.concat(mylist)
#
# data = optimize(data, [])
#
# data.to_pickle('on_time.pickle')

data = pd.read_pickle('on_time_402.pickle')
print(data)
from sklearn.utils import shuffle

data = shuffle(data)
print(data)
print("Number of Origin Cities", len(pd.value_counts(data.Origin)))
print("Number of Origin States", len(pd.value_counts(data.OriginState)))
print("Number of DepTimeBLK", len(pd.value_counts(data.DepTimeBlk)))
print("Number of ArrTimeBLK", len(pd.value_counts(data.ArrTimeBlk)))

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
sns.countplot(x='Cancelled', data=data, palette='hls')
# plt.show()


count_no_cancel = len(data[data['Cancelled'] == 0])
count_cancel = len(data[data['Cancelled'] == 1])
percentage_of_no_cancel = count_no_cancel / (count_no_cancel + count_cancel)
print("percentage of no cancellation is", percentage_of_no_cancel * 100)
percentage_of_cancel = count_cancel / (count_no_cancel + count_cancel)
print("percentage of cancellation", percentage_of_cancel * 100)

print(data.groupby('Cancelled').mean())
print(data.groupby('AirlineID').mean())  # sum/count
print(data.groupby('AirlineID').count())

table = pd.crosstab(data.AirlineID, data.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of AirlineID vs Cancellations')
plt.xlabel('AirlineID')
plt.ylabel('Proportion of Cancellations')
plt.savefig('AirlineID_vs_Cancellation_stack')
# plt.show()

table = pd.crosstab(data.OriginAirportID, data.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of OriginAirportID vs Cancellations')
plt.xlabel('OriginAirportID')
plt.ylabel('Proportion of Cancellations')
plt.savefig('OriginAirportID_vs_Cancellation_stack')
# plt.show()

table = pd.crosstab(data.DayOfWeek, data.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of Day of Week vs Cancellations')
plt.xlabel('Day of Week')
plt.ylabel('Proportion of Cancellations')
plt.savefig('Day_Of_Week_vs_Cancellation_stack')
# plt.show()

table = pd.crosstab(data.DayofMonth, data.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of Day Of Month vs Cancellations')
plt.xlabel('Day Of Month')
plt.ylabel('Proportion of Cancellations')
plt.savefig('Day_Of_Month_vs_Cancellation_stack')
# plt.show()

table = pd.crosstab(data.Month, data.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of Month vs Cancellations')
plt.xlabel('Month')
plt.ylabel('Proportion of Cancellations')
plt.savefig('Month_vs_Cancellation_stack')
# plt.show()

table = pd.crosstab(data.DestAirportID, data.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of DestAirportID vs Cancellations')
plt.xlabel('DestAirportID')
plt.ylabel('Proportion of Cancellations')
plt.savefig('DestAirportID_vs_Cancellation_stack')
# plt.show()

table = pd.crosstab(data.Quarter, data.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of Quarter vs Cancellations')
plt.xlabel('Quarter')
plt.ylabel('Proportion of Cancellations')
plt.savefig('Quarter_vs_Cancellation_stack')
# plt.show()

table = pd.crosstab(data.Origin, data.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of Origin vs Cancellations')
plt.xlabel('Origin')
plt.ylabel('Proportion of Cancellations')
plt.savefig('Origin_vs_Cancellation_stack')
# plt.show()

table = pd.crosstab(data.OriginState, data.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of OriginState vs Cancellations')
plt.xlabel('OriginState')
plt.ylabel('Proportion of Cancellations')
plt.savefig('OriginState_vs_Cancellation_stack')
# plt.show()

table = pd.crosstab(data.DestState, data.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of DestState vs Cancellations')
plt.xlabel('DestState')
plt.ylabel('Proportion of Cancellations')
plt.savefig('DestState_vs_Cancellation_stack')
# plt.show()

table = pd.crosstab(data.DepTimeBlk, data.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of DepTimeBlk vs Cancellations')
plt.xlabel('DepTimeBlk')
plt.ylabel('Proportion of Cancellations')
plt.savefig('DepTimeBlk_vs_Cancellation_stack')
# plt.show()

table = pd.crosstab(data.DistanceGroup, data.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of DistanceGroup vs Cancellations')
plt.xlabel('DistanceGroup')
plt.ylabel('Proportion of Cancellations')
plt.savefig('DepTimeBlk_vs_Cancellation_stack')
# plt.show()

y = data.loc[:, "Cancelled"]
X = data.drop(['Cancelled'], axis=1)
X = X.drop(['CRSElapsedTime'], axis=1)
X = X.drop(['AirTime'], axis=1)
print("Data Shape after drop is ", data.shape)
print("X Shape after drop is ", X.shape)
print("y shape is ", y.shape)

from sklearn.decomposition import PCA

pca = PCA(n_components=3)
principalComponents = pca.fit_transform(X)
principalDf = pd.DataFrame(data=principalComponents
                           , columns=['principal component 1', 'principal component 2',
                                      'principal component 3'])  # , 'principal component 4', 'principal component 5'])
print("PCA Explained Variance Ratio", pca.explained_variance_ratio_)
print(principalDf.shape)

# X = principalDf

from sklearn.model_selection import train_test_split, cross_val_predict, cross_val_score, KFold, GridSearchCV, \
    StratifiedKFold

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, test_size=0.2)

from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

##################################################################################################################################################################

import lightgbm as lgb
from lightgbm import LGBMClassifier

# lgbm = LGBMClassifier(num_leaves=500, max_depth=10, learning_rate=0.05, max_bin=5000)
lgbm = LGBMClassifier(boosting_type='dart')
num_leaves = [500, 650, 800]
max_depth = [15, 20, 30]
learning_rate = [0.5]
max_bin = [20, 50, 200]

# param_grid = dict(num_leaves=num_leaves, max_depth=max_depth, learning_rate=learning_rate, max_bin=max_bin)
# grid = GridSearchCV(estimator=lgbm, param_grid=param_grid, cv=10, n_jobs=-1, scoring='roc_auc')
# grid_result = grid.fit(X_train, y_train)
# filename = 'LGBM_PCA_Cancellation_ROC_AUC_LGBM_model.pickle'
# pickle.dump(grid, open(filename, 'wb'))
# print("LGBM ROC_AUC Scoring Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
# y_pred = grid.predict(X_test)
# print(confusion_matrix(y_test, y_pred))
# print('ROC_AUC of LGBM classifier on training set: {:.5f}'.format(grid.score(X_train, y_train)))
# print('RoC_AUC of LGBM classifier on test set: {:.5f}'.format(grid.score(X_test, y_test)))
# print("RoC_AUC of LGBM Classification Report \n", classification_report(y_test, y_pred))
#
# grid = GridSearchCV(estimator=lgbm, param_grid=param_grid, cv=10, n_jobs=-1, scoring='accuracy')
# grid_result = grid.fit(X_train, y_train)
# filename = 'LGBM_PCA_Cancellation_Accuracy_LGBM_model.pickle'
# pickle.dump(grid, open(filename, 'wb'))
# print("LGBM Accuracy Scoring Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
# y_pred = grid.predict(X_test)
# print(confusion_matrix(y_test, y_pred))
# print('Accuracy of LGBM classifier on training set: {:.5f}'.format(grid.score(X_train, y_train)))
# print('Accuracy of LGBM classifier on test set: {:.5f}'.format(grid.score(X_test, y_test)))
# print("Accuracy of LGBM Classification Report \n", classification_report(y_test, y_pred))

################################################################################################################################################################

from sklearn.ensemble import RandomForestClassifier

# param_grid = {'bootstrap': [True, False], 'max_depth': [None, 50, 100], 'max_features': [2, 3], 'min_samples_leaf': [1, 3, 5], 'n_estimators': [10, 50, 100]}
param_grid = {'bootstrap': [True, False], 'n_estimators': [10, 50, 100], 'criterion': ['gini', 'entropy'],
              'max_depth': [None]}

rf = RandomForestClassifier()
# grid = GridSearchCV(estimator=rf, param_grid=param_grid, cv=10, n_jobs=-1, scoring='roc_auc')
# grid_result = grid.fit(X_train, y_train)
# filename = 'RF_PCA_Cancellation_RoC_AUC_RF_model.pickle'
# pickle.dump(grid, open(filename, 'wb'))
# print("RF RoC_AUC Scoring Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
# y_pred = grid.predict(X_test)
# print(confusion_matrix(y_test, y_pred))
# print('ROC_AUC of Random Forest classifier on training set: {:.5f}'.format(grid.score(X_train, y_train)))
# print('ROC_AUC of Random Forset classifier on test set: {:.5f}'.format(grid.score(X_test, y_test)))
# print("ROC_AUC of Random Forset Classification Report \n", classification_report(y_test, y_pred))
#
#
# grid = GridSearchCV(estimator=rf, param_grid=param_grid, cv=10, n_jobs=-1, scoring='accuracy')
# grid_result = grid.fit(X_train, y_train)
# filename = 'RF_PCA_Cancellation_Accuracy_RF_model.pickle'
# pickle.dump(grid, open(filename, 'wb'))
# print("RF Accuracy Scoring Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
# y_pred = grid.predict(X_test)
# print(confusion_matrix(y_test, y_pred))
# print('Accuracy of Random Forest classifier on training set: {:.5f}'.format(grid.score(X_train, y_train)))
# print('Accuracy of Random Forset classifier on test set: {:.5f}'.format(grid.score(X_test, y_test)))
# print('Accuracy of Random Forset Classification Report \n', classification_report(y_test, y_pred))

####### do not enable##
# feats = {}
# for feature, importance in zip(feature_names, rf.feature_importances_):
#     feats[feature] = importance
#
# importances = pd.DataFrame.from_dict(feats, orient='index').rename(columns={0: 'Gini-importance'})
# importances.sort_values(by='Gini-importance').plot(kind='bar', rot=90, figsize=(20, 20))
#
# print("Random Forest Cross Validation Scores \n",cross_val_score(rf, X, y, cv=5))

############################################################################################################################################
import xgboost as xgb  # direct xgboost library
from xgboost import XGBClassifier
from xgboost.sklearn import XGBClassifier  # sklearn wrapper for XGBoost
from xgboost.sklearn import XGBRegressor

param_grid = {'eta': [0.1, 0.15, 0.2]}  # , 'max_depth': [None, 3, 7, 10]}
# XGB = XGBClassifier(eval_metric='auc', objective='binary:logistic')
# grid = GridSearchCV(estimator=XGB, param_grid=param_grid, cv=10, n_jobs=-1)
# grid_result = grid.fit(X_train, y_train)
# filename = 'XGB_PCA_Cancellation_RoC_AUC_XGB_model.pickle'
# pickle.dump(grid, open(filename, 'wb'))
# print("XGB RoC_AUC Scoring Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
# y_pred = grid.predict(X_test)
# print(confusion_matrix(y_test, y_pred))
# print('RoC_AUC of XGB classifier on training set: {:.5f}'.format(grid.score(X_train, y_train)))
# print('RoC_AUC of XGB classifier on test set: {:.5f}'.format(grid.score(X_test, y_test)))
# print('RoC_AUC of XGB Classification Report \n', classification_report(y_test, y_pred))
############################################################################################################################################

from sklearn.tree import DecisionTreeClassifier

clf = DecisionTreeClassifier()
criterion = ['gini', 'entropy']
splitter = ['best', 'random']
presort = [True, False]

# param_grid = dict(criterion=criterion, splitter=splitter, presort=presort)
# grid = GridSearchCV(estimator=clf, param_grid=param_grid, cv=10, n_jobs=-1, scoring='roc_auc')
# grid_result = grid.fit(X_train, y_train)
# filename = 'DT_PCA_Cancellation_RoC_AUC_DT_model.pickle'
# pickle.dump(grid, open(filename, 'wb'))
# print("DT ROC_AUC Scoring Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
# y_pred = grid.predict(X_test)
# print(confusion_matrix(y_test, y_pred))
# print('ROC_AUC of DT classifier on training set: {:.5f}'.format(grid.score(X_train, y_train)))
# print('ROC_AUC of DT classifier on test set: {:.5f}'.format(grid.score(X_test, y_test)))
# print("ROC_AUC of DT Classification Report \n", classification_report(y_test, y_pred))
#
# grid = GridSearchCV(estimator=clf, param_grid=param_grid, cv=10, n_jobs=-1, scoring='accuracy')
# grid_result = grid.fit(X_train, y_train)
# filename = 'DT_PCA_Cancellation_Accuracy_DT_model.pickle'
# pickle.dump(grid, open(filename, 'wb'))
# print("DT Accuracy Scoring Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
# y_pred = grid.predict(X_test)
# print(confusion_matrix(y_test, y_pred))
# print('Accuracy of DT classifier on training set: {:.5f}'.format(grid.score(X_train, y_train)))
# print('Accuracy of DT classifier on test set: {:.5f}'.format(grid.score(X_test, y_test)))
# print('Accuracy of DT Classification Report \n', classification_report(y_test, y_pred))

############################################################################################################################################

from sklearn.neural_network import MLPClassifier

MLP = MLPClassifier(random_state=1)
# , hidden_layer_sizes=(5, 2)
# alpha=1e-5,
activation = ['tanh', 'relu']
# activation = ['tanh']
hidden_layer_sizes = [(50, 50, 50), (50, 100, 50), (100,)]
solver = ['adam', 'sgd']
# solver = ['adam']
alpha = [0.1]
max_iter = [100]
n_iter_no_change = [50]
learning_rate = ['constant', 'adaptive']
# learning_rate = ['constant']
early_stopping = [True]
scores = ['roc_auc', 'accuracy']

# param_grid = dict(hidden_layer_sizes=hidden_layer_sizes, solver=solver, alpha=alpha, n_iter_no_change=n_iter_no_change,
#                   learning_rate=learning_rate, max_iter=max_iter, early_stopping=early_stopping)
#
# grid = GridSearchCV(estimator=MLP, param_grid=param_grid, cv=10, n_jobs=-1, scoring='roc_auc')
# grid_result = grid.fit(X_train, y_train)
# filename = 'MLP_PCA_Cancellation_RoC_AUC_MLP_model.pickle'
# pickle.dump(grid, open(filename, 'wb'))
# print("MLP ROC_AUC Scoring Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
# y_pred = grid.predict(X_test)
# print(confusion_matrix(y_test, y_pred))
# print('ROC_AUC of MLP classifier on training set: {:.5f}'.format(grid.score(X_train, y_train)))
# print('ROC_AUC of MLP classifier on test set: {:.5f}'.format(grid.score(X_test, y_test)))
# print("ROC_AUC of MLP Classification Report \n", classification_report(y_test, y_pred))
#
# grid = GridSearchCV(estimator=MLP, param_grid=param_grid, cv=10, n_jobs=-1, scoring='accuracy')
# grid_result = grid.fit(X_train, y_train)
# filename = 'MLP_PCA_Cancellation_Accuracy_MLP_model.pickle'
# pickle.dump(grid, open(filename, 'wb'))
# print("MLP Accuracy Scoring Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
# y_pred = grid.predict(X_test)
# print(confusion_matrix(y_test, y_pred))
# print('Accuracy of MLP classifier on training set: {:.5f}'.format(grid.score(X_train, y_train)))
# print('Accuracy of MLP classifier on test set: {:.5f}'.format(grid.score(X_test, y_test)))
# print('Accuracy of MLP Classification Report \n', classification_report(y_test, y_pred))

############################################################################################################################################

from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(algorithm='auto')
n_neighbors = [5, 10]
param_grid = dict(n_neighbors=n_neighbors)

# grid = GridSearchCV(estimator=knn, param_grid=param_grid, cv=10, n_jobs=-1, scoring='roc_auc')
# grid_result = grid.fit(X_train, y_train)
# filename = 'KNN_PCA_Cancellation_RoC_AUC_KNN_model.pickle'
# pickle.dump(grid, open(filename, 'wb'))
# print("KNN ROC_AUC Scoring Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
# y_pred = grid.predict(X_test)
# print(confusion_matrix(y_test, y_pred))
# print('ROC_AUC of KNN classifier on training set: {:.5f}'.format(grid.score(X_train, y_train)))
# print('ROC_AUC of KNN classifier on test set: {:.5f}'.format(grid.score(X_test, y_test)))
# print("ROC_AUC of KNN Classification Report \n", classification_report(y_test, y_pred))
#
# grid = GridSearchCV(estimator=knn, param_grid=param_grid, cv=10, n_jobs=-1, scoring='accuracy')
# grid_result = grid.fit(X_train, y_train)
# filename = 'KNN_PCA_Cancellation_Accuracy_MLP_model.pickle'
# pickle.dump(grid, open(filename, 'wb'))
# print("KNN Accuracy Scoring Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
# y_pred = grid.predict(X_test)
# print(confusion_matrix(y_test, y_pred))
# print('Accuracy of KNN classifier on training set: {:.5f}'.format(grid.score(X_train, y_train)))
# print('Accuracy of KNN classifier on test set: {:.5f}'.format(grid.score(X_test, y_test)))
# print('Accuracy of KNN Classification Report \n', classification_report(y_test, y_pred))

############################################################################################################################################



############################################################################################################################################

from sklearn.linear_model import LogisticRegression

# # logreg = LogisticRegression(penalty='l1', dual=False, C=1, solver='liblinear', max_iter=200, multi_class='ovr')
# logreg = LogisticRegression(dual=False, solver='liblinear', multi_class='ovr')
#
# # dual=[True,False]
# solver = ['liblinear', 'sag']
# max_iter = [20, 50]
# C = [0.1, 1]
# param_grid = dict(max_iter=max_iter, C=C, solver=solver)
# grid = GridSearchCV(estimator=logreg, param_grid=param_grid, cv=10, n_jobs=-1, scoring='accuracy')
# grid_result = grid.fit(X_train, y_train)
# print("Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
# import time
#
# y_pred = grid.predict(X_test)
# print("y_pred using Predict() is ", y_pred)
# print(confusion_matrix(y_test, y_pred))
#
# print('Accuracy of Grid Logistic regression classifier on training set: {:.5f}'.format(grid.score(X_train, y_train)))
# print('Accuracy of Grid Logistic regression classifier on test set: {:.5f}'.format(grid.score(X_test, y_test)))
# # print("Execution time: " + str((time.time() - start_time)) + ' ms')
#
# logreg.fit(X_train, y_train)
# y_pred = logreg.predict(X_test)
# print("y_pred is ", y_pred)
# print(confusion_matrix(y_test, y_pred))
# print('Accuracy of Logistic regression classifier on training set: {:.5f}'.format(logreg.score(X_train, y_train)))
# print('Accuracy of Logistic regression classifier on test set: {:.5f}'.format(logreg.score(X_test, y_test)))
#
# kfold = StratifiedKFold(n_splits=10)
# Scores = cross_val_score(logreg, X, y, cv=kfold, scoring='accuracy')
# print("LogReg Accuracy Scores are \n", Scores)
# print("LogReg Accuracy Scores Mean is \n", Scores.mean())
#
# kfold = StratifiedKFold(n_splits=10)
# Scores = cross_val_score(logreg, X, y, cv=kfold, scoring='roc_auc')
# print("LogReg ROC_AUC Scores are \n", Scores)
# print("LogReg ROC_AUC Scores Mean is \n", Scores.mean())
#
# kfold = StratifiedKFold(n_splits=10)
# Scores = cross_val_score(grid, X, y, cv=kfold, scoring='accuracy')
# print("Grid Accuracy Scores are \n", Scores)
# print("Grid Accuracy Scores Mean is \n", Scores.mean())
#
# kfold = StratifiedKFold(n_splits=10)
# Scores = cross_val_score(grid, X, y, cv=kfold, scoring='roc_auc')
# print("Grid ROC_AUC Scores are \n", Scores)
# print("Grid ROC_AUC Scores Mean is \n", Scores.mean())
#
# print("Logistic Regression Cross Validation Predict \n", cross_val_predict(logreg, X, y, cv=10))

############################################################################################################################################

############################################################################################################################################

# from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
#
# lda = LinearDiscriminantAnalysis()
# lda.fit(X_train, y_train)
# print('Accuracy of LDA classifier on training set: {:.5f}'.format(lda.score(X_train, y_train)))
# print('Accuracy of LDA classifier on test set: {:.5f}'.format(lda.score(X_test, y_test)))
############################################################################################################################################
# from sklearn.naive_bayes import GaussianNB
#
# gnb = GaussianNB()
# gnb.fit(X_train, y_train)
# print('Accuracy of GNB classifier on training set: {:.5f}'.format(gnb.score(X_train, y_train)))
# print('Accuracy of GNB classifier on test set: {:.5f}'.format(gnb.score(X_test, y_test)))
############################################################################################################################################


########################################################################################################################

# y_pred = grid.decision_function(X_test)
# print("y_pred using decision_function() is ", y_pred)
# print(confusion_matrix(y_test, y_pred))

# accuracy = accuracyscore(y_test, y_pred)
# print("Accuracy: %.2f%" % (accuracy * 100.0))


# import sklearn.metrics.accuracy_score

# X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, test_size=0.1, stratify=y) ## try with unbalanced data frame
# X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.3)

# lgbm = LGBMClassifier(objective='multiclass', random_state=5)
# lbg = lgbm.fit(X_train, y_train)
# y_pred = lgbm.predict(X_test)
# print(confusion_matrix(y_test, y_pred))
# print('LBGM classifier on training set: {:.5f}'.format(lbg.score(X_train, y_train)))
# print('LBGM classifier on test set: {:.5f}'.format(lbg.score(X_test, y_test)))
#
# from sklearn.metrics import classification_report
#
# # Print the classification report
# print(classification_report(y_test, y_pred))


# from imblearn.over_sampling import SMOTE
# sm = SMOTE(random_state = 2)
# X_train_res, y_train_res = sm.fit_sample(X_train, y_train.ravel())
# logreg.fit(X_train_res, y_train_res)
# y_pred = logreg.predict(X_test)
# print("y_pred is ", y_pred)
# print(confusion_matrix(y_test, y_pred))
# print('Accuracy of Logistic regression classifier on training set: {:.5f}'.format(logreg.score(X_train, y_train)))
# print('Accuracy of Logistic regression classifier on test set: {:.5f}'.format(logreg.score(X_test, y_test)))


# from sklearn.svm import SVC
# svm = SVC()
# svm.fit(X_train, y_train)
# print('Accuracy of SVM classifier on training set: {:.5f}'.format(svm.score(X_train, y_train)))
# print('Accuracy of SVM classifier on test set: {:.5f}'.format(svm.score(X_test, y_test)))

scores = []
from sklearn.model_selection import KFold

# kf = KFold(n_splits= 10, shuffle=False, random_state=None)
# best_svr = SVR(kernel='rbf')
cv = KFold(n_splits=10, shuffle=False, random_state=None)
# n_folds=5,

# for train_index, test_index in cv.split(X):
#     print("Train Index: ", train_index, "\n")
#     print("Test Index: ", test_index)
#     X_train, X_test, y_train, y_test = X.iloc[train_index], X.iloc[test_index], y.iloc[train_index], y.iloc[test_index]
#     logreg.fit(X_train, y_train)
#     y_pred = logreg.predict(X_test)
#     print("y_pred is ", y_pred)
#     print(confusion_matrix(y_test, y_pred))
#     print('After Cross Validation, Accuracy of Logistic regression classifier on training set: {:.5f}'.format(
#         logreg.score(X_train, y_train)))
#     print('After Cross Validation, Accuracy of Logistic regression classifier on test set: {:.5f}'.format(
#         logreg.score(X_test, y_test)))
#     scores.append(logreg.score(X_test, y_test))
# print(np.mean(scores))
