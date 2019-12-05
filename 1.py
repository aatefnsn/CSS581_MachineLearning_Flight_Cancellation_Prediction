import pandas as pd
#import numpy as np
from sklearn import preprocessing
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, confusion_matrix
import matplotlib.pyplot as plt
plt.rc("font", size=14)
#from sklearn.linear_model import LogisticRegression
#from sklearn.model_selection import train_test_split
import seaborn as sns
sns.set(style="white")
sns.set(style="whitegrid", color_codes=True)
import os
import glob
os.chdir(r"C:\Users\ahmed_nada\Desktop\CSS 581 -  Machine Learning\Project\Data for Project\On Time Data\hoytick-fy-2017-q-2-ontime-flight-data-for-domestic-us-flights")
from typing import List
pd.set_option('display.max_rows', 500)
pd.set_option('display.max_columns', 500)
pd.set_option('display.width', 1000)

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

mylist = []
extension = 'csv'
all_filenames = [i for i in glob.glob('*.{}'.format(extension))]
for f in all_filenames:
    #for chunk in pd.read_csv(f, sep=',', chunksize=20000):
    for chunk in pd.read_csv(f, sep=',', chunksize=20000, dtype={'CancellationCode': str}):
        chunk.drop(['CancellationCode',  'FlightDate',  'UniqueCarrier',  'Carrier',  'TailNum',  'OriginAirportSeqID', 'OriginCityMarketID',  'OriginCityName',  'OriginStateFips' ,  'OriginStateName' ,  'OriginWac' ,  'DestAirportSeqID' ,  'DestCityMarketID' ,  'DestCityName' ,  'DestStateFips' ,  'DestStateName' ,  'DestWac' ,  'DepTime' ,  'DepDelay' ,  'DepDelayMinutes' ,  'DepDel15' ,  'DepartureDelayGroups' ,  'TaxiOut' ,  'WheelsOff' ,  'WheelsOn' ,  'TaxiIn' ,  'ArrTime' ,  'ArrDelay' ,  'ArrDelayMinutes' ,  'ArrDel15' ,  'ArrivalDelayGroups' ,  'Diverted' ,  'ActualElapsedTime' ,  'Flights'], axis=1, inplace=True)
        chunk = optimize(chunk, [])
        mylist.append(chunk)

data = pd.concat(mylist, axis=0)
del mylist
#data.info()
#data = optimize(data, [])
# dat = data.loc[data['Cancelled'] == 1]
# print(dat.shape)
le = preprocessing.LabelEncoder()
data['Origin'] = le.fit_transform(data['Origin'])
data['OriginState'] = le.fit_transform(data['OriginState'])
data['Dest'] = le.fit_transform(data['Dest'])
data['DestState'] = le.fit_transform(data['DestState'])
data['DepTimeBlk'] = le.fit_transform(data['DepTimeBlk'])
data['ArrTimeBlk'] = le.fit_transform(data['ArrTimeBlk'])
data = optimize(data, [])
#data.to_pickle(data)
#data.info()
#data_preserve = data
#data2 = data.sample(n=900000, weights='Cancelled', replace = True)
mylist2 = []
data2A = data.loc[data['Cancelled'] == 1]
print(data2A.shape)
mylist2.append(data2A)
data2B = data.loc[data['Cancelled'] == 0]
print(data2B.shape)
data2B = data2B.sample(n=90000)
print(data2B.shape)
mylist2.append(data2B)
data2 = pd.concat(mylist2)
del mylist2
#print("Data 2 after concat \n", data2)
#print(data2.shape)
print(data2.info())
#data2 = data.sample(n=900000)
print("Data Shape is ", data2.shape)
#print("Data Matrix\n", data2)
#print("Columns are ", data2.columns)
#print("Cancelled Column\n",data2.loc[:, "Cancelled"])
print("Total cancelled flights in sample", data2['Cancelled'].sum())
print("Cancellation counts\n", data2['Cancelled'].value_counts())
sns.countplot(x='Cancelled', data=data2, palette='hls')
#plt.show()
print(data2.head())
#print(data2.loc[:,"FlightDate"])

count_no_cancel = len(data2[data2['Cancelled'] == 0])
count_cancel = len(data2[data2['Cancelled'] == 1])
percentage_of_no_cancel = count_no_cancel/(count_no_cancel+count_cancel)
print("percentage of no cancellation is", percentage_of_no_cancel*100)
percentage_of_cancel = count_cancel/(count_no_cancel+count_cancel)
print("percentage of cancellation", percentage_of_cancel*100)


print(data2.groupby('Cancelled').mean())
print(data2.groupby('AirlineID').mean()) #sum/count
print(data2.groupby('AirlineID').count())

table = pd.crosstab(data2.AirlineID,data2.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of AirlineID vs Cancellations')
plt.xlabel('AirlineID')
plt.ylabel('Proportion of Cancellations')
plt.savefig('AirlineID_vs_Cancellation_stack')
#plt.show()

table = pd.crosstab(data2.OriginAirportID,data2.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of OriginAirportID vs Cancellations')
plt.xlabel('OriginAirportID')
plt.ylabel('Proportion of Cancellations')
plt.savefig('OriginAirportID_vs_Cancellation_stack')
#plt.show()

table = pd.crosstab(data2.DayOfWeek,data2.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of Day of Week vs Cancellations')
plt.xlabel('Day of Week')
plt.ylabel('Proportion of Cancellations')
plt.savefig('Day_Of_Week_vs_Cancellation_stack')
#plt.show()

table = pd.crosstab(data2.DayofMonth,data2.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of Day Of Month vs Cancellations')
plt.xlabel('Day Of Month')
plt.ylabel('Proportion of Cancellations')
plt.savefig('Day_Of_Month_vs_Cancellation_stack')
#plt.show()

table = pd.crosstab(data2.Month,data2.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of Month vs Cancellations')
plt.xlabel('Month')
plt.ylabel('Proportion of Cancellations')
plt.savefig('Month_vs_Cancellation_stack')
#plt.show()

table = pd.crosstab(data2.DestAirportID,data2.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of DestAirportID vs Cancellations')
plt.xlabel('DestAirportID')
plt.ylabel('Proportion of Cancellations')
plt.savefig('DestAirportID_vs_Cancellation_stack')
#plt.show()

table = pd.crosstab(data2.Quarter,data2.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of Quarter vs Cancellations')
plt.xlabel('Quarter')
plt.ylabel('Proportion of Cancellations')
plt.savefig('Quarter_vs_Cancellation_stack')
#plt.show()

table = pd.crosstab(data2.Origin,data2.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of Origin vs Cancellations')
plt.xlabel('Origin')
plt.ylabel('Proportion of Cancellations')
plt.savefig('Origin_vs_Cancellation_stack')
#plt.show()

table = pd.crosstab(data2.OriginState,data2.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of OriginState vs Cancellations')
plt.xlabel('OriginState')
plt.ylabel('Proportion of Cancellations')
plt.savefig('OriginState_vs_Cancellation_stack')
#plt.show()

table = pd.crosstab(data2.DestState,data2.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of DestState vs Cancellations')
plt.xlabel('DestState')
plt.ylabel('Proportion of Cancellations')
plt.savefig('DestState_vs_Cancellation_stack')
#plt.show()

table = pd.crosstab(data2.DepTimeBlk,data2.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of DepTimeBlk vs Cancellations')
plt.xlabel('DepTimeBlk')
plt.ylabel('Proportion of Cancellations')
plt.savefig('DepTimeBlk_vs_Cancellation_stack')
#plt.show()

table = pd.crosstab(data2.DistanceGroup,data2.Cancelled)
table.div(table.sum(1).astype(float), axis=0).plot(kind='bar', stacked=True)
plt.title('Stacked Bar Chart of DistanceGroup vs Cancellations')
plt.xlabel('DistanceGroup')
plt.ylabel('Proportion of Cancellations')
plt.savefig('DepTimeBlk_vs_Cancellation_stack')
#plt.show()

#print(data2.isna().any())
#data2 = data2.sample(n=1000000)
y= data2.loc[:, "Cancelled"]
print("Data Shape before drop is ", data2.shape)
X = data2.drop(['Cancelled'], axis=1)
X = X.drop(['CRSElapsedTime'], axis=1)
X = X.drop(['AirTime'], axis=1)
#print(data2.isna().any())
print("Data Shape after drop is ", data2.shape)
print("X Shape after drop is ", X.shape)
print("y shape is ", y.shape)
#X = optimize(X, [])
#y = optimize(y, [])
print(y)

from sklearn.model_selection import train_test_split
#X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, test_size=0.1, stratify=y)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

from sklearn.linear_model import LogisticRegression
logreg = LogisticRegression()
logreg.fit(X_train, y_train)
y_pred = logreg.predict(X_test)
print("y_pred is ", y_pred)
print(confusion_matrix(y_test, y_pred))
print('Accuracy of Logistic regression classifier on training set: {:.5f}'.format(logreg.score(X_train, y_train)))
print('Accuracy of Logistic regression classifier on test set: {:.5f}'.format(logreg.score(X_test, y_test)))

y = data2A.loc[:, "Cancelled"]
X = data2A.drop(['Cancelled'], axis=1)
X = X.drop(['CRSElapsedTime'], axis=1)
X = X.drop(['AirTime'], axis=1)
#X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
y_pred = logreg.predict(X)
print("y_pred is for all cancelled flights ", y_pred)
print(confusion_matrix(y, y_pred))
#print('All cancelled flights, Accuracy of Logistic regression classifier on training set: {:.5f}'.format(logreg.score(X_train, y_train)))
#print('All cancelled flights, Accuracy of Logistic regression classifier on test set: {:.5f}'.format(logreg.score(X_test, y_test)))

# from sklearn.tree import DecisionTreeClassifier
# clf = DecisionTreeClassifier().fit(X_train, y_train)
# print('Accuracy of Decision Tree classifier on training set: {:.5f}'.format(clf.score(X_train, y_train)))
# print('Accuracy of Decision Tree classifier on test set: {:.5f}'.format(clf.score(X_test, y_test)))

# from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
# lda = LinearDiscriminantAnalysis()
# lda.fit(X_train, y_train)
# print('Accuracy of LDA classifier on training set: {:.5f}'.format(lda.score(X_train, y_train)))
# print('Accuracy of LDA classifier on test set: {:.5f}'.format(lda.score(X_test, y_test)))
#
# from sklearn.naive_bayes import GaussianNB
# gnb = GaussianNB()
# gnb.fit(X_train, y_train)
# print('Accuracy of GNB classifier on training set: {:.5f}'.format(gnb.score(X_train, y_train)))
# print('Accuracy of GNB classifier on test set: {:.5f}'.format(gnb.score(X_test, y_test)))
#
# # from sklearn.svm import SVC
# # svm = SVC()
# # svm.fit(X_train, y_train)
# # print('Accuracy of SVM classifier on training set: {:.5f}'.format(svm.score(X_train, y_train)))
# # print('Accuracy of SVM classifier on test set: {:.5f}'.format(svm.score(X_test, y_test)))
#
# from sklearn.neighbors import KNeighborsClassifier
# knn = KNeighborsClassifier()
# knn.fit(X_train, y_train)
# print('Accuracy of K-NN classifier on training set: {:.5f}'.format(knn.score(X_train, y_train)))
# print('Accuracy of K-NN classifier on test set: {:.5f}'.format(knn.score(X_test, y_test)))

data3 = data.sample(n=1100000)

count_no_cancel = len(data3[data3['Cancelled'] == 0])
count_cancel = len(data3[data3['Cancelled'] == 1])
percentage_of_no_cancel = count_no_cancel/(count_no_cancel+count_cancel)
print("percentage of no cancellation is", percentage_of_no_cancel*100)
percentage_of_cancel = count_cancel/(count_no_cancel+count_cancel)
print("percentage of cancellation", percentage_of_cancel*100)

print(data3.groupby('Cancelled').mean())
print(data3.groupby('AirlineID').mean()) #sum/count
print(data3.groupby('AirlineID').count())
y= data3.loc[:, "Cancelled"]
X = data3.drop(['Cancelled'], axis=1)
X = X.drop(['CRSElapsedTime'], axis=1)
X = X.drop(['AirTime'], axis=1)
X = X.drop(['DayOfWeek'], axis=1)
X = X.drop(['Quarter'], axis=1)
X = X.drop(['DepTimeBlk'], axis=1)

print("X Shape after drop is ", X.shape)
print("y shape is ", y.shape)
print(y)


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

from sklearn.linear_model import LogisticRegression
logreg = LogisticRegression()
logreg.fit(X_train, y_train)
y_pred = logreg.predict(X_test)
print("y_pred is ", y_pred)
print(confusion_matrix(y_test, y_pred))
print('Accuracy of Logistic regression classifier on training set: {:.5f}'.format(logreg.score(X_train, y_train)))
print('Accuracy of Logistic regression classifier on test set: {:.5f}'.format(logreg.score(X_test, y_test)))

# from sklearn.tree import DecisionTreeClassifier
# clf = DecisionTreeClassifier().fit(X_train, y_train)
# print('Accuracy of Decision Tree classifier on training set: {:.5f}'.format(clf.score(X_train, y_train)))
# print('Accuracy of Decision Tree classifier on test set: {:.5f}'.format(clf.score(X_test, y_test)))

data4 = data.sample(n=100000)
y= data4.loc[:, "Cancelled"]
data4 = optimize(data4, [])
X = data4.drop(['Cancelled'], axis=1)
X = X.drop(['CRSElapsedTime'], axis=1)
X = X.drop(['AirTime'], axis=1)
X = X.drop(['DayOfWeek'], axis=1)
X = X.drop(['Quarter'], axis=1)
X = X.drop(['DepTimeBlk'], axis=1)
X = optimize(X, [])
pca = PCA(n_components=10)
pca.fit(X)
data_PCA = pca.fit_transform(X)
print("data_pca shape is ", data_PCA.shape)

#from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(data_PCA, y, random_state=0)
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#from sklearn.linear_model import LogisticRegression
logreg = LogisticRegression()
logreg.fit(X_train, y_train)
y_pred = logreg.predict(X_test)
print("y_pred is ", y_pred)
print(confusion_matrix(y_test, y_pred))
print('After PCA, Accuracy of Logistic regression classifier on training set: {:.5f}'.format(logreg.score(X_train, y_train)))
print('After PCA, Accuracy of Logistic regression classifier on test set: {:.5f}'.format(logreg.score(X_test, y_test)))

#############################################################################################################################################################################################################################
# chunk.drop(['FlightDate'], axis=1, inplace=True)
# chunk.drop(['UniqueCarrier'], axis=1, inplace=True)
# chunk.drop(['Carrier'], axis=1, inplace=True)
# chunk.drop(['TailNum'], axis=1, inplace=True)
# chunk.drop(['OriginAirportSeqID'], axis=1, inplace=True)
# chunk.drop(['OriginCityMarketID'], axis=1, inplace=True)
# chunk.drop(['OriginCityName'], axis=1, inplace=True)
# chunk.drop(['OriginStateFips'], axis=1, inplace=True)
# chunk.drop(['OriginStateName'], axis=1, inplace=True)
# chunk.drop(['OriginWac'], axis=1, inplace=True)
# chunk.drop(['DestAirportSeqID'], axis=1, inplace=True)
# chunk.drop(['DestCityMarketID'], axis=1, inplace=True)
# chunk.drop(['DestCityName'], axis=1, inplace=True)
# chunk.drop(['DestStateFips'], axis=1, inplace=True)
# chunk.drop(['DestStateName'], axis=1, inplace=True)
# chunk.drop(['DestWac'], axis=1, inplace=True)
# chunk.drop(['DepTime'], axis=1, inplace=True)
# chunk.drop(['DepDelay'], axis=1, inplace=True)
# chunk.drop(['DepDelayMinutes'], axis=1, inplace=True)
# chunk.drop(['DepDel15'], axis=1, inplace=True)
# chunk.drop(['DepartureDelayGroups'], axis=1, inplace=True)
# chunk.drop(['TaxiOut'], axis=1, inplace=True)
# chunk.drop(['WheelsOff'], axis=1, inplace=True)
# chunk.drop(['WheelsOn'], axis=1, inplace=True)
# chunk.drop(['TaxiIn'], axis=1, inplace=True)
# chunk.drop(['ArrTime'], axis=1, inplace=True)
# chunk.drop(['ArrDelay'], axis=1, inplace=True)
# chunk.drop(['ArrDelayMinutes'], axis=1, inplace=True)
# chunk.drop(['ArrDel15'], axis=1, inplace=True)
# chunk.drop(['ArrivalDelayGroups'], axis=1, inplace=True)
# chunk.drop(['Diverted'], axis=1, inplace=True)
# chunk.drop(['ActualElapsedTime'], axis=1, inplace=True)
# chunk.drop(['Flights'], axis=1, inplace=True)

# chunk = chunk.sample(frac = 0.2, weights='Cancelled', replace=True)
 #chunk.columns = ['SampleID','Year', 'Quarter', 'Month', 'DayofMonth', 'DayOfWeek', 'FlightDate', 'UniqueCarrier', 'AirlineID', 'Carrier', 'TailNum', 'FlightNum', 'OriginAirportID', 'OriginAirportSeqID', 'OriginCityMarketID', 'Origin', 'OriginCityName', 'OriginState', 'OriginStateFips', 'OriginStateName', 'OriginWac', 'DestAirportID', 'DestAirportSeqID', 'DestCityMarketID', 'Dest', 'DestCityName', 'DestState', 'DestStateFips', 'DestStateName', 'DestWac', 'CRSDepTime', 'DepTime', 'DepDelay', 'DepDelayMinutes', 'DepDel15', 'DepartureDelayGroups', 'DepTimeBlk', 'TaxiOut', 'WheelsOff', 'WheelsOn', 'TaxiIn', 'CRSArrTime', 'ArrTime', 'ArrDelay', 'ArrDelayMinutes', 'ArrDel15', 'ArrivalDelayGroups', 'ArrTimeBlk', 'Cancelled', 'CancellationCode', 'Diverted', 'CRSElapsedTime', 'ActualElapsedTime', 'AirTime', 'Flights', 'Distance', 'DistanceGroup']
#for chunk in  pd.read_csv('On_Time_On_Time_Performance_2017_4.csv', sep=',', chunksize=20000, dtype= {'CancellationCode': str}):
#for chunk in pd.read_csv('On_Time_On_Time_Performance_2017_5.csv', sep=',', chunksize=20000):
# print(np.any(np.isnan(X_train)))
# print(np.where(np.isnan(X_train)))
#np.nan_to_num(X_train)
#np.nan_to_num(y_train)
#X_train = X_train.reset_index()

# def clean_dataset(df):
# #     assert isinstance(df, pd.DataFrame), "df needs to be a pd.DataFrame"
# #     df.dropna(inplace=True)
# #     indices_to_keep = ~df.isin([np.nan, np.inf, -np.inf]).any(1)
# #     return df[indices_to_keep].astype(np.float64)
# # X = clean_dataset(X)

#data = data.dropna()
#usecols = ['Year']
#dtype = {'ArrTimeBlk': str}

# import csv
# with open('On_Time_On_Time_Performance_2017_4.csv', 'rb') as f:
#     reader = csv.reader(f)
#     data_as_list = list(reader)
#
# print(data_as_list)

# !/usr/bin/env python
# Downloads some of the OnTime flights database
# pylint: disable=invalid-name,missing-docstring

# import os
# import subprocess
#
#
# def execute_command(command):
#     """Executes the specified command using a shell"""
#     print(command)
#     exitcode = subprocess.call(command, shell=True)
#     if exitcode != 0:
#         print("Exit code returned:", exitcode)
#         exit(exitcode)
#
#
# def canonical_name(year, month):
#     return "On_Time_On_Time_Performance_" + str(year) + "_" + str(month)
#
#
# def download(startyear, startmonth, endyear, endmonth):
#     months = (endyear - startyear) * 12 + endmonth - startmonth + 1
#     if months < 0:
#         print("Illegal time range")
#     for i in range(0, months):
#         inMonths = startyear * 12 + startmonth + i - 1
#         year = inMonths / 12
#         month = (inMonths % 12) + 1
#         basename = "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_" \
#                    + str(year) \
#                    + "_" + str(month)
#         canonical = canonical_name(year, month)
#         if not os.path.exists(canonical + ".csv.gz"):
#             filename = basename + ".zip"
#             url = "https://transtats.bts.gov/PREZIP/" + filename
#             execute_command("cd C:\Program Files (x86)\GnuWin32\hin")
#             execute_command("sed.exe " + url)
#             execute_command("unzip -o " + filename)
#             os.unlink(filename)
#             os.unlink("readme.html")
#             actualname = basename.replace("1987_present", "(1987_present)")
#             os.rename(actualname + ".csv", canonical + ".csv")
#             execute_command("gzip " + canonical + ".csv")
#         else:
#             print("Already having " + basename)
#
#
# def main():
#     download(2018, 1, 2018, 2)
#
#
# if __name__ == "__main__":
#     main()

# data = pd.read_csv("On_Time_On_Time_Performance_2017_4.csv", low_memory=False)
# # usecols=['Year']
# # dtype={'Year': int}
# # print (data.shape)
# # data.head()
# # print(data)
#
# # import csv
# # with open("On_Time_On_Time_Performance_2017_4.csv", 'r') as f:
# #    data = list(csv.reader(f, delimiter=","))
# #    dtype = {'FlightDate': np.datetime64}
# # import numpy as np
# # flights = np.array(data[1:])