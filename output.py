Python 3.14.5 (tags/v3.14.5:5607950, May 10 2026, 10:43:50) [MSC v.1944 64 bit (AMD64)] on win32
Enter "help" below or click "Help" above for more information.

= RESTART: C:\Users\Vinothini\Desktop\deathon intern\task3\PREDICTIVE CUSTOMER CHURN CLASSIFIER.py
First 5 rows:
   customerID  gender  SeniorCitizen  ... MonthlyCharges TotalCharges  Churn
0  7590-VHVEG  Female              0  ...          29.85        29.85     No
1  5575-GNVDE    Male              0  ...          56.95       1889.5     No
2  3668-QPYBK    Male              0  ...          53.85       108.15    Yes
3  7795-CFOCW    Male              0  ...          42.30      1840.75     No
4  9237-HQITU  Female              0  ...          70.70       151.65    Yes

[5 rows x 21 columns]

Dataset shape:
(7043, 21)

Dataset information:
<class 'pandas.DataFrame'>
RangeIndex: 7043 entries, 0 to 7042
Data columns (total 21 columns):
 #   Column            Non-Null Count  Dtype  
---  ------            --------------  -----  
 0   customerID        7043 non-null   str    
 1   gender            7043 non-null   str    
 2   SeniorCitizen     7043 non-null   int64  
 3   Partner           7043 non-null   str    
 4   Dependents        7043 non-null   str    
 5   tenure            7043 non-null   int64  
 6   PhoneService      7043 non-null   str    
 7   MultipleLines     7043 non-null   str    
 8   InternetService   7043 non-null   str    
 9   OnlineSecurity    7043 non-null   str    
 10  OnlineBackup      7043 non-null   str    
 11  DeviceProtection  7043 non-null   str    
 12  TechSupport       7043 non-null   str    
 13  StreamingTV       7043 non-null   str    
 14  StreamingMovies   7043 non-null   str    
 15  Contract          7043 non-null   str    
 16  PaperlessBilling  7043 non-null   str    
 17  PaymentMethod     7043 non-null   str    
 18  MonthlyCharges    7043 non-null   float64
 19  TotalCharges      7043 non-null   str    
 20  Churn             7043 non-null   str    
dtypes: float64(1), int64(2), str(18)
memory usage: 1.9 MB
None

Missing values:
customerID          0
gender              0
SeniorCitizen       0
Partner             0
Dependents          0
tenure              0
PhoneService        0
MultipleLines       0
InternetService     0
OnlineSecurity      0
OnlineBackup        0
DeviceProtection    0
TechSupport         0
StreamingTV         0
StreamingMovies     0
Contract            0
PaperlessBilling    0
PaymentMethod       0
MonthlyCharges      0
TotalCharges        0
Churn               0
dtype: int64

Cleaned dataset shape:
(7043, 20)

Churn distribution:
Churn
0    5174
1    1869
Name: count, dtype: int64

Training shape: (5634, 19)
Testing shape: (1409, 19)

Numerical features:
['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']

Categorical features:
['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod']

CROSS VALIDATION RESULTS

Training: Random Forest
ROC-AUC scores: [0.82823686 0.83373494 0.84329791]
Mean ROC-AUC: 0.8351

Training: XGBoost
ROC-AUC scores: [0.83639849 0.83991037 0.85665312]
Mean ROC-AUC: 0.8443

Fitting: Random Forest

Classification Report:
              precision    recall  f1-score   support

           0       0.87      0.81      0.84      1035
           1       0.55      0.65      0.60       374

    accuracy                           0.77      1409
   macro avg       0.71      0.73      0.72      1409
weighted avg       0.78      0.77      0.77      1409


Fitting: XGBoost

Classification Report:
              precision    recall  f1-score   support

           0       0.87      0.83      0.85      1035
           1       0.58      0.65      0.61       374

    accuracy                           0.78      1409
   macro avg       0.72      0.74      0.73      1409
weighted avg       0.79      0.78      0.79      1409


MODEL PERFORMANCE COMPARISON
           Model  Accuracy  Precision  Recall  F1 Score  ROC-AUC
0  Random Forest    0.7686     0.5548  0.6497    0.5985   0.8325
1        XGBoost    0.7814     0.5782  0.6524    0.6131   0.8418

 Random Forest - TOP 10 FEATURES
                                Feature  Importance
36         cat__Contract_Month-to-month    0.112587
1                           num__tenure    0.093083
18               cat__OnlineSecurity_No    0.079615
3                     num__TotalCharges    0.073644
43  cat__PaymentMethod_Electronic check    0.060694
2                   num__MonthlyCharges    0.058197
38               cat__Contract_Two year    0.055204
27                  cat__TechSupport_No    0.053152
16     cat__InternetService_Fiber optic    0.035606
21                 cat__OnlineBackup_No    0.024765

 XGBoost - TOP 10 FEATURES
                                Feature  Importance
36         cat__Contract_Month-to-month    0.265842
18               cat__OnlineSecurity_No    0.094081
16     cat__InternetService_Fiber optic    0.058368
43  cat__PaymentMethod_Electronic check    0.047863
27                  cat__TechSupport_No    0.046397
38               cat__Contract_Two year    0.036098
39             cat__PaperlessBilling_No    0.027996
35             cat__StreamingMovies_Yes    0.024526
21                 cat__OnlineBackup_No    0.024368
40            cat__PaperlessBilling_Yes    0.023710

BEST MODEL: XGBoost
BEST ROC-AUC: 0.8418
Target achieved: ROC-AUC is above 80%.

CUSTOMER CHURN CLASSIFICATION COMPLETED!
