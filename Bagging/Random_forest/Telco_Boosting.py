import pandas as pd

from sklearn.model_selection import train_test_split 


# import the csv file
data = pd.read_csv("datasets\Telco-Customer-Churn.csv")


# now remove the id column

data.drop(columns=["customerID"],inplace = True)

# finding null values and removing them
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"],errors="coerce") 
data.dropna(subset=["TotalCharges"],inplace=True)

# Label encoding to the non numeric columns

from sklearn.preprocessing import LabelEncoder

for col in data.select_dtypes(include=["str"]).columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    
print(data.info())

# spliting the data 

X = data.drop(["Churn"],axis=1)
y = data["Churn"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

print("training rows",len(X_train))
print("testing rows",len(X_test))

# model training for all 5 models at once

from sklearn.ensemble import AdaBoostClassifier,GradientBoostingClassifier,RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

models = {
    
    
    "AdaBoost" : AdaBoostClassifier(random_state=42),
    "GradientBoost" : GradientBoostingClassifier(random_state=42),
    "RandomForest" : RandomForestClassifier(n_estimators=200,random_state=42),
    "XGBoost" : XGBClassifier(random_state=42),
    "CatBoost" : CatBoostClassifier(random_state=42),
    "Lightgbm" : LGBMClassifier(random_state=42)
}

for name,model in models.items() :

    model.fit(X_train,y_train)
    print(name,"model training completed !")
    
# checking the accuracy score for all models

from sklearn.metrics import accuracy_score

for name,model in models.items():
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test,y_pred)
    print(f"{name}:{accuracy}")