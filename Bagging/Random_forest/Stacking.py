import pandas as pd
from sklearn.model_selection import train_test_split 
from sklearn.ensemble import GradientBoostingClassifier,RandomForestClassifier,StackingClassifier
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score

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

# model training 

base_model = [
    
    ("rf",RandomForestClassifier(n_estimators=100,random_state=42)),
    ("gb",GradientBoostingClassifier(random_state=42)),
    ("lr",LogisticRegression())
    
]

stack_model = StackingClassifier(estimators=base_model,final_estimator=LogisticRegression())

stack_model.fit(X_train,y_train)

y_pred = stack_model.predict(X_test)
accuracy = accuracy_score(y_test,y_pred)
print("accuracy = ", accuracy)

