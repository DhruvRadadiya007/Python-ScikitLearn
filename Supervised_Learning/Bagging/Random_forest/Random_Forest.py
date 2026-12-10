import pandas as pd 
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score


data = load_breast_cancer()

df = pd.DataFrame(
    
    
  data.data,
  columns= data.feature_names    
)

df["target"] = data.target

print(df.head())

x = df.drop("target",axis=1)
y = df["target"]

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)

dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(x_train,y_train)
dt_prediction = dt_model.predict(x_test)
dt_accuracy = accuracy_score(y_test,dt_prediction)
print(dt_accuracy)

rf_model = RandomForestClassifier(n_estimators=200,random_state=42,oob_score=True)

rf_model.fit(x_train,y_train)
rf_prediction = rf_model.predict(x_test)

rf_accuracy = accuracy_score(y_test,rf_prediction)

print(rf_accuracy)

importance = pd.DataFrame({
    
    
    "Feature" : x.columns,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(by="Importance",ascending=False)

print(importance.head(10))

print(rf_model.oob_score_)
print(1-rf_model.oob_score_)