import pandas as pd 
import numpy as np 
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split

data = load_breast_cancer()
X = data.data
y = data.target

test_sizes = [0.1,0.15,0.2,0.25,0.3]
neighbors = []

for size in test_sizes:
 X_train,x_test,y_train,y_test = train_test_split(X,y,test_size=size,random_state=42,stratify=y)
 scaler = StandardScaler()
 X_train = scaler.fit_transform(X_train)
 x_test = scaler.transform(x_test)
 for K in range(1):
     knn_model = KNeighborsClassifier(n_neighbors=23)    
     knn_model.fit(X_train,y_train)
     prediction = knn_model.predict(x_test)
     print("test size : ",size ,"score =",accuracy_score(y_test,prediction)) 





