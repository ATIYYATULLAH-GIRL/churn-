import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
data=pd.read_csv("Churn Modelling.csv")

print(data.head())
print(data.info())

#feature selection
data.drop(["RowNumber", "CostumerId", "Surname"], axis=1)
print(data.head())

y = data.pop("Exited")  #target
x = data  #independent variables

print(x.shape)
print(y.shape)

x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.8)

#feature scaling
sc = StandardScaler()

x_train = sc.fit_transform(x_train)
x_test = sc.fit_transform(x_train)

lb = LabelEncoder()
data["Gender"] = lb.fit_transform(data["Gender"])
data["Geography"] = lb.fit_transform(data["Geography"])
print(data.head())