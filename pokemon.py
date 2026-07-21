import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
import keras
from keras.models import Sequential
from keras.layers import Dense
from sklearn.metrics import accuracy_score

data=pd.read_csv("pokemon_data.csv")

print(data.head())
print(data.info())

#feature selection
data.drop(["attack", "defence", "classification"], axis=1)
print(data.head())

y = data.pop("is_legendary")  #target
x = data  #independent variables

print(x.shape)
print(y.shape)

x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.8)

#feature scaling
sc = StandardScaler()

x_train = sc.fit_transform(x_train)
x_test = sc.fit_transform(x_train)

lb = LabelEncoder()
data["speed"] = lb.fit_transform(data["speed"])
data["against_water"] = lb.fit_transform(data["against_water"])
print(data.head())

model = Sequential()  #create layers sequentially

#input layer + first hidden layer
model.add(Dense(units = 6, kernel_initializer = "he_uniform", activation = "relu", input_dim = 10))

#add the second hidden layer
model.add(Dense(units = 6, kernel_initializer = "he_uniform", activation = "relu"))

#output layer
model.add(Dense(units = 1, kernel_initializer = "glorot_uniform", activation = "sigmoid"))

#compile the model
model.compile(optimizer = "Adamax", loss = "binary_crossentropy", metrics = ["accuracy"])

#train the model
history = model.fit(x_train, y_train, batch_size = 10, epochs = 100)

model.summary()

y_pred = model.predict(x_test)
y_pred = (y_pred > 0.5)
print(y_pred)

score = accuracy_score(y_pred, y_test)
print(score)