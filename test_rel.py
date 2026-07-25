# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("C:/Users/Informatica/Downloads/data.csv")
X = df.iloc[0:10,3].values
y = df.iloc[0:10,1].values
mms_x = MinMaxScaler()
mms_y = MinMaxScaler()
X_std = mms_x.fit_transform(X.reshape(-1,1))
y_std = mms_y.fit_transform(y.reshape(-1,1))

y_p1 = X_std - 2
y_p2 = 2*X_std + 5
y_p3 = 0.1*X_std + 0.05

fig, axs = plt.subplots(1,3,figsize=(15,4))
axs[0].scatter(X_std, y_std, color='orange')
axs[0].plot(X_std, y_p1, color='black')
axs[0].set_title("y = X - 2")

axs[1].scatter(X_std, y_std, color='blue')
axs[1].plot(X_std, y_p2, color='black')
axs[1].set_title("y = 2X + 5")

axs[2].scatter(X_std, y_std, color='red')
axs[2].plot(X_std, y_p3, color='black')
axs[2].set_title("y = 0.1X + 0.05")

plt.show()

