# -*- coding: utf-8 -*-
"""
Created on Fri Mar 28 10:56:48 2025

@author: Informatica
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

datos = pd.read_csv("data.csv")

# datos del conjunto
X = datos.iloc[:10,4].values
y = datos.iloc[:10,1].values

# preprocesamiento del dataset
mms_x = MinMaxScaler()
mms_y = MinMaxScaler()

X_std = mms_x.fit_transform(X.reshape(-1,1))
y_std = mms_y.fit_transform(y.reshape(-1,1))

# modelo con hipotesis
y_p1 = X_std - 2
y_p2 = 2*X_std + 5
y_p3 = 0.1*X_std + 0.05

# visualizar ajuste del modelo
fig, axs = plt.subplots(1,3,figsize=(15,4))
axs[0].scatter(X_std, y_std, color = 'orange')
axs[0].plot(X_std, y_p1, color='black')
axs[0].set_title('y = X - 2')

axs[1].scatter(X_std, y_std, color = 'gray')
axs[1].plot(X_std, y_p2, color='black')
axs[1].set_title('y = 2X + 5')

axs[2].scatter(X_std, y_std, color='green')
axs[2].plot(X_std, y_p3, color='black')
axs[2].set_title('y = 0.1X + 0.05')

plt.show()

                                             