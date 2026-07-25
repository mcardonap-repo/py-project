# -*- coding: utf-8 -*-
"""
Created on Fri Mar 28 11:23:14 2025

@author: Informatica
"""

import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
meses = ['Enero', 'Febrero', 'Marzo', 'Abril', 'Mayo', 'Junio', 'Julio', 'Agosto', 'Septiembre', 'Octubre', 'Noviembre', 'Diciembre']

datos = pd.read_csv("data_temp.csv")

T = datos.iloc[:,1].values
M = datos.iloc[:,0].values

# preprocesamiento del dataset
mms_x = MinMaxScaler()
mms_y = MinMaxScaler()

X_std = mms_x.fit_transform(M.reshape(-1,1))
y_std = mms_y.fit_transform(T.reshape(-1,1))

# modelo con hipotesis
y_p1 = -1*X_std + 1
y_p2 = 2*X_std + 5
y_p3 = 0.1*X_std + 0.05

# visualizar ajuste del modelo
fig, axs = plt.subplots(1,3,figsize=(15,4))
axs[0].scatter(X_std, y_std, color = 'orange')
axs[0].plot(X_std, y_p1, color='black')
axs[0].set_title('y = -X + 1')

axs[1].scatter(X_std, y_std, color = 'gray')
axs[1].plot(X_std, y_p2, color='black')
axs[1].set_title('y = 2X + 5')

axs[2].scatter(X_std, y_std, color='green')
axs[2].plot(X_std, y_p3, color='black')
axs[2].set_title('y = 0.1X + 0.05')

plt.show()

#ahora aplicamos regresion lineal de scikit 
rl = LinearRegression()
X = datos.iloc[:,0].values
y = datos.iloc[:,1].values

#preprocesamiento
sc_X = StandardScaler()
sc_y = StandardScaler()
X_std = sc_X.fit_transform(X.reshape(-1,1))
y_std = sc_y.fit_transform(y[:,np.newaxis]).flatten()

#entrenamiento
rl.fit(X_std, y_std)

#evaluacion
print('w0: {:.3f}'.format(rl.intercept_))
print('w1: {:.3f}'.format(rl.coef_[0]))

#prediccion
mes = 1
M_mes = sc_X.transform(np.array([[mes]]))
temp = rl.predict(M_mes)
temp = temp.reshape(-1,1)
temp = sc_y.inverse_transform(temp)
print('Predicción de temperatura:',temp[0,0],'para el mes de', meses[mes-1])
