# -*- coding: utf-8 -*-
"""
Editor de Spyder

Este es un archivo temporal.
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import numpy as np

datos = pd.read_csv("data_temp.csv")

# datos del conjunto (todos los datos)
X = datos.iloc[:, 0].values  # mes
y = datos.iloc[:, 1].values  # temperatura

# preprocesamiento del dataset
mms_x = MinMaxScaler()
mms_y = MinMaxScaler()

X_std = mms_x.fit_transform(X.reshape(-1, 1))
y_std = mms_y.fit_transform(y.reshape(-1, 1))

# Función para calcular MSE
def calcular_mse(y_real, y_pred):
    return mean_squared_error(y_real, y_pred)

# Iteración para encontrar el mejor modelo
mejor_mse = float('inf')
mejor_w1 = 0
mejor_w0 = 0

for w1 in np.arange(-5, 5, 0.1):
    for w0 in np.arange(-5, 5, 0.1):
        y_pred_std = w1 * X_std + w0
        mse = calcular_mse(y_std, y_pred_std)
        if mse < mejor_mse:
            mejor_mse = mse
            mejor_w1 = w1
            mejor_w0 = w0

# Desnormalizar los coeficientes
mejor_w1_original = mejor_w1 * (mms_y.data_max_[0] - mms_y.data_min_[0]) / (mms_x.data_max_[0] - mms_x.data_min_[0])
mejor_w0_original = mms_y.data_min_[0] + mejor_w0 * (mms_y.data_max_[0] - mms_y.data_min_[0]) - mejor_w1_original * mms_x.data_min_[0]

# Predicción para febrero (mes 2)
mes_febrero_std = mms_x.transform(np.array([[2]]))
prediccion_febrero_std = mejor_w1 * mes_febrero_std + mejor_w0
prediccion_febrero_original = mms_y.inverse_transform(prediccion_febrero_std)

# Resultados
print(f"Mejor MSE: {mejor_mse}")
print(f"Mejor w1: {mejor_w1_original}")
print(f"Mejor w0: {mejor_w0_original}")
print(f"Predicción para febrero: {prediccion_febrero_original[0][0]}")

# Visualización del mejor modelo con la ecuación
y_pred_mejor = mejor_w1 * X_std + mejor_w0
plt.scatter(X_std, y_std, color='blue')
plt.plot(X_std, y_pred_mejor, color='red', label=f'y = {mejor_w1_original:.2f}x + {mejor_w0_original:.2f}')
plt.title('Mejor Modelo de Regresión Lineal')
plt.xlabel('Mes (estandarizado)')
plt.ylabel('Temperatura (estandarizada)')
plt.legend()  # Agregar la leyenda para mostrar la ecuación
plt.show()