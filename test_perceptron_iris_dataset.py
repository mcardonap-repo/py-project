# -*- coding: utf-8 -*-
"""
Created on Fri Apr 19 14:04:20 2024
perceptron simple con scikit para dos clases de flores
@author: Informatica
"""

from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Perceptron

import numpy as np
import matplotlib.pyplot as plt

#cargamos el dataset de tipos de flor
iris = datasets.load_iris()
X = iris.data
y = iris.target

#dos clases de flor, por medio del ancho del sepalo y longitud del petalo
X = X[0:100, [1,2]]
y = y[0:100]

print(X)
print(y)

#preprocesamiento
sc_x = StandardScaler()
sc_y = StandardScaler()
X = sc_x.fit_transform(X)
y = sc_y.fit_transform(y[:, np.newaxis]).flatten()

#obtenemos las muestras en entrenamiento y validacion
X_ent, X_pru, y_ent, y_pru = train_test_split(X, y, test_size=0.2, random_state=1)

pct = Perceptron(random_state=1, alpha=0.01, max_iter=10)

#entrenamos el modelo
pct.fit(X_ent, y_ent)

#evaluamos el modelo
exactitud = pct.score(X_pru, y_pru)
print('Exactitud del modelo {:.2f}'.format(exactitud))

#probamos una prediccion
muestra = np.array([[3, 5]])
muestra = sc_x.transform(muestra)
print(muestra)
if(pct.predict(muestra) > 0):
    print("La flor es una iris versicolor")
else:
    print("La flor es una iris setosa")

#entendiendo con graficas
plt.scatter(X[:50,0], X[:50,1], color='red', marker='o', label='setosa')
plt.scatter(X[50:100, 0], X[50:100, 1], color='blue', marker='x', label='versicolor')
plt.xlabel('Ancho de sepalo')
plt.ylabel('Longitud de petalo')
plt.legend(loc='upper left')
plt.show()
