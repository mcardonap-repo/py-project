# -*- coding: utf-8 -*-
"""
Created on Fri Apr  4 16:37:31 2025

@author: 
Aprendizaje de una funcion lógica OR
"""

import numpy as np
from matplotlib import pyplot as plt

errors = []

X = np.array([[1,1],[1,0],[0,1],[0,0]])
y = np.array([1,1,1,0])


pesos = np.zeros(X.shape[1]+1)

def calcular_prediccion(X, pesos):
    z = X.dot(pesos[1:]) + pesos[0]
    if (z >= 0.0):
        activacion = 1
    else:
        activacion = 0
    return activacion

def entrenar(X, y, pesos, max_iter, tasa_aprendizaje):
    for i in range(max_iter):
        error = 0
        for xi,yi in zip(X, y):
            prediccion = calcular_prediccion(xi, pesos)
            error = yi - prediccion
            actualizacion = tasa_aprendizaje*error
            pesos[1:] += actualizacion * xi
            pesos[0] += actualizacion
        errors.append(error)
    return pesos

pesos = entrenar(X, y, pesos, max_iter=10, tasa_aprendizaje=0.01)
print(pesos)

plt.plot(range(1, len(errors)+1), errors, marker='o')
plt.xlabel('Epocas')
plt.ylabel('Error')
plt.show()

prueba = np.array([[0,0]])
resultado = calcular_prediccion(prueba, pesos)
print('el resultado de 0 o 0 es ', resultado)