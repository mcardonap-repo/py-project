# -*- coding: utf-8 -*-
"""
Created on Fri Apr 19 13:59:54 2024

@author: Informatica
"""

import numpy as np
from matplotlib import pyplot as plt

errors = []

X = np.array([[1,1], [0,1], [1,0],[0,0]])
y = np.array([1, 1, 1, 0])

#inicializar los pesos
pesos = np.zeros(X.shape[1] + 1)

def obtener_entrada_red(x, pesos):
    prediccion = x.dot(pesos[1:]) + pesos[0]
    return prediccion

def calcular_prediccion(X, pesos):
    z = obtener_entrada_red(X, pesos)
    if(z>=0.0):
        activacion = 1
    else:
        activacion = 0
    return activacion

#el metodo implementa el algoritmo del descenso de gradiente
def entrenar(X, y, pesos, max_iter, tasa_aprendizaje):
    for i in range(max_iter):
        error = 0
        for xi,yi in zip(X, y):
            prediccion = calcular_prediccion(xi, pesos)
            error = yi - prediccion
            actualizacion = tasa_aprendizaje * error
            pesos[1:] += actualizacion * xi
            pesos[0] += actualizacion 
        errors.append(error)
    return pesos

pesos = entrenar(X, y, pesos, max_iter = 10, tasa_aprendizaje = 0.01)

plt.plot(range(1, len(errors)+1), errors, marker='o')
plt.xlabel('Epocas')
plt.ylabel('Errores')
plt.show()

muestra = np.array([1,0])
p = calcular_prediccion(muestra, pesos)
print("Prediccion de la muestra: {:.0f}".format(p))
