# -*- coding: utf-8 -*-
"""
Created on Thu Apr 18 10:00:05 2024

@author: Informatica
"""

import numpy as np
from sklearn.linear_model import Perceptron

errors = []

X = np.array([[1,1], [0,1], [1,0],[0,0]])
y = np.array([1, 1, 1, 0])

ptn = Perceptron(random_state=1, alpha=0.01, max_iter=10)

ptn.fit(X, y)

print("Exactitud del modelo: {:.2f}".format(ptn.score(X, y)))

muestra = np.array([[1,1]])

print("Predicción: {:.2f}".format(ptn.predict(muestra)[0]))

