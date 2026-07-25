# -*- coding: utf-8 -*-
"""
Created on Mon Feb  5 16:49:05 2024

@author: Informatica
"""

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

reg2 = LinearRegression()

#cargamos la data
df = pd.read_csv("data.csv")
X = df[['bedrooms','bathrooms','sqft_living','sqft_lot']].values
y = df['price'].values

#estandarizamos las variables
sc_x = StandardScaler()
sc_y = StandardScaler()
X = sc_x.fit_transform(X)
y = sc_y.fit_transform(y[:, np.newaxis]).flatten()

#separamos los datos de entrenamiento y prueba
X_ent, X_pru, y_ent, y_pru = train_test_split(X, y, test_size=0.2, random_state=1)

reg2.fit(X_ent, y_ent)

print('Intercept: {:.3f}'.format(reg2.intercept_))
print('Coeficientes:', reg2.coef_)

#calculamos la exactitud del modelo
print('Exactitud: {:.3f}'.format(reg2.score(X_pru, y_pru)))
