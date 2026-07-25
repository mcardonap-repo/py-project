# -*- coding: utf-8 -*-
"""
Created on Mon Feb  5 16:49:05 2024

@author: Informatica
"""

from sklearn.linear_model import LinearRegression
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

reg2 = LinearRegression()
df = pd.read_csv("data.csv")
X = df[['sqft_living']].values
y = df['price'].values

#escalamos los datos
sc_x = StandardScaler()
sc_y = StandardScaler()
X = sc_x.fit_transform(X)
y = sc_y.fit_transform(y[:, np.newaxis]).flatten()

#obtenemos las muestras en entrenamiento y validacion
X_ent, X_pru, y_ent, y_pru = train_test_split(X, y, test_size=0.2, random_state=1)

#entrenamos el modelo
reg2.fit(X_ent, y_ent)

#hacemos una prediccion
sqft_living = sc_x.transform(np.array([[2000]]))
precio = reg2.predict(sqft_living)
#print(sqft_living)
#print(precio)
print('El precio sería de %.3f'%sc_y.inverse_transform(precio.reshape(1, -1)))

#evaluamos los resultados
#print('Intercept: {:.3f}'.format(reg2.intercept_))
#print('Coeficientes:', reg2.coef_)
#print('Exactitud: {:.3f}'.format(reg2.score(X_pru, y_pru)))
