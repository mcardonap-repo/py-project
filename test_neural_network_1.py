# -*- coding: utf-8 -*-
"""
Created on Fri Apr 19 22:25:48 2024

@author: Informatica
"""

from keras.datasets import fashion_mnist
from keras.utils import to_categorical
from keras import Sequential
from keras import layers
import matplotlib.pyplot as plt
import numpy as np

(X_ent, y_ent),(X_pru, y_pru) = fashion_mnist.load_data()

columnas = ['Blusa', 'Pantalón', 'Chaqueta', 'Vestido', 
            'Saco', 'Sandalia', 'Sueter', 'Zapatilla', 'Bolso', 'Bota']

"""
plt.figure(figsize=(12,8))
for i in range(15):
    plt.subplot(3, 5, i+1)
    plt.imshow(X_ent[i+20])
    plt.title(columnas[y_ent[i+20]])
    plt.axis('off')
plt.show()
"""
#por si necesitamos la data version antes del preprocesamiento
X_ent_spp = X_ent
X_pru_spp = X_pru
y_ent_spp = y_ent
y_pru_spp = y_pru

#preprocesamiento
X_ent = X_ent.astype('float32')
X_pru = X_pru.astype('float32')
X_ent = X_ent / 255
X_pru = X_pru / 255

#las salidas son un escalar de 0-9
#se codifica en valores canonicos como vector binario
y_ent = to_categorical(y_ent, num_classes=10)
y_pru = to_categorical(y_pru, num_classes=10)

#crear el modelo

modelo = Sequential()

entrada = layers.Input(shape=(28,28))
modelo.add(entrada)
modelo.add(layers.Flatten())
modelo.add(layers.Dense(10, activation='sigmoid'))
modelo.add(layers.Dense(10, activation='softmax'))

print(modelo.summary())

#compilar y entrenar
modelo.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
modelo.fit(X_ent, y_ent, epochs=20, verbose=1)

#evaluamos
perdida, exac = modelo.evaluate(X_pru, y_pru)
print('La exactitud del modelo es: {:.2f}'.format(exac))

#predicciones de varias de las imagenes del split de prueba
plt.figure(figsize=(15,5))
x = 0
for i in [20, 25, 30, 35, 40, 45, 50, 55, 60, 65]:
    plt.subplot(2, 5, x + 1)
    img = X_pru[i]
    plt.imshow(img)
    img = np.expand_dims(img, 0)
    res = modelo.predict(img)
    plt.title(columnas[y_pru_spp[i]] + ' - Pred: ' + columnas[np.argmax(res)])
    plt.axis('off')
    x = x + 1
plt.show()

