# -*- coding: utf-8 -*-
"""
Created on Fri Apr 19 22:25:48 2024

@author: Informatica
"""

from keras.datasets import cifar10
from keras.utils import to_categorical
from keras import Sequential
from keras import layers
import matplotlib.pyplot as plt
import numpy as np

(X_ent, y_ent),(X_pru, y_pru) = cifar10.load_data()

columnas = ['Avión', 'Automovil', 'Ave', 'Gato', 'Venado', 
            'Perro', 'Rana', 'Caballo', 'Barco', 'Camión']

#por si necesitamos la data version antes del preprocesamiento
#X_ent_spp = X_ent
#X_pru_spp = X_pru
#y_ent_spp = y_ent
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
modelo.add(layers.Flatten(input_shape=(28,28)))
modelo.add(layers.Dense(10, activation='relu'))
modelo.add(layers.Dense(10, activation='relu'))
modelo.add(layers.Dense(10, activation='softmax'))

print(modelo.summary())

#compilar y entrenar
modelo.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
modelo.fit(X_ent, y_ent, epochs=15, verbose=1)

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

