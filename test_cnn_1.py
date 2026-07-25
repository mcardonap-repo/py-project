# -*- coding: utf-8 -*-
"""
Created on Sat May 18 08:14:04 2024

@author: Informatica
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from keras.datasets import fashion_mnist

import matplotlib.pyplot as plt
import numpy as np

(X_ent, y_ent),(X_pru, y_pru) = fashion_mnist.load_data()

columnas = ['Blusa', 'Pantalón', 'Chaqueta', 'Vestido', 
            'Saco', 'Sandalia', 'Sueter', 'Zapatilla', 'Bolso', 'Bota']

#por si necesitamos la data version antes del preprocesamiento
X_ent_spp = X_ent
X_pru_spp = X_pru
y_ent_spp = y_ent
y_pru_spp = y_pru

#preprocesamiento
X_ent = X_ent.reshape((60000, 28, 28, 1))
X_pru = X_pru.reshape((10000, 28, 28, 1))
X_ent = X_ent.astype('float32')
X_pru = X_pru.astype('float32')
X_ent = X_ent / 255.0
X_pru = X_pru / 255.0

#las salidas son un escalar de 0-9
#se codifica en valores canonicos como vector binario
y_ent = tf.keras.utils.to_categorical(y_ent, num_classes=10)
y_pru = tf.keras.utils.to_categorical(y_pru, num_classes=10)

#procesamos la red convolucional

modelo = models.Sequential()
modelo.add(layers.Conv2D(32, (3,3), activation='relu', input_shape = (28,28,1)))
modelo.add(layers.MaxPooling2D(pool_size=(2,2), strides=(2,2)))
modelo.add(layers.Conv2D(64, (3,3), activation='relu'))
modelo.add(layers.MaxPooling2D(pool_size=(2,2), strides=(2,2)))
modelo.add(layers.Flatten())
modelo.add(layers.Dense(10, activation='softmax'))

print(modelo.summary())

#compilar y entrenar
modelo.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
modelo.fit(X_ent, y_ent, batch_size=32, epochs=8, verbose=1, validation_split=0.2)

#evaluamos
perdida, exac = modelo.evaluate(X_pru, y_pru, verbose=1)
print('La exactitud del modelo es: {:.2f}'.format(exac))
print('La perdida del modelo es: {:.2f}'.format(perdida))


#predicciones de varias de las imagenes del split de prueba

plt.figure(figsize=(15,5))
x = 0
aleatorio = np.random.randint(100, 1000, 10)
for i in aleatorio:
    plt.subplot(2, 5, x + 1)
    img = X_pru[i]
    plt.imshow(img)
    img = np.expand_dims(img, 0)
    res = modelo.predict(img)
    plt.title(columnas[y_pru_spp[i]] + ' - Pred: ' + columnas[np.argmax(res)])
    plt.axis('off')
    x = x + 1
plt.show()

