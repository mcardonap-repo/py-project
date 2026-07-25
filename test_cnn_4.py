# -*- coding: utf-8 -*-
"""
Created on Sat May 18 08:14:04 2024

@author: Informatica
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from keras.datasets import cifar10

import matplotlib.pyplot as plt
import numpy as np

(X_ent, y_ent),(X_pru, y_pru) = cifar10.load_data()

columnas = ['Avión', 'Automovil', 'Ave', 'Gato', 'Venado', 
            'Perro', 'Rana', 'Caballo', 'Barco', 'Camión']

y_pru_spp = y_pru

#preprocesamiento
X_ent = X_ent.reshape((50000, 32, 32, 3))
X_pru = X_pru.reshape((10000, 32, 32, 3))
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
modelo.add(layers.Conv2D(32, (3,3), activation='relu', input_shape = (32,32,3)))
modelo.add(layers.MaxPooling2D(pool_size=(2,2), strides=(2,2)))
modelo.add(layers.Conv2D(64, (3,3), activation='relu'))
modelo.add(layers.MaxPooling2D(pool_size=(2,2), strides=(2,2)))
modelo.add(layers.Conv2D(64, (3,3), activation='relu'))
modelo.add(layers.MaxPooling2D(pool_size=(2,2), strides=(2,2)))
modelo.add(layers.Flatten())
modelo.add(layers.Dense(10, activation='softmax'))

print(modelo.summary())

#compilar y entrenar
modelo.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['categorical_accuracy'])
modelo.fit(X_ent, y_ent, batch_size=32, epochs=20, verbose=1)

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
    plt.title(columnas[y_pru_spp[i,0]] + ' - Pred: ' + columnas[np.argmax(res)])
    plt.axis('off')
    x = x + 1
plt.show()
