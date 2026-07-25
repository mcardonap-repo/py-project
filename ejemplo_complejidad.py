# -*- coding: utf-8 -*-
"""
Created on Thu Mar  7 21:11:33 2024

@author: Miguel Cardona
"""

import numpy as np
import itertools

def generar_permutaciones(lista):
    permutaciones = list(itertools.permutations(lista))
    
    for elemento in permutaciones:
        print(elemento)


lista_ejemplo = np.arange(8)
print(lista_ejemplo)
generar_permutaciones(lista_ejemplo)