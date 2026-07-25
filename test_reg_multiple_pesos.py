# -*- coding: utf-8 -*-
"""
Created on Tue Feb  6 14:46:00 2024

@author: Informatica
"""

import itertools

def generate_permutations(elements):
    # Utilizando la función permutations de itertools para generar todas las permutaciones
    permutations = list(itertools.permutations(elements))
    
    # Imprimir las permutaciones generadas
    for perm in permutations:
        print(perm)

# Ejemplo de uso
lista_ejemplo = [1, 2, 3, 4, 5]
generate_permutations(lista_ejemplo)
