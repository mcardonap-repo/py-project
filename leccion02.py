# -*- coding: utf-8 -*-
"""
Created on Thu Oct 24 20:10:27 2024

@author: Informatica
"""

def ordenar_burbuja(A):
    i = 0
    while i < len(A) - 1:
        j = i + 1
        while j < len(A):
            if A[j] < A[i]:
                temp = A[i]
                A[i] = A[j]
                A[j] = temp
            j = j + 1
        i = i + 1
    return A

B = [4, 1, 15, 9, 2, 11, 23, 3, 15, 7]
print(ordenar_burbuja(B))
B.sort()
print(B)
        
        