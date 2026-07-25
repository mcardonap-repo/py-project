# -*- coding: utf-8 -*-
"""
Created on Mon Nov 11 19:21:31 2024

@author: Informatica
"""

def funcion_euclides(A, B):
    res = A % B
    while res != 0:
        A = B
        B = res
        res = A % B
    return B

print("Ingrese primer numero")
a = int(input())
print("Ingrese segundo numero")
b = int(input())
print("EL MCD de",a,"y",b,"es",funcion_euclides(a, b))



    