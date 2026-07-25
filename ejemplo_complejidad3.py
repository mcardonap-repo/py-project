# -*- coding: utf-8 -*-
"""
Editor de Spyder

Este es un archivo temporal.
"""
def factorial(n):
    if n > 1:
        return n*factorial(n-1)
    else:
        return 1

nume = int(input("ingrese numero: "))
print("El factorial de ", nume, " es ", factorial(nume))

