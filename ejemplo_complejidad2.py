# -*- coding: utf-8 -*-
"""
Created on Thu Mar  6 12:26:59 2025

@author: Informatica
"""

def fibonacci(numero):
    if numero == 1:
        return 1
    elif numero == 0:
        return 1
    else:
        return fibonacci(numero-1) + fibonacci(numero-2)

print("Ingrese el numero para determinar el Fibonacci: ")
fibo = int(input())
fibo1 = fibonacci(fibo)
fibo2 = fibonacci(fibo-1)
print("el Fibonacci es ", fibonacci(fibo))
print("La razón aurea es {:.3f}".format(fibo1/fibo2))
         