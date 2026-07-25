# -*- coding: utf-8 -*-
"""
Created on Tue Nov  5 20:06:15 2024

@author: Informatica
"""

def numero_primo(Q):
    if not Q.isdigit():
        return None
    Q = int(Q)
    i = Q - 1
    while i > 1:
        if Q % i == 0:
            return False
        else:
            i = i - 1
    return True

print("Ingrese el numero")
n = input()
#if not n.isdigit():
#    print("Valor no valido")
#else:
if numero_primo(n):
   print("El numero es primo")
elif numero_primo(n) == None:
   print("Valor no valido")
else:    
   print("El numero no es primo")