# -*- coding: utf-8 -*-
"""
Created on Thu Oct 31 19:34:51 2024

@author: Angel Cardona
Leccion03
"""

def prueba_palindromo(P):
    P = P.replace(" ","")
    P = P.replace(".","")
    P = P.lower()
    i = 0 
    j = len(P)-1
    while i < (len(P)/2 + 1):
        if P[i] == P[j]:
            i = i + 1
            j = j - 1
        else:
            return False
    return True

print("Ingrese la palabra")
p = input()
if prueba_palindromo(p):
    print("La palabra",p,"es palindroma.")
else:
    print("La palabra",p,"no es palindroma.")
    
