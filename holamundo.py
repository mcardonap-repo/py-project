# -*- coding: utf-8 -*-
"""
Created on Fri Sep 27 11:33:05 2024

@author: Informatica
"""

def fibonacci2(numero):
    rango = range(numero+1)
    fibo = 0
    for i in rango:
        if i == 0:
            fibo_ant1 = 1
            fibo_ant2 = 0
            fibo = 1
        elif i == 1:
            fibo_ant1 = 1
            fibo_ant2 = 1
            fibo = 1
        else:
            fibo = fibo_ant1 + fibo_ant2
            fibo_ant2 = fibo_ant1
            fibo_ant1 = fibo
    return fibo
        
def fibonacci(numero):
    if numero == 0:
        return 1
    elif numero == 1:
        return 1
    else:
        return fibonacci(numero - 1) + fibonacci(numero - 2)

numero = 50
print('hola mundo')

i = 0
    
while i < numero:
    print('hola mundo')
    i = i + 1
    
if i == numero:
    print('se imprimieron %s hola mundos'%i)

    
print('El fibonacci de %s sin RESCURSIVIDAD es '%numero)
print(fibonacci2(numero))
print('El fibonacci de %s con RECURSIVIDAD es '%numero)
print(fibonacci(numero))