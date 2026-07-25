# -*- coding: utf-8 -*-
"""
Created on Tue Oct 22 18:45:14 2024

@author: Informatica
"""

mul = 50
mcr = 10

i = 1

while i <= mcr:
    print('El resultado es ',i,' * ',mul,' es %s'%(mul*i))
    i = i + 1
    
num1 = 7
i = 1
mult = 0


while i <= 30:
    mult = num1 * i
    if (mult % 2) != 0:
        if (mult % 3) != 0:
            print(mult, ' ', 'Este numero no es divisible ni por 2 ni por 3')
        else:
            print(mult,' ','Este numero no es divisible por 2')
    elif (mult % 3) != 0:
        print(mult,' ','Este numero no es divisible por 3')
    else:
        print(mult)
    i = i + 1