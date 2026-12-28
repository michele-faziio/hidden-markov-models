# Seconda prova: K sequenze da 100 lanci, con K = 1 e K = 100
import random

import numpy as np
from vt import accuratezza, simula, viterbi_training

random.seed(1)

A = np.array([[0.95, 0.05], [0.10, 0.90]])
B = np.array([[0.20, 0.80], [0.90, 0.10]])
pi = np.array([0.5, 0.5])

# Genero 100 sequenze indipendenti di 100 lanci ciascuna
percorsi_veri = []
sequenze = []
for k in range(100):
    z, o = simula(A, B, pi, 100)
    percorsi_veri.append(z)
    sequenze.append(o)

# Frequenza reale degli stati iniziali
inizi_in_0 = 0
for z in percorsi_veri:
    if z[0] == 0:
        inizi_in_0 += 1
print("Stati iniziali reali:",
      inizi_in_0 / 100, (100 - inizi_in_0) / 100)

# Stessa inizializzazione I1 della prima prova
A0 = np.array([[0.6, 0.4], [0.4, 0.6]])
B0 = np.array([[0.4, 0.6], [0.6, 0.4]])
pi0 = np.array([0.5, 0.5])

for K in [1, 100]:
    # uso solo le prime K sequenze
    prime_K = sequenze[:K]
    risultato = viterbi_training(prime_K, A0, B0, pi0)
    A_st, B_st, pi_st, percorsi, storia = risultato

    # accuratezza su tutti i lanci delle K sequenze insieme
    tutti_stimati = []
    tutti_veri = []
    for k in range(K):
        tutti_stimati.extend(percorsi[k])
        tutti_veri.extend(percorsi_veri[k])
    acc = accuratezza(tutti_stimati, tutti_veri)

    print()
    print("K =", K, " iterazioni:", len(storia) - 1,
          " accuratezza:", round(acc, 3))
    print("  A stimata:", np.round(A_st, 3).tolist())
    print("  B stimata:", np.round(B_st, 3).tolist())
    print("  pi stimata:", np.round(pi_st, 2).tolist())
