# Terza prova: monete sempre piu' simili
# Accuratezze dopo allineamento delle etichette;
# parametri e conteggi mantengono le etichette originali.
import random

import numpy as np
from cambi import allinea_etichette
from vt import accuratezza, log_verosimiglianza, simula, viterbi, viterbi_training

A = np.array([[0.95, 0.05], [0.10, 0.90]])
pi = np.array([0.5, 0.5])

# inizializzazione I1
A0 = np.array([[0.6, 0.4], [0.4, 0.6]])
B0 = np.array([[0.4, 0.6], [0.6, 0.4]])

# probabilita' di testa (prima moneta, seconda moneta)
coppie = [(0.2, 0.9), (0.3, 0.8), (0.5, 0.75), (0.45, 0.55)]

for p1, p2 in coppie:
    B = np.array([[p1, 1 - p1], [p2, 1 - p2]])
    # stesso seme per ogni coppia: stesso percorso nascosto
    random.seed(1)
    z, o = simula(A, B, pi, 10000)

    # riferimento con i parametri veri
    z_veri, J_veri = viterbi(o, A, B, pi)
    l_veri = log_verosimiglianza(o, A, B, pi)

    risultato = viterbi_training([o], A0, B0, pi)
    A_st, B_st, pi_st, percorsi, storia = risultato
    z_st = percorsi[0]
    J_st = storia[-1][0]        # J dell'ultima iterazione
    l_st = log_verosimiglianza(o, A_st, B_st, pi_st)

    # quanti lanci sono assegnati alla seconda moneta
    # (z_st == 1 da' True/False, la somma conta i True)
    lanci_stimati = np.sum(z_st == 1)
    lanci_veri = z.count(1)

    print("Monete", p1, "/", p2)
    print("  veri:  J =", round(J_veri, 1),
          " l =", round(l_veri, 1),
          " accuratezza =", round(accuratezza(allinea_etichette(z_veri, z), z), 3))
    print("  stime: J =", round(J_st, 1),
          " l =", round(l_st, 1),
          " accuratezza =", round(accuratezza(allinea_etichette(z_st, z), z), 3))
    print("  lanci nella seconda moneta: stimati", lanci_stimati,
          " veri", lanci_veri)
    print("  A stimata:", np.round(A_st, 3).tolist())
    print("  P(testa) stimate:",
          round(B_st[0, 0], 3), round(B_st[1, 0], 3))
