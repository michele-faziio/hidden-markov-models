# Prima prova: una sequenza di 10000 lanci,
# due inizializzazioni diverse.
import random

import numpy as np
from vt import accuratezza, log_verosimiglianza, simula, viterbi, viterbi_training

random.seed(1)

# Modello vero (colonne di B: testa, croce)
A = np.array([[0.95, 0.05], [0.10, 0.90]])
B = np.array([[0.20, 0.80], [0.90, 0.10]])
pi = np.array([0.5, 0.5])
z, o = simula(A, B, pi, 10000)

# Riferimento: Viterbi con i parametri veri
z_veri, J_veri = viterbi(o, A, B, pi)
l_veri = log_verosimiglianza(o, A, B, pi)
print("Parametri veri: J =", round(J_veri, 1),
      " l =", round(l_veri, 1),
      " accuratezza =", round(accuratezza(z_veri, z), 3))

# Le due inizializzazioni: (A iniziale, B iniziale)
I1 = ([[0.6, 0.4], [0.4, 0.6]], [[0.4, 0.6], [0.6, 0.4]])
I2 = ([[0.5, 0.5], [0.5, 0.5]], [[0.45, 0.55], [0.55, 0.45]])
inizializzazioni = [("I1", I1), ("I2", I2)]

for nome, (A0, B0) in inizializzazioni:
    A0 = np.array(A0)
    B0 = np.array(B0)
    pi0 = np.array([0.5, 0.5])
    risultato = viterbi_training([o], A0, B0, pi0)
    A_st, B_st, pi_st, percorsi, storia = risultato

    print()
    print(nome, "- iterazioni:", len(storia) - 1,
          " accuratezza:", round(accuratezza(percorsi[0], z), 3))

    # andamento di J e della log-verosimiglianza l
    for h in range(len(storia)):
        J, A_h, B_h, pi_h = storia[h]
        l = log_verosimiglianza(o, A_h, B_h, pi_h)
        print("  h =", h, " J =", round(J, 1),
              " l =", round(l, 1))

    print("  A stimata:", np.round(A_st, 3).tolist())
    print("  B stimata:", np.round(B_st, 3).tolist())
    print("  pi stimata:", pi_st.tolist())
