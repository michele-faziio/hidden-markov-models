# Quarta prova: analizzo e stampo un caso alla volta.
# Esecuzione: python esperimento4.py
import random

import numpy as np
from cambi import allinea_etichette, confronta_cambi, righe_allineate
from vt import accuratezza, simula, viterbi, viterbi_training

pi = np.array([0.5, 0.5])
A0 = np.array([[0.6, 0.4], [0.4, 0.6]])
B0 = np.array([[0.4, 0.6], [0.6, 0.4]])

for q in [0.02, 0.01]:
    A = np.array([[1 - q, q], [q, 1 - q]])
    for p1, p2 in [(0.2, 0.9), (0.5, 0.9), (0.5, 0.75)]:
        # Stesso seme: stesso percorso per le tre coppie.
        random.seed(1)
        B = np.array([[p1, 1 - p1], [p2, 1 - p2]])
        z, o = simula(A, B, pi, 10000)
        z_veri, _ = viterbi(o, A, B, pi)
        A_st, B_st, pi_st, percorsi, storia = viterbi_training(
            [o], A0, B0, pi)
        z_veri = allinea_etichette(z_veri, z)
        z_st = allinea_etichette(percorsi[0], z)

        print("\nq =", q, "monete =", p1, p2)
        print("Iterazioni VT:", len(storia) - 1)
        print("A stimata:", np.round(A_st, 3).tolist())
        print("B stimata:", np.round(B_st, 3).tolist())
        for nome, percorso in [("V-veri", z_veri), ("VT", z_st)]:
            print(nome, "accuratezza =",
                  round(accuratezza(percorso, z), 3))
            for soglia in [5, 10, 20]:
                m = confronta_cambi(z, percorso, soglia)
                media = "--"
                if m["distanza_media"] is not None:
                    media = round(m["distanza_media"], 2)
                print(" soglia", soglia, "- reali", m["reali"],
                      "stimati", m["stimati"],
                      "abbinati", m["abbinati"],
                      "mancati", m["mancati"],
                      "aggiuntivi", m["aggiuntivi"],
                      "distanza media", media)
        print(righe_allineate(o, z, z_veri, z_st, fine=120, larghezza=60))
        if q == 0.02 and (p1, p2) == (0.2, 0.9):
            print("--- PER APPENDICE B ---")
            print(righe_allineate(o, z, z_veri, z_st, fine=1260, larghezza=90))
