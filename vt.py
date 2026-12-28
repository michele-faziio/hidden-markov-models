# Funzioni per il Viterbi Training su un HMM con due monete.
# Stati:   0 = prima moneta, 1 = seconda moneta.
# Simboli: 0 = testa,        1 = croce.
# A e B sono matrici NumPy, pi e' un vettore NumPy.

import random

import numpy as np


def log_sicuro(x):
    # Logaritmo con la convenzione log 0 = -infinito
    # (np.log da' gia' -inf su 0: disattivo solo l'avviso)
    with np.errstate(divide="ignore"):
        return np.log(x)


def estrai(probabilita):
    # Restituisce 0 con probabilita' probabilita[0], altrimenti 1
    if random.random() < probabilita[0]:
        return 0
    return 1


def simula(A, B, pi, T):
    # Genera un percorso nascosto z e T lanci osservati o
    z = []
    o = []
    stato = estrai(pi)
    for t in range(T):
        if t > 0:
            # la nuova moneta dipende solo da quella precedente
            stato = estrai(A[stato])
        z.append(stato)
        # lancio della moneta corrente
        o.append(estrai(B[stato]))
    return z, o


def viterbi(o, A, B, pi):
    # Restituisce il percorso piu' probabile z*
    # e il valore max log P(z, o)
    N = len(pi)
    T = len(o)
    log_A = log_sicuro(A)
    log_B = log_sicuro(B)

    # d[j] contiene d_t(j) per l'istante corrente
    d = log_sicuro(pi) + log_B[:, o[0]]

    # psi[t, j] e' il miglior predecessore di j al tempo t
    psi = np.zeros((T, N), dtype=int)

    for t in range(1, T):
        nuovo_d = np.zeros(N)
        for j in range(N):
            # valori[i] = d_{t-1}(i) + log a_ij, per ogni i
            # (log_A[:, j] e' la colonna j di log A)
            valori = d + log_A[:, j]
            # argmax da' il primo indice del massimo:
            # a parita' resta l'indice minore
            psi[t, j] = np.argmax(valori)
            nuovo_d[j] = np.max(valori) + log_B[j, o[t]]
        d = nuovo_d

    # stato finale migliore, poi risalgo all'indietro con psi
    z = np.zeros(T, dtype=int)
    z[T - 1] = np.argmax(d)
    for t in range(T - 1, 0, -1):
        z[t - 1] = psi[t, z[t]]
    return z, np.max(d)


def ristima(sequenze, percorsi, A, B):
    # Nuovi parametri come frequenze relative
    N, M = B.shape
    K = len(sequenze)

    # n[i, j]: passaggi da i a j
    # m[i, k]: volte in cui lo stato i emette il simbolo k
    # c[i]:    sequenze che iniziano nello stato i
    n = np.zeros((N, N))
    m = np.zeros((N, M))
    c = np.zeros(N)

    for s in range(K):
        o = sequenze[s]
        z = percorsi[s]
        c[z[0]] += 1
        for t in range(len(o)):
            m[z[t], o[t]] += 1
            if t > 0:
                # passaggio dall'istante t-1 all'istante t
                n[z[t - 1], z[t]] += 1

    # parto da copie dei vecchi parametri: se uno stato
    # non compare nel percorso, la sua riga resta invariata
    nuova_A = A.copy()
    nuova_B = B.copy()
    for i in range(N):
        if n[i].sum() > 0:
            nuova_A[i] = n[i] / n[i].sum()
        if m[i].sum() > 0:
            nuova_B[i] = m[i] / m[i].sum()

    nuova_pi = c / K
    return nuova_A, nuova_B, nuova_pi


def viterbi_training(sequenze, A, B, pi, max_iter=100):
    # Alterna decodifica e ristima finche' i percorsi
    # non cambiano piu'. In storia salvo, a ogni
    # iterazione, il valore di J e i parametri usati.
    storia = []
    percorsi_vecchi = None
    for h in range(max_iter):
        # 1) decodifica: un percorso per ogni sequenza;
        #    J e' la somma dei valori di tutte le sequenze
        percorsi = []
        J = 0
        for o in sequenze:
            z, valore = viterbi(o, A, B, pi)
            percorsi.append(z)
            J += valore
        storia.append((J, A, B, pi))

        # percorsi uguali a quelli precedenti: punto fisso
        if percorsi_vecchi is not None:
            uguali = True
            for k in range(len(percorsi)):
                nuovo = percorsi[k]
                vecchio = percorsi_vecchi[k]
                if not np.array_equal(nuovo, vecchio):
                    uguali = False
            if uguali:
                break

        # 2) ristima dei parametri dai percorsi trovati
        A, B, pi = ristima(sequenze, percorsi, A, B)
        percorsi_vecchi = percorsi
    return A, B, pi, percorsi, storia


def log_verosimiglianza(o, A, B, pi):
    # Algoritmo forward: calcola log P(o).
    # A ogni passo divido alpha per la sua somma s, cosi'
    # i numeri non diventano troppo piccoli, e sommo log s.
    # Alla fine la somma dei log s e' proprio log P(o).
    alpha = pi * B[:, o[0]]
    s = alpha.sum()
    risultato = np.log(s)
    alpha = alpha / s

    for t in range(1, len(o)):
        # np.dot(alpha, A)[j] = somma su i di alpha[i] * a_ij
        alpha = np.dot(alpha, A) * B[:, o[t]]
        s = alpha.sum()
        risultato += np.log(s)
        alpha = alpha / s
    return risultato


def accuratezza(z_stimato, z_vero):
    # Frazione di istanti con lo stato ricostruito giusto
    # (il confronto == da' un vettore di True/False
    #  e la somma conta quanti sono True)
    giusti = np.sum(np.array(z_stimato) == np.array(z_vero))
    return int(giusti) / len(z_vero)
