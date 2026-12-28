# Confronto tra percorso reale e percorso ricostruito.
import numpy as np


def allinea_etichette(z_stimato, z_vero):
    # Scelgo i nomi delle monete che danno piu' accordi.
    # Questo confronto serve solo a valutare il risultato.
    stimato = np.asarray(z_stimato, dtype=int)
    vero = np.asarray(z_vero, dtype=int)
    corretti = np.sum(stimato == vero)
    scambiati = np.sum(1 - stimato == vero)
    if scambiati > corretti:
        return 1 - stimato
    return stimato.copy()


def posizioni_cambi(z):
    cambi = []
    for t in range(1, len(z)):
        if z[t] != z[t - 1]:
            # Primo lancio con la nuova moneta, contando da 1.
            cambi.append((t + 1, int(z[t])))
    return cambi


def confronta_cambi(z_vero, z_stimato, soglia=10):
    # Le etichette dei due percorsi devono essere allineate.
    veri = posizioni_cambi(z_vero)
    stimati = posizioni_cambi(z_stimato)
    n, m = len(veri), len(stimati)
    numero = np.zeros((n + 1, m + 1), dtype=int)
    costo = np.zeros((n + 1, m + 1), dtype=int)
    scelta = np.zeros((n + 1, m + 1), dtype=int)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            # 1. Lascio senza coppia il cambio reale corrente.
            numero[i, j] = numero[i - 1, j]
            costo[i, j] = costo[i - 1, j]
            scelta[i, j] = 1

            # 2. Provo a lasciare senza coppia quello stimato.
            quante = numero[i, j - 1]
            distanza_totale = costo[i, j - 1]
            if (quante > numero[i, j] or
                (quante == numero[i, j] and
                 distanza_totale < costo[i, j])):
                numero[i, j] = quante
                costo[i, j] = distanza_totale
                scelta[i, j] = 2

            # 3. Provo ad associare i due cambi correnti.
            t, stato_vero = veri[i - 1]
            s, stato_stimato = stimati[j - 1]
            distanza = abs(s - t)
            if stato_vero == stato_stimato and distanza <= soglia:
                quante = numero[i - 1, j - 1] + 1
                distanza_totale = costo[i - 1, j - 1] + distanza
                # Piu' coppie; a pari numero, meno distanza.
                # A parita' di entrambi preferisco la coppia.
                if (quante > numero[i, j] or
                    (quante == numero[i, j] and
                     distanza_totale <= costo[i, j])):
                    numero[i, j] = quante
                    costo[i, j] = distanza_totale
                    scelta[i, j] = 3

    # Risalgo nella matrice per recuperare le coppie scelte.
    coppie = []
    i, j = n, m
    while i > 0 and j > 0:
        if scelta[i, j] == 3:
            coppie.append((veri[i - 1][0], stimati[j - 1][0]))
            i -= 1
            j -= 1
        elif scelta[i, j] == 1:
            i -= 1
        else:
            j -= 1
    coppie.reverse()

    totale = 0
    for t, s in coppie:
        totale += abs(s - t)
    abbinati = len(coppie)
    media = None
    if abbinati > 0:
        media = totale / abbinati
    return {
        "reali": n, "stimati": m, "abbinati": abbinati,
        "mancati": n - abbinati, "aggiuntivi": m - abbinati,
        "distanza_media": media,
    }


def righe_allineate(o, z_vero, z_parametri_veri, z_training,
                    inizio=1, fine=120, larghezza=60):
    # Stampo un carattere per lancio: 0/1 per le osservazioni,
    # A/B e a/b per gli stati nascosti.
    righe = []
    for a in range(inizio - 1, min(fine, len(z_vero)), larghezza):
        b = min(a + larghezza, fine, len(z_vero))
        righe.append("Lanci " + str(a + 1) + "-" + str(b))
        for nome, seq, alfabeto in [
            ("Oss.  ", o, "01"),
            ("Reale ", z_vero, "AB"),
            ("V-veri", z_parametri_veri, "ab"),
            ("VT    ", z_training, "ab"),
        ]:
            lettere = "".join(alfabeto[x] for x in seq[a:b])
            righe.append(nome + ": " + lettere)
        righe.append("")
    return "\n".join(righe)
