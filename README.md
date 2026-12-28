# Hidden Markov Models and Viterbi Training

[Undergraduate thesis (PDF, Italian)](thesis.pdf) · Michele Fazio · Sapienza University of Rome · 2025/2026

Imagine observing heads and tails without knowing which of two biased coins was tossed each time. How accurately can we recover the coin sequence and locate the switches?

[vt.py](vt.py) simulates observations, computes the scaled forward likelihood and decodes the most probable path in log space. Viterbi Training alternates decoding and parameter updates. [cambi.py](cambi.py) matches estimated switches to true switches using dynamic programming.

## Reproduce the experiments

From the repository root, run

```bash
python -m pip install -r requirements.txt
python esperimento1.py
python esperimento2.py
python esperimento3.py
python esperimento4.py
```

| Script | Question | Example outcome |
| --- | --- | --- |
| 1 | Does initialization matter? | Two starting points give 92.8% and 83.2% decoding accuracy on the same sequence. |
| 2 | How do multiple sequences affect estimation? | With 100 sequences of 100 tosses, the estimated initial distribution is (0.60, 0.40). |
| 3 | What happens when emissions overlap? | At heads probabilities 0.45 and 0.55, training assigns every toss to one state. |
| 4 | Can accurate decoding miss switches? | At a 2% switch probability and heads probabilities 0.2 and 0.9, training matches 165 of 199 switches within 10 tosses. |

These are fixed-seed simulations. Accuracy measures reconstruction on the simulated data used for training. The results describe these runs and do not estimate variability across seeds.
