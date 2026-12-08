"""Synthetic two-judge merchant-matching simulator (standard library only).

Toy illustration on synthetic data only. Inspired by Huang et al.,
Curating Merchant-Matching Training Data with Two Confidence-Gated Local
LLM Judges (arXiv:2609.33878). Every number here (pool size, rates, noise
levels, skill offsets) is a choice of this toy, not a value from the paper.

Each query has a pool of POOL_SIZE retrieved candidates. The true merchant
is in the pool with probability P_GOLD_IN_POOL. Otherwise the correct answer
is "no match". Each judge either explicitly abstains or selects one candidate
with a confidence score. Both judges share a per-query difficulty and are
drawn to the same look-alike distractor, so their errors are correlated.

All randomness comes from random.Random(seed).random(); normal and integer
draws are built on top of it so results do not depend on library versions.
"""
import math
import random

NONE = -1               # code for "no match" or "abstain"
POOL_SIZE = 5           # retrieved candidates per query (toy choice)
P_GOLD_IN_POOL = 0.7    # share of queries whose true merchant was retrieved
P_SHARED_LOOKALIKE = 0.6  # chance a wrong pick lands on the shared look-alike
JUDGE_SKILLS = (0.0, -0.2)  # small skill gap between the two toy judges


def sigmoid(x):
    """Numerically safe logistic function."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _below(rng, k):
    """Uniform integer in [0, k)."""
    return min(int(rng.random() * k), k - 1)


def _normal(rng):
    """Standard normal draw (Box-Muller, one value per call)."""
    u1 = rng.random()
    u2 = rng.random()
    return math.sqrt(-2.0 * math.log(1.0 - u1)) * math.cos(2.0 * math.pi * u2)


def simulate(n, seed):
    """Return gold labels and raw outputs [(sel, conf), (sel, conf)].

    gold[i] is a candidate index or NONE. For each judge, sel[i] is a
    candidate index or NONE (explicit abstention), and conf[i] is in (0, 1)
    for picks and 0.0 for explicit abstentions.
    """
    rng = random.Random(seed)
    gold, lookalike, difficulty = [], [], []
    for _ in range(n):
        g = _below(rng, POOL_SIZE) if rng.random() < P_GOLD_IN_POOL else NONE
        base = g if g != NONE else 0
        gold.append(g)
        # One look-alike distractor per query (never the gold record).
        lookalike.append((base + 1 + _below(rng, POOL_SIZE - 1)) % POOL_SIZE)
        difficulty.append(_normal(rng))  # shared by both judges

    judges = []
    for skill in JUDGE_SKILLS:
        sel, conf = [], []
        for i in range(n):
            g = gold[i]
            base = g if g != NONE else 0
            # Clarity: how readable the query is for this judge.
            clarity = 1.4 + skill - difficulty[i] + 0.6 * _normal(rng)
            r = rng.random()
            use_shared = rng.random() < P_SHARED_LOOKALIKE
            random_wrong = (base + 1 + _below(rng, POOL_SIZE - 1)) % POOL_SIZE
            wrong = lookalike[i] if use_shared else random_wrong

            if g != NONE:
                # Gold in pool: explicit abstention, correct pick, wrong pick.
                p_abs = 0.5 * sigmoid(-1.5 * (clarity - 0.5))
                p_cor = sigmoid(1.2 * clarity)
                if r < p_abs:
                    s = NONE
                elif r < p_abs + (1.0 - p_abs) * p_cor:
                    s = g
                else:
                    s = wrong
            else:
                # Gold absent: explicit abstention (correct) or a wrong pick.
                s = NONE if r < sigmoid(clarity + 0.2) else wrong

            # Confidence: higher on average for correct picks, noisy for all.
            noise = 0.8 * _normal(rng)
            if s == NONE:
                c = 0.0
            elif s == g:
                c = sigmoid(0.8 * clarity + 1.2 + noise)
            else:
                c = sigmoid(0.8 * clarity - 0.6 + noise)
            sel.append(s)
            conf.append(c)
        judges.append((sel, conf))
    return gold, judges


def gate(sel, conf, tau):
    """Keep a selection only if its confidence is at least tau, else abstain."""
    return [s if (s != NONE and c >= tau) else NONE for s, c in zip(sel, conf)]


def evaluate(gold, judges, tau_sel, tau_abs):
    """Purity, counts and a breakdown of false no-match labels.

    Positive: both gated judges (at tau_sel) pick the same record.
    Negative: both gated judges (at tau_abs) abstain.
    """
    (sa, ca), (sb, cb) = judges
    pa, pb = gate(sa, ca, tau_sel), gate(sb, cb, tau_sel)
    na, nb = gate(sa, ca, tau_abs), gate(sb, cb, tau_abs)

    n_pos = pos_good = n_neg = neg_good = 0
    native = gate_induced = lost_correct = overlap = 0
    for i, g in enumerate(gold):
        pos = pa[i] != NONE and pa[i] == pb[i]
        neg = na[i] == NONE and nb[i] == NONE
        if pos:
            n_pos += 1
            pos_good += int(pa[i] == g)
        if neg:
            n_neg += 1
            neg_good += int(g == NONE)
            if g != NONE:
                if sa[i] == NONE and sb[i] == NONE:
                    # Native: both judges explicitly abstained.
                    native += 1
                else:
                    # Gate-induced: a raw selection was removed by the gate.
                    gate_induced += 1
                    if sa[i] == g or sb[i] == g:
                        lost_correct += 1
        if pos and neg:
            overlap += 1

    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "pos_purity": pos_good / n_pos if n_pos else 0.0,
        "neg_purity": neg_good / n_neg if n_neg else 0.0,
        "false_nm_native": native,
        "false_nm_gate": gate_induced,
        "false_nm_lost_correct": lost_correct,
        "overlap": overlap,
    }
