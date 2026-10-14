# Paired comparison utilities: bootstrap 95% CI of accuracy delta + McNemar exact test.
# Used by T010/T011/T012 reports. Inputs: two lists of 0/1 correctness keyed identically.
import json
import random


def paired_stats(a, b, n_boot=10000, seed=42):
    assert len(a) == len(b)
    n = len(a)
    wins = sum(1 for x, y in zip(a, b) if x and not y)
    losses = sum(1 for x, y in zip(a, b) if y and not x)
    # McNemar exact (binomial) on discordant pairs
    m = wins + losses
    if m > 0:
        from math import comb
        k = min(wins, losses)
        p_two = sum(comb(m, i) for i in range(0, k + 1)) * 2 / (2 ** m)
        p_two = min(1.0, p_two)
    else:
        p_two = 1.0
    acc_a = sum(a) / n
    acc_b = sum(b) / n
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        ia = [a[rng.randrange(n)] for _ in range(n)]
        ib = [b[rng.randrange(n)] for _ in range(n)]
        deltas.append(sum(ia) / n - sum(ib) / n)
    deltas.sort()
    lo, hi = deltas[int(0.025 * n_boot)], deltas[int(0.975 * n_boot) - 1]
    return {"n": n, "acc_a": acc_a, "acc_b": acc_b, "delta": acc_a - acc_b,
            "ci95": [lo, hi], "mcnemar_p": p_two, "wins": wins, "losses": losses}


def score_rows(eval_jsonl):
    """eval jsonl from evaluate_responses.py -> list of (key, score)."""
    rows = [json.loads(l) for l in open(eval_jsonl)]
    out = {}
    for r in rows:
        key = f"{r.get('doc_id', r.get('input', {}).get('doc_id'))}|{r.get('question', r.get('input', {}).get('question'))}"
        out[key] = r.get("score", r.get("correct", 0))
    return out


if __name__ == "__main__":
    import json, sys
    fa, fb = sys.argv[1], sys.argv[2]
    sa, sb = score_rows(fa), score_rows(fb)
    keys = sorted(set(sa) & set(sb))
    a = [1 if sa[k] else 0 for k in keys]
    b = [1 if sb[k] else 0 for k in keys]
    print(json.dumps(paired_stats(a, b), indent=1))
