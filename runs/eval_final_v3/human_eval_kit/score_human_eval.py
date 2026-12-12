"""Compute blind human clinical evaluation win rates, inter-rater Kappa, and Human-vs-Gemma-3 agreement."""
import csv, json, math, sys
from collections import Counter
from pathlib import Path

def cohen_kappa(a, b):
    n = len(a)
    if n == 0: return 0.0
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[k]/n) * (cb[k]/n) for k in set(ca) | set(cb))
    return (po - pe) / max(1e-9, 1.0 - pe)

def exact_binom_p(w, l):
    n = w + l
    if n == 0: return 1.0
    k = min(w, l)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0
    return min(1.0, p)

def main():
    if len(sys.argv) < 2:
        print("Usage: python score_human_eval.py rater1.csv [rater2.csv ...]")
        sys.exit(1)
    key = {r["item_id"]: r for r in json.loads((Path(__file__).parent / "SECRET_ANSWER_KEY.json").read_text(encoding="utf-8"))}
    raters = []
    for fn in sys.argv[1:]:
        votes = {}
        with open(fn, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                v = row["winner_A_B_TIE"].strip().upper()
                if v in ("A", "B", "TIE"):
                    votes[row["item_id"]] = v
        raters.append(votes)

    common = sorted(set.intersection(*(set(r) for r in raters)) & set(key))
    print(f"Annotated common items: {len(common)}/{len(key)}")
    if len(raters) >= 2:
        for i in range(len(raters)):
            for j in range(i + 1, len(raters)):
                k = cohen_kappa([raters[i][x] for x in common], [raters[j][x] for x in common])
                print(f"Inter-rater Cohen's kappa (R{i+1} vs R{j+1}): {k:.4f}")

    # Majority vote per item
    maj = {}
    for iid in common:
        c = Counter(r[iid] for r in raters)
        top, cnt = c.most_common(1)[0]
        maj[iid] = top if cnt > len(raters) / 2 else "TIE"

    # Human vs Gemma-3 agreement (strict & decisive-only)
    h_vec = [maj[i] for i in common]
    g_vec = [key[i]["gemma_blind_winner"] for i in common]
    strict_agr = sum(x == y for x, y in zip(h_vec, g_vec)) / max(1, len(common))
    dec_pairs = [(x, y) for x, y in zip(h_vec, g_vec) if x != "TIE" and y != "TIE"]
    dec_agr = sum(x == y for x, y in dec_pairs) / max(1, len(dec_pairs))
    print(f"Human Majority vs Gemma-3-12B-IT: strict_agree={strict_agr*100:.1f}% | decisive_agree={dec_agr*100:.1f}% (n_dec={len(dec_pairs)}) | kappa={cohen_kappa(h_vec, g_vec):.4f}")

    by_m = {}
    for iid in common:
        m = key[iid]["matchup"]
        v = maj[iid]
        x_is_a = key[iid]["x_is_a"]
        mapped = "TIE" if v == "TIE" else ("X" if (v == "A") == x_is_a else "Y")
        by_m.setdefault(m, Counter())[mapped] += 1
    print("\nPer-Matchup Unblinded Human Results (X = our v3 method):")
    for m, cnt in sorted(by_m.items()):
        w, t, l = cnt["X"], cnt["TIE"], cnt["Y"]
        dec = w / max(1, w + l) * 100
        print(f"  {m:24s} | W={w:2d} T={t:2d} L={l:2d} | dec={dec:5.1f}% | p={exact_binom_p(w, l):.4f}")

if __name__ == "__main__":
    main()
