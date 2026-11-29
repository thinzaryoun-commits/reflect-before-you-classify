import argparse
import json

from scipy.stats import binomtest


def mcnemar_exact_pvalue(n_fixed: int, n_broken: int) -> float:
    n_discordant = n_fixed + n_broken
    if n_discordant == 0:
        return 1.0
    return binomtest(n_broken, n_discordant, p=0.5, alternative="two-sided").pvalue


def analyze_file(path: str) -> dict:
    n = 0
    n_pass1_correct = 0
    n_final_correct = 0
    n_fixed = 0
    n_broken = 0

    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            n += 1
            p1 = bool(rec["pass1_correct"])
            pf = bool(rec["final_correct"])
            n_pass1_correct += int(p1)
            n_final_correct += int(pf)
            if (not p1) and pf:
                n_fixed += 1
            elif p1 and (not pf):
                n_broken += 1

    return {
        "file": path,
        "n_eval": n,
        "pass1_accuracy": round(n_pass1_correct / n, 4) if n else None,
        "final_accuracy": round(n_final_correct / n, 4) if n else None,
        "n_fixed": n_fixed,
        "n_broken": n_broken,
        "net_change": n_fixed - n_broken,
        "mcnemar_exact_pvalue": round(mcnemar_exact_pvalue(n_fixed, n_broken), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_jsonl", nargs="+")
    args = ap.parse_args()

    results = [analyze_file(p) for p in args.raw_jsonl]
    for r in results:
        print(json.dumps(r, indent=2))

    if len(results) > 1:
        print("\n--- summary ---")
        for r in results:
            sig = "SIGNIFICANT (p<0.05)" if r["mcnemar_exact_pvalue"] < 0.05 else "not significant"
            print(
                f"{r['file']}: n={r['n_eval']}, "
                f"{r['pass1_accuracy']:.2%} -> {r['final_accuracy']:.2%}, "
                f"fixed={r['n_fixed']} broken={r['n_broken']}, "
                f"McNemar p={r['mcnemar_exact_pvalue']} ({sig})"
            )


if __name__ == "__main__":
    main()
