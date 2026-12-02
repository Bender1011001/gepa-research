"""Paired comparison of two harness result tags: python research/compare.py baseline e1"""
import json, math, os, sys
H = os.path.dirname(os.path.abspath(__file__))
def load(tag):
    return {(r["task"], r["seed"]): r["test"] for r in json.load(open(os.path.join(H, "results", f"{tag}.json")))["runs"]}
a, b = load(sys.argv[1]), load(sys.argv[2])
keys = sorted(set(a) & set(b))
d = [b[k] - a[k] for k in keys]
m = sum(d) / len(d)
sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1)) if len(d) > 1 else 0
t = m / (sd / math.sqrt(len(d))) if sd > 0 else float("inf") * (1 if m > 0 else -1)
for k in keys:
    print(f"  {k[0]:7s} seed={k[1]}  {a[k]:.3f} -> {b[k]:.3f}  ({b[k]-a[k]:+.3f})")
for task in sorted({k[0] for k in keys}):
    print(f"  {task}: {sum(a[k] for k in keys if k[0]==task)/sum(1 for k in keys if k[0]==task):.4f} -> "
          f"{sum(b[k] for k in keys if k[0]==task)/sum(1 for k in keys if k[0]==task):.4f}")
wins = sum(x > 0 for x in d)
print(f"mean {sum(a[k] for k in keys)/len(keys):.4f} -> {sum(b[k] for k in keys)/len(keys):.4f}  delta={m:+.4f}  paired t={t:.2f}  wins={wins}/{len(d)}")
print("DECISION:", "KEEP" if (m >= 0.015 and t >= 1.5) else "REVERT")
