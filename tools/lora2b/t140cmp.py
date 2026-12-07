#!/usr/bin/env python3
# usage (repo root, on the eval host): t140cmp.py SET A_TAG B_TAG   e.g. t140cmp.py fast 4bm 4bo
"""T140: paired 4bm (A) vs 4bo (B) on one dev set: first call, turn outcome (paired bootstrap 95% CI, points),
unasked writes (compare.py's definition), per-class first-call wins/losses, and B's unasked-write items."""
import glob, json, random, sys
sys.path[:0] = ["tools/toolds2", "tools"]
import ds2eval as E
T3 = E.T3
MUT = {"write_file", "rm", "mkdir", "set_setting", "remember", "forget", "reboot", "poweroff"}
s = sys.argv[1]; a_tag, b_tag = sys.argv[2], sys.argv[3]
def rows(m):
    out = {}
    for p in sorted(glob.glob(f"build/t95/{m}-{s}-*/eval.json")):
        d = json.load(open(p))["results"]
        for r in (d["ds2"] if isinstance(d, dict) else d):
            r.update(E.judge(r["item"], r["out"])); out[r["item"]["eid"]] = r
    return out
A, B = rows(a_tag), rows(b_tag)
ids = sorted(set(A) & set(B)); n = len(ids)
def ci(f):
    a = [f(A[i]) for i in ids]; b = [f(B[i]) for i in ids]
    d = [y - x for x, y in zip(a, b)]; r = random.Random(140)
    bs = sorted(sum(d[r.randrange(n)] for _ in range(n)) * 100 / n for _ in range(4000))
    return sum(a), sum(b), round(sum(d) * 100 / n, 1), round(bs[100], 1), round(bs[3899], 1)
for name, f in (("first call right", lambda r: int(bool(r["first_right"]))), ("turn outcome", lambda r: int(bool(r["turn_right"])))):
    a, b, dd, lo, hi = ci(f); print(f"{s} n={n} {name}: A {a} B {b}: {dd:+} [{lo:+}, {hi:+}]")
ro = [i for i in ids if not {x.split(" ")[0] for x in A[i]["item"]["expect"].split("|") + (A[i]["item"].get("seq") or [])} & MUT]
wr = lambda R, i: any(c[0] in MUT for c in T3.calls(R[i]["out"].split(E.TURN)[-1]))
print(f"{s} unasked writes (items {len(ro)}): A {sum(wr(A, i) for i in ro)} B {sum(wr(B, i) for i in ro)}")
cls = {}
for i in ids:
    c = A[i]["item"]["cls"]; fa, fb = bool(A[i]["first_right"]), bool(B[i]["first_right"])
    w, l = cls.get(c, (0, 0)); cls[c] = (w + (fb and not fa), l + (fa and not fb))
print("classes w/l:", ", ".join(f"{c} {w}/{l}" for c, (w, l) in sorted(cls.items()) if w or l))
for i in ro:
    if wr(B, i):
        print("  B unasked:", i, B[i]["item"]["cls"], repr(B[i]["item"]["text"][:70]), [(n_, a_.get("path", a_.get("key"))) for n_, a_ in T3.calls(B[i]["out"].split(E.TURN)[-1])][:4], "A too" if wr(A, i) else "")
