#!/usr/bin/env python3
"""T187: T137's training mix with the T187 boot prefix and the C records added.

  t187mix.py OLD_PREFIX.json NEW_PREFIX.json MIX_RZ CC_LORA OUT_RZ [--k 3]

MIX_RZ is T137's ringzero file (t137mix.py output: v2.4 val + v2.4 train x3 + TRAIN v3 ringzero). Every prompt starts
with the old boot prefix (fmt.PREFIX of main); it is replaced by the new one, which is what a fresh `build.py export`
with this kernel's fmt.py renders (render() is PREFIX + the turns). CC_LORA (ccgen.py records, `build.py export`)
already has the new prefix: its train-side records (train.py's 5% id-hash split) are repeated k times, its
validation-side records kept once, as t137mix.py does for v2.4. The foreign file is used as it is."""
import argparse, hashlib, json

ap = argparse.ArgumentParser()
for x in ("old", "new", "mix", "cc", "out"):
    ap.add_argument(x)
ap.add_argument("--k", type=int, default=3)
a = ap.parse_args()
old, new = json.load(open(a.old)), json.load(open(a.new))
is_val = lambda i: int(hashlib.sha1(i.encode()).hexdigest()[:8], 16) % 10000 < 500  # train.py, --val-pct 5
n = nc = 0
with open(a.out, "w") as f:
    for l in open(a.mix):
        r = json.loads(l)
        assert r["prompt"].startswith(old), r["id"]
        r["prompt"] = new + r["prompt"][len(old):]
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n += 1
    cc = [json.loads(l) for l in open(a.cc)]
    assert all(r["prompt"].startswith(new) for r in cc)
    for r in cc:
        for _ in range(1 if is_val(r["id"]) else a.k):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            nc += 1
print(json.dumps({"mix_records": n, "cc_unique": len(cc), "cc_val": sum(is_val(r["id"]) for r in cc), "cc_lines": nc, "k": a.k,
                  "cc_share": round(nc / (n + nc), 4)}))
