#!/usr/bin/env python3
"""T194: the sbase tools (tools/sbase.sh) on the host and on ringzero, command by command.

  sbase_check.py host BIN WORK    run every case below with the wasm builds in BIN under Node.js (tools/wasirun.js,
                                  ringzero's environment), on fixtures in WORK/fix mounted at /t194; writes
                                  WORK/cases.json (exit status and output of each) and WORK/cmds.txt, the ringzero
                                  commands (`!run NAME ARGS`) for tools/boottest.py. Copy WORK/fix to /t194 on the
                                  data disk first (mcopy -s -i DISK WORK/fix ::/t194).
  sbase_check.py score WORK LOG   compare a boottest timed.log of those commands with the host results

The cases run in order on one set of files: the writing ones (sed -i, tar -c, sponge, ed w, uudecode) are read back
by the cases after them."""
import json, os, re, shutil, subprocess, sys

ME = os.path.dirname(os.path.abspath(__file__))

FIX = {
    "a.txt": "alpha beta\nGamma delta\nbeta gamma beta\n\nepsilon 42\nzeta alpha\n",
    "b.txt": "alpha beta\nGamma delta\nbeta gamma\n\nepsilon 42\nzeta alpha\n",
    "words.txt": "the cat sat on the mat\nthe dog\ncat and dog\n",
    "utf8.txt": "caf\u00e9 cr\u00e8me\nna\u00efve\nplain\n",
    "dc.txt": "2 3 + p 10 k 1 3 / p 2 64 ^ p 17 5 % p\n",
    "ed.txt": "2d\n,s/beta/BETA/g\n$a\nadded line\n.\nw /t194/ed-out.txt\nq\n",
    "d/x.c": "int main(void) { return 0; }\n",
    "d/y.h": "#define Y 1\n",
    "d/sub/z.c": "/* z */\n",
    "d/sub/notes.txt": "notes\n",
    "bin.dat": "\x01\x02hello strings\x00\x03\xffxy\x00another line here\x07\n",
}

CASES = [
    "grep beta /t194/a.txt",
    "grep -n -i GAMMA /t194/a.txt",
    "grep -v beta /t194/a.txt",
    "grep -c beta /t194/a.txt /t194/b.txt",
    "grep -E ^(alpha|zeta) /t194/a.txt",
    "grep -w cat /t194/words.txt",
    "grep -F a.b /t194/a.txt",
    "grep -l delta /t194/a.txt /t194/b.txt /t194/words.txt",
    "grep -x plain /t194/utf8.txt",
    "grep caf. /t194/utf8.txt",
    "grep \\(be\\)ta.*\\1 /t194/a.txt",
    "grep -e alpha -e 42 /t194/a.txt",
    "grep nomatch /t194/a.txt",
    "grep beta /t194/missing.txt",
    "sed s/beta/BETA/g /t194/a.txt",
    "sed -n 2,3p /t194/a.txt",
    "sed -e 1d -e $d /t194/a.txt",
    "sed -E s/^([a-z]+)[a-z]*/<\\1>/ /t194/words.txt",
    "sed -n $= /t194/a.txt",
    "sed y/abc/ABC/ /t194/words.txt",
    "sed /^$/d /t194/a.txt",
    "find /t194/d",
    "find /t194/d -name *.c",
    "find /t194/d -type d",
    "find /t194/d -type f -name *.txt",
    "find /t194/d -size -1",
    "ed -s /t194/a.txt < /t194/ed.txt",
    "grep -c . /t194/ed-out.txt",
    "sed -n 1,3p /t194/ed-out.txt",
    "tar -cf /t194/d.tar /t194/d",
    "tar -tf /t194/d.tar",
    "cal 2 2024",
    "cal 9 1752",
    "cmp /t194/a.txt /t194/a.txt",
    "cmp /t194/a.txt /t194/b.txt",
    "cmp -s /t194/a.txt /t194/b.txt",
    "dc < /t194/dc.txt",
    "strings /t194/bin.dat",
    "strings -n 8 /t194/bin.dat",
    "sponge /t194/sp.txt < /t194/b.txt",
    "grep -c a /t194/sp.txt",
    "uuencode /t194/b.txt b.txt",
    "cols < /t194/words.txt",
]


def words(c):
    """the program, its arguments and the stdin file, split as ringzero's !run does it (spaces; `< FILE`)"""
    w, stdin = [], None
    parts = c.split(" ")
    i = 0
    while i < len(parts):
        if parts[i] == "<":
            stdin = parts[i + 1]
            i += 2
            continue
        w.append(parts[i])
        i += 1
    return w, stdin


def host(bindir, work):
    bindir, work = os.path.abspath(bindir), os.path.abspath(work)
    fix = os.path.join(work, "fix")
    shutil.rmtree(fix, ignore_errors=True)
    for name, text in FIX.items():
        p = os.path.join(fix, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(text.encode("latin-1") if name.endswith(".dat") else text.encode())
    run = os.path.join(work, "run")  # the copy the host cases change (the disk gets the pristine fix)
    shutil.rmtree(run, ignore_errors=True)
    shutil.copytree(fix, run)
    cases = []
    for c in CASES:
        w, stdin = words(c)
        guest_in = open(os.path.join(run, stdin[len("/t194/"):]), "rb") if stdin else subprocess.DEVNULL
        p = subprocess.run(["node", "--no-warnings", os.path.join(ME, "wasirun.js"), "--rzenv", "--dir", f"/t194::{run}", "--dir", "/tmp::/tmp",
                            "--argv0", w[0], os.path.join(bindir, w[0] + ".wasm")] + w[1:],
                           stdin=guest_in, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=run)
        cases.append({"cmd": c, "rc": p.returncode, "out": p.stdout.decode(errors="replace")})
    json.dump({"cases": cases}, open(os.path.join(work, "cases.json"), "w"), indent=1)
    with open(os.path.join(work, "cmds.txt"), "w") as f:
        for c in CASES:
            f.write("!run " + c + "\n")
    print(f"{len(cases)} cases, {sum(c['rc'] == 0 for c in cases)} exit 0 on the host")


def score(work, log):
    d = json.load(open(os.path.join(work, "cases.json")))
    lines = [re.sub(r"^\[\s*[\d.]+s\] ?", "", l.rstrip("\n")) for l in open(log, errors="replace")]
    i, same, bad = 0, 0, []
    for c in d["cases"]:
        while i < len(lines) and not re.search(r"ringzero(\[[^\]]*\])?> !run ", lines[i]):
            i += 1
        if i >= len(lines):
            bad.append((c["cmd"], "not run"))
            continue
        i += 1
        out = []
        while i < len(lines) and not lines[i].startswith("[wasm] "):
            if not lines[i].startswith("wt: "):  # the kernel's first-load line for a .cwasm
                out.append(lines[i])
            i += 1
        st = lines[i] if i < len(lines) else ""
        m = re.match(r"\[wasm\] exit (-?\d+) in ", st)
        rc = int(m.group(1)) if m else st
        rout = "\n".join(out).strip("\n")
        # a program's own name in its messages: argv[0] is the bare name on both
        hout = c["out"].strip("\n")
        if rc == c["rc"] and rout == hout:
            same += 1
        else:
            bad.append((c["cmd"], f"host {c['rc']} {hout[:100]!r} / ringzero {rc} {rout[:100]!r}"))
    print(f"{same}/{len(d['cases'])} commands: the same exit status and output on the host and on ringzero")
    for c, why in bad:
        print(f"  differs: {c}: {why}")


if __name__ == "__main__":
    {"host": host, "score": score}[sys.argv[1]](*sys.argv[2:])
