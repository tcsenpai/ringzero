#!/usr/bin/env python3
"""T184: XCC's own wcc test suite, run by cc.wasm on the host (wasmtime) and replayed on ringzero.

  xcc_tests.py record XCC WORK WASMTIME   run XCC's wasm tests (tests/test.sh, the example tests, valtest, dvaltest,
                                          fvaltest, libsrc's libc tests) on a copy of the XCC tree XCC (built: cc.wasm,
                                          include, lib) with cc.wasm as the compiler, everything under wasmtime.
                                          Every compile and run is recorded in WORK/cases.json with its result, and
                                          the harness's own verdict per test. Paths are made absolute under /xcc, so
                                          the same command lines work on ringzero.
  xcc_tests.py stage WORK                 WORK/disk: the files to copy to the data disk (/xcc: the tree, /x: the
                                          sources piped to the compiler, /x/null: empty stdin), WORK/cmds.txt: the
                                          ringzero commands (`!run cc ...`, `!run /xcc/...wasm ...`)
  xcc_tests.py score WORK LOG [PPM]       compare a boottest timed.log of those commands with the host results;
                                          PPM: the mandelbrot output copied back from the disk
  xcc_tests.py selfhost XCC [ROOT]        the ringzero commands that build XCC's wcc with cc.wasm (XCC's own
                                          wcc-self-hosting rule, from `make -n`), for the XCC tree copied to ROOT
                                          (default /usr/src/xcc): one `!run cc -c` per file, then the link to
                                          ROOT/gen3cc.wasm
The harness copy is patched only to write each test's name and verdict to the record (begin_test, end_test)."""
import base64, json, os, re, shlex, shutil, subprocess, sys

ME = os.path.abspath(__file__)


def absarg(cwd, a):
    """a relative path that exists (from cwd), made absolute under /xcc"""
    return "/xcc/" + os.path.normpath(os.path.join(cwd, a)) if not a.startswith("/") else a


def guest(work, args):
    """a compiler or program command line with its paths absolute under /xcc (cwd relative to WORK/xcc)"""
    cwd = os.path.relpath(os.getcwd(), os.path.join(work, "xcc"))
    out, nxt = [], None
    for a in args:
        if nxt:
            out.append(absarg(cwd, a)); nxt = None; continue
        if a in ("-o", "-I"):
            out.append(a); nxt = a; continue
        if a.startswith("-o") or (a.startswith("-I") and len(a) > 2):
            out.append(a[:2] + absarg(cwd, a[2:])); continue
        if not a.startswith("-") and os.path.exists(a):
            out.append(absarg(cwd, a)); continue
        out.append(a)
    return out


def wt(work):
    w = json.load(open(os.path.join(work, "env.json")))
    x = os.path.join(work, "xcc")
    return [w["wasmtime"], "run", "-W", "exceptions=y", f"--dir={x}::/xcc", f"--dir={x}/include::/usr/include", f"--dir={x}/lib::/usr/lib",
            "--dir=/tmp::/tmp"], x


def log_case(work, c):
    cur = open(os.path.join(work, "current")).read().strip() if os.path.exists(os.path.join(work, "current")) else "?"
    c["test"] = cur
    with open(os.path.join(work, "cases.jsonl"), "a") as f:
        f.write(json.dumps(c) + "\n")


def wrap_cc(work, args):
    base, x = wt(work)
    g = guest(work, args)
    stdin = sys.stdin.buffer.read() if "-" in args else b""
    p = subprocess.run(base + [os.path.join(x, "cc.wasm")] + g, input=stdin, capture_output=True)
    sys.stdout.buffer.write(p.stdout); sys.stderr.buffer.write(p.stderr)
    log_case(work, {"kind": "cc", "args": g, "stdin": base64.b64encode(stdin).decode() if "-" in args else None, "rc": p.returncode})
    return p.returncode


def wrap_run(work, args):
    base, x = wt(work)
    args = [a for a in args if not a.startswith("--dir") and not a.startswith("--mapdir")]
    g = guest(work, args)
    # "." of a run is the test's directory on the host, / on ringzero: only the mandelbrot output depends on it
    p = subprocess.run(base + ["--dir=.::.", args[0]] + g[1:], stdin=subprocess.DEVNULL, capture_output=True)
    sys.stdout.buffer.write(p.stdout); sys.stderr.buffer.write(p.stderr)
    log_case(work, {"kind": "run", "args": g, "rc": p.returncode, "out": p.stdout.decode(errors="replace")})
    return p.returncode


def record(xcc, work, wasmtime):
    work = os.path.abspath(work)
    shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
    shutil.copytree(xcc, os.path.join(work, "xcc"), symlinks=True)
    x = os.path.join(work, "xcc")
    json.dump({"wasmtime": os.path.abspath(wasmtime)}, open(os.path.join(work, "env.json"), "w"))
    os.makedirs(os.path.join(work, "bin"))
    for n in ("cc", "run"):
        p = os.path.join(work, "bin", n)
        open(p, "w").write(f'#!/bin/sh\nexec python3 "{ME}" {n} "{work}" "$@"\n'); os.chmod(p, 0o755)
    shutil.copy(os.path.join(work, "bin", "run"), os.path.join(x, "tool", "runwasi"))
    # the harness reports each test to the record: name at begin_test, verdict at end_test
    ts = os.path.join(x, "tests", "test_sub.sh")
    s = open(ts).read()
    s = s.replace('  local title="$1"\n  TEST_COUNT=$((TEST_COUNT + 1))',
                  f'  local title="$1"\n  TEST_COUNT=$((TEST_COUNT + 1))\n  echo "$SUITE_NAME $TEST_COUNT: $title" > "{work}/current"', 1)
    s = s.replace('function end_test() {\n  local err="$1"',
                  f'function end_test() {{\n  local err="$1"\n  printf "%s\\t%s\\n" "$(cat "{work}/current")" "$err" >> "{work}/verdicts.tsv"', 1)
    open(ts, "w").write(s)
    cc = os.path.join(work, "bin", "cc")
    env = dict(os.environ)
    for d, tgt in [("tests", "test-wcc-sh"), ("tests", "test-wcc-examples")]:
        subprocess.run(["make", "-C", os.path.join(x, d), f"WCC={cc}", tgt], env=env)
    # one make target = one test, verdict = make's status
    for d, tgt in [("tests", f"test-wcc-{t}") for t in ("valtest", "dvaltest", "fvaltest")] + \
                  [("libsrc", f"test-wcc-{t[:-7]}") for t in sorted(os.listdir(os.path.join(x, "libsrc", "tests"))) if t.endswith("_test.c")]:
        name = f"{d}/{tgt}"
        open(os.path.join(work, "current"), "w").write(name)
        r = subprocess.run(["make", "-C", os.path.join(x, d), f"WCC={cc}", tgt], env=env)
        with open(os.path.join(work, "verdicts.tsv"), "a") as f:
            f.write(f"{name}\t{'' if r.returncode == 0 else 'make failed'}\n")
    cases = [json.loads(l) for l in open(os.path.join(work, "cases.jsonl"))]
    verdicts = [l.rstrip("\n").split("\t", 1) for l in open(os.path.join(work, "verdicts.tsv"))]
    json.dump({"cases": cases, "verdicts": verdicts}, open(os.path.join(work, "cases.json"), "w"), indent=0)
    ok = sum(1 for _, e in verdicts if not e)
    print(f"host: {ok}/{len(verdicts)} tests pass, {len(cases)} compiles and runs recorded")


def q(a):
    """one word for ringzero's command-line splitter (wasm::split): plain, or quoted"""
    if a and re.fullmatch(r"[A-Za-z0-9_./=+,:@%-]+", a):
        return a
    if "'" not in a:
        return "'" + a + "'"
    return '"' + a.replace("\\", "\\\\").replace('"', '\\"') + '"'


def stage(work):
    d = json.load(open(os.path.join(work, "cases.json")))
    disk = os.path.join(work, "disk")
    shutil.rmtree(disk, ignore_errors=True); os.makedirs(os.path.join(disk, "x"))
    x = os.path.join(work, "xcc")
    for sub in ("tests", "examples", "libsrc"):
        shutil.copytree(os.path.join(x, sub), os.path.join(disk, "xcc", sub),
                        ignore=shutil.ignore_patterns("*.wasm", "*.o", "*.d", "*.ppm", "*.a"))
    shutil.copy(os.path.join(x, "tests", "mandel256.ppm"), os.path.join(disk, "xcc", "tests"))
    open(os.path.join(disk, "x", "null"), "w").close()
    cmds = []
    for i, c in enumerate(d["cases"]):
        if c["kind"] == "cc":
            line = "!run cc " + " ".join(q(a) for a in c["args"])
            if c["stdin"] is not None:
                open(os.path.join(disk, "x", f"{i}.c"), "wb").write(base64.b64decode(c["stdin"]))
                line += f" < /x/{i}.c"
        else:
            line = "!run " + " ".join(q(a) for a in c["args"]) + " < /x/null"
        cmds.append(line)
    open(os.path.join(work, "cmds.txt"), "w").write("\n".join(cmds) + "\n")
    print(f"staged {len(cmds)} commands, files in {disk}")


STATUS = re.compile(r"^\[wasm\] (?:exit (-?\d+)|trap: (.*?)|(.*?)) in \d+ ms|^\[wasm\] (.*)$")


def score(work, log, ppm=None):
    d = json.load(open(os.path.join(work, "cases.json")))
    lines = [re.sub(r"^\[\s*[\d.]+s\] ?", "", l.rstrip("\n")) for l in open(log, errors="replace")]
    # each command: from its echo after the prompt to the [wasm] status line
    res, i = [], 0
    for c in d["cases"]:
        while i < len(lines) and not re.search(r"ringzero(\[[^\]]*\])?> !run ", lines[i]):
            i += 1
        if i >= len(lines):
            res.append(None); continue
        i += 1
        out = []
        while i < len(lines) and not lines[i].startswith("[wasm] "):
            out.append(lines[i]); i += 1
        st = lines[i] if i < len(lines) else ""
        m = re.match(r"\[wasm\] exit (-?\d+) in ", st)
        rc = int(m.group(1)) if m else ("trap" if st.startswith("[wasm] trap:") else st)
        res.append({"rc": rc, "out": "\n".join(out).strip("\n"), "status": st})
    bad, tests_bad = [], {}
    for c, r in zip(d["cases"], res):
        if r is None:
            why = "not run"
        else:
            host = c["rc"]
            if c["kind"] == "cc":
                why = "" if (host == 0) == (r["rc"] == 0) else f"compile exit {host} on the host, {r['rc']} on ringzero"
            else:
                hrc = "trap" if host >= 128 else host  # wasmtime: 134 on a trap
                hout = re.sub(r"\x1b\[[0-9;]*m", "", c["out"]).strip("\n")  # boottest drops color codes too
                why = "" if hrc == r["rc"] and hout == r["out"] else \
                    f"run: host {hrc} {hout[:80]!r}, ringzero {r['rc']} {r['out'][:80]!r}"
        if why:
            bad.append((c["test"], " ".join(c["args"])[:120], why))
            tests_bad.setdefault(c["test"], why)
    if ppm is not None:
        same = open(ppm, "rb").read() == open(os.path.join(work, "xcc", "tests", "mandel256.ppm"), "rb").read()
        if not same:
            tests_bad.setdefault("All 4: mandelbrot", "mandelbrot.ppm differs")
    verdicts = d["verdicts"]
    host_ok = [t for t, e in verdicts if not e]
    rz_ok = [t for t in host_ok if t not in tests_bad]
    print(f"host (wasmtime): {len(host_ok)}/{len(verdicts)} tests pass")
    print(f"ringzero: {len(rz_ok)}/{len(verdicts)} tests pass ({len(res) - res.count(None)}/{len(res)} commands ran)")
    for t, e in verdicts:
        if e:
            print(f"  host fail: {t}: {e}")
    for t, a, w in bad:
        print(f"  ringzero differs: {t}: {a}: {w}")


def selfhost(xcc, root="/usr/src/xcc"):
    mk = subprocess.run(["make", "-n", "-B", "-C", xcc, "HOST_TARGET=wcc", "HOST_WCC=./wcc", "CC=./wcc",
                         "WCC_TARGET=gen3", "wcc-self-hosting"], capture_output=True, text=True, check=True).stdout
    for l in mk.splitlines():
        w = shlex.split(l)
        if not w or w[0] != "./wcc":
            continue
        rel = lambda a: f"{root}/{a}" if re.match(r"(src|obj|gen3)", a) else a
        a = []
        for x in w[1:]:
            if x.startswith("-I") or (x.startswith("-o") and len(x) > 2):
                a.append(x[:2] + rel(x[2:]))
            else:
                a.append(rel(x))
        print("!run cc " + " ".join(q(x) for x in a))


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "cc":
        sys.exit(wrap_cc(a[0], a[1:]))
    if cmd == "run":
        sys.exit(wrap_run(a[0], a[1:]))
    {"record": record, "stage": stage, "score": score, "selfhost": selfhost}[cmd](*a)
