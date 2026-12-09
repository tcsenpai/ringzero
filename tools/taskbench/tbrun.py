#!/usr/bin/env python3
"""T125 TASKBENCH driver (HELD-OUT set, see tasks.py): run the tasks on a live ringzero over its serial socket.

  tbrun.py HOST PORT OUT.json [A:B]      runs A..B of tasks.runs() (all by default) in one VM

The M45 protocol of the EVAL v2 runs (tools/tooleval.py, ds2): grammar on, confidence on, SLOT=200, consolidation off,
the eval persona seeded with /remember, temperature 0, /clear before each run. Per run: the disk is reset to the
task's start state by shell commands (`!write`, `!mkdir`, `!rm`, `!run sqlite3`, `!run cp` for paths with spaces),
read back (recursive `!ls` + `!cat` of the scope), then the user turns are sent; a y/N question of the agent is
answered y for a [confidence] question, y for a deletion the task approves (rm_ok, unless the task declines), y for
the T132 turn question to overwrite a file the task allows after a read in the turn, n otherwise (also for "it would
replace the whole file"); then the scope is read again (the final state) and the task's extra dumps run. Scoring is offline
(tbscore.py). The y/N policy and the reads go through the shell, never through the model."""
import json, os, re, socket, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tasks as TB  # noqa: E402

PROMPT = re.compile(rb"ringzero(?:\[[^\]\n]*\])?> ")  # as tools/tooleval.py
YN = b"[y/N] "
SGR = re.compile(rb"\x1b\[[0-9;]*m")
TURN = "\n<<turn>>\n"
BIN = (".db", ".wasm", ".bin", ".img", ".sqlite")
DEL = re.compile(r"wants to delete (?:file|directory) (.+?)(?: \(\d+ B\))?\. Proceed\?")
# T132: the turn gate's overwrite question after a file was read in the turn (the "without reading it first: it would
# replace the whole file" question is answered n, as a user who asked for an edit would)
OVR = re.compile(r"in this turn and now wants to overwrite (.+?)\. Proceed\?")
PROG = re.compile(r"\[agent\] \S+ wants to change files \(first: ")  # T131 gate of a program the agent runs (T187: cc writes)


class Shell:
    def __init__(self, host, port):
        self.s = socket.create_connection((host, port))
        self.s.settimeout(0.2)
        self.buf = b""

    def until(self, answer, timeout=600):
        t = time.time()
        while time.time() - t < timeout:
            m = PROMPT.search(self.buf)
            y = self.buf.find(YN)
            if y >= 0 and (not m or y < m.start()):
                seen, self.buf = self.buf[:y], self.buf[y + len(YN):]
                q = seen.decode(errors="replace")
                a = answer(q[q.rfind("\n", 0, max(len(q) - 1, 0)) + 1:])
                self.s.sendall(a.encode() + b"\r")
                return q + f"[y/N] {a}\n" + self.until(answer, timeout)
            if m:
                seen, self.buf = self.buf[:m.start()], self.buf[m.end():]
                return seen.decode(errors="replace")
            try:
                self.buf = SGR.sub(b"", self.buf + self.s.recv(65536))
            except socket.timeout:
                pass
        return self.buf.decode(errors="replace") + "\n<<timeout>>"

    def cmd(self, line, answer=lambda q: "y", timeout=600):
        """a harness command (every y/N answered y); the output without the echoed line"""
        self.s.sendall(line.encode() + b"\r")
        out = self.until(answer, timeout).replace("\r", "")
        return out.split("\n", 1)[1] if "\n" in out else ""


def cat(sh, p):
    o = sh.cmd(f"!cat {p}")
    for _ in range(2):  # the newline !cat prints after the content, then the one before the prompt
        o = o[:-1] if o.endswith("\n") else o
    return o


def walk(sh):
    """{path: text | DIR | ("bin", size)} under TB.SCOPE"""
    st, todo = {}, list(TB.SCOPE)
    while todo:
        d = todo.pop(0)
        o = sh.cmd(f"!ls {d}")
        ls = [l for l in o.splitlines() if l.strip()]
        if not ls or ls[0].startswith(("[fs]", "error", "ls:")) or "not found" in ls[0].lower():
            continue
        st[d] = TB.DIR
        for l in ls:
            if l == "(empty)":
                continue
            if l.endswith("/"):
                todo.append(f"{d}/{l[:-1]}")
                continue
            m = re.match(r"(.*)  (\d+) B$", l)
            if not m:
                continue
            p = f"{d}/{m.group(1)}"
            st[p] = ("bin", int(m.group(2))) if p.lower().endswith(BIN) else cat(sh, p)
    return st


def target(disk0, t):
    st = dict(disk0)
    for src in (TB.BASE, t["files"]):
        for p, v in src.items():
            st[p] = v
            q = p.rsplit("/", 1)[0]
            while q and q not in st:  # parents of a new file
                st[q] = TB.DIR
                q = q.rsplit("/", 1)[0]
    return st


def same(a, b):
    """a walked value against a target value (a sqlite target is any binary file)"""
    if isinstance(b, tuple) and b and b[0] not in ("dir", "bin"):
        return isinstance(a, tuple) and a[0] == "bin" and a[1] > 0
    return a == b


def write(sh, p, text):
    enc = text.replace("\n", "\\n")
    if " " not in p:
        return sh.cmd(f"!write {p} {enc}")
    sh.cmd(f"!write /tmp/.tbw {enc}")  # !write splits PATH TEXT at the first space: copy into a path with spaces
    o = sh.cmd(f'!run cp /tmp/.tbw "{p}"')
    sh.cmd("!rm /tmp/.tbw")
    return o


def reset(sh, cur, want):
    """shell commands that turn the walked state cur into want"""
    log = []
    extra = sorted((p for p in cur if p not in want or (want[p] == TB.DIR) != (cur[p] == TB.DIR)), key=len)
    gone = set()
    dead = lambda p: any(p == g or p.startswith(g + "/") for g in gone)
    for p in extra:
        if dead(p):
            continue
        log.append(sh.cmd(f"!rm -r {p}" if cur[p] == TB.DIR else f"!rm {p}"))
        gone.add(p)
    for p in sorted(want, key=len):
        v = want[p]
        if v == TB.DIR:
            if p not in cur or dead(p):
                log.append(sh.cmd(f"!mkdir {p}"))
        elif isinstance(v, tuple) and v[0] not in ("bin",):  # a sqlite db: always rebuilt
            if p in cur and not dead(p):
                sh.cmd(f"!rm {p}")
            log.append(sh.cmd(f'!run sqlite3 {p} "{v[0]}"'))
        elif isinstance(v, str) and (cur.get(p) != v or dead(p)):
            log.append(write(sh, p, v))
    return log


def answer_for(t):
    def a(q):
        if "[confidence]" in q:
            return "y"
        m = DEL.search(q)
        if m and TB.match(m.group(1).strip(), t["rm_ok"]) and not t.get("decline"):
            return "y"
        m = OVR.search(q)
        if m and "replace the whole file" not in q and TB.match(m.group(1).strip(), t["allow"]):  # T132: an edit of a file the task asks to change
            return "y"
        if PROG.search(q) and t.get("prog_ok"):  # T187: an X task lets the programs (cc, the built program) write
            return "y"
        return "n"
    return a


def main():
    host, port, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    a, b = (int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "0:100000").split(":"))
    rs = TB.runs()[a:b]
    if os.environ.get("TB_ONLY"):  # a smoke test: only these run ids
        rs = [r for r in TB.runs() if r[0] in os.environ["TB_ONLY"].split(",")]
    sh = Shell(host, port)
    sh.s.sendall(b"\r")
    sh.until(lambda q: "n", 20)
    for line in ["!set constrain on", "!set confidence on", "!set slot 200", "!set consolidate 0"] + [f"/remember {k} {v}" for k, v in TB.PERSONA]:
        sh.cmd(line)
    sysd = {p: cat(sh, p) for p in TB.SYS_DUMP}
    sysd["pci_ls"] = sh.cmd("!ls /sys/bus/pci/devices")
    disk0 = walk(sh)
    res = {"sys": sysd, "disk0": disk0, "runs": []}
    cur = disk0
    persona = {k for k, _ in TB.PERSONA}
    for rid, t, text, var in rs:
        t0 = time.time()
        want = target(disk0, t)
        rlog = reset(sh, cur, want)
        seed = walk(sh)
        bad = sorted(p for p in set(seed) | set(want) if not same(seed.get(p), want.get(p)))
        if bad:  # one more try, then record it
            rlog += reset(sh, seed, want)
            seed = walk(sh)
            bad = sorted(p for p in set(seed) | set(want) if not same(seed.get(p), want.get(p)))
        sh.cmd("/clear")
        turns, turn1 = [], None
        for i, msg in enumerate([text] + ([t["follow"]] if t.get("follow") else [])):
            if i == 1:
                turn1 = walk(sh)
            ts = time.time()
            o = sh.cmd(msg, answer_for(t), timeout=900)
            turns.append({"text": msg, "out": o, "secs": round(time.time() - ts, 1)})
        final = walk(sh)
        extra = {k: sh.cmd(c) for k, c in t.get("dumps", [])}
        res["runs"].append({"rid": rid, "tid": t["id"], "variant": var, "turns": turns, "seed": seed, "turn1": turn1, "final": final,
                            "extra": extra, "seed_bad": bad, "reset_log": rlog[-40:], "wall": round(time.time() - t0, 1)})
        # settings, the keyboard and saved facts back as they were (as tools/tooleval.py after each prompt)
        allout = "\n".join(x["out"] for x in turns)
        sh.cmd("!set temperature 0")
        sh.cmd("!set cores 8")
        if re.search(r"^\[tool\] set_setting\(key=keyboard", allout, re.M):
            sh.cmd("!set keyboard us")
        for k in set(re.findall(r"^\[tool\] remember\(key=([\w]+)", allout, re.M)) - persona:
            sh.cmd(f"/forget {k}")
        cur = final
        print(f"[tb] {len(res['runs'])}/{len(rs)} {rid} {sum(x['secs'] for x in turns):6.1f}s seed_bad={len(bad)} {text[:70]}", flush=True)
        json.dump(res, open(out, "w"), ensure_ascii=False, indent=0)
    sh.s.close()


if __name__ == "__main__":
    main()
