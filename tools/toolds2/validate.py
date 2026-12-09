#!/usr/bin/env python3
"""T95: validate every target call against what ringzero accepts, no model.

  validate.py FILE.jsonl...      check every assistant call in the records (train or eval); exit 1 on any failure

Three layers, all must pass for a call:
  grammar  the byte automaton of kernel/src/gram.rs (G::step) ported line by line, over the bytes between
           <tool_call> and </tool_call>: known tool, its parameter names each at most once, enum values, integers,
           every required parameter before </function>, at most 4 whitespace bytes between parts; free values may
           not hold </function> or <parameter=, and no special token text (<|...|>, <tool_call>, <think>)
  schema   agent.rs validate: unknown tool, unknown parameter, bad enum or integer value, missing parameter
  agent    what the tool does with the value (an error would teach a failing call): set_setting values the shell
           accepts (temperature 0..2, cores 1..8 on the eval guest, keyboard us|it); remember key snake_case 2..32,
           value 1..120 bytes without markup or a placeholder, grounded in the user's text of the session
           (agentd::grounded); paths absolute without '..'; write_file/mkdir/rm not under /var/lib/ringzero;
           run_wasm a program of /bin; run_code without os / files / imports from disk
Item argument rules (`=exact`, `~contains`) use confeval.rules_ok, the same function as tooleval300."""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import fmt  # noqa: E402
from confeval import rules_ok  # noqa: E402,F401  (re-exported for gen/build)

SPECS = []  # (name, [(param, type, required)]) in the kernel's order, from the JSON schemas
for t in fmt.TOOLS:
    f = json.loads(t)["function"]
    props, req = f["parameters"]["properties"], f["parameters"].get("required", [])
    SPECS.append((f["name"], [(k, ("int",) if v["type"] == "integer" else ("str", tuple(v.get("enum", ()))), k in req)
                              for k, v in props.items()]))
FUNC, PARAM, CLOSE_P, CLOSE_F = b"<function=", b"<parameter=", b"</parameter>", b"</function>"
WS_MAX = 4
SPECIAL = re.compile(r"<\|[a-z_]+\|>|</?tool_call>|</?think>|</?tool_response>")


class G:
    """gram.rs G: a byte automaton; step(b) False = the byte leaves the grammar."""

    def __init__(self):
        self.st, self.buf, self.ws, self.tool, self.key, self.used = "Func", b"", 0, 0, 0, 0

    def to(self, st):
        self.st, self.buf, self.ws = st, b"", 0

    def space(self):
        self.ws += 1
        return self.ws <= WS_MAX

    def params(self):
        return SPECS[self.tool][1]

    def step(self, b):
        ws = b in b" \n\t\r"
        if self.st in ("Func", "Close"):
            lit = FUNC if self.st == "Func" else CLOSE_P
            if not self.buf and ws:
                return self.space()
            if lit[len(self.buf)] != b:
                return False
            self.buf += bytes([b])
            if len(self.buf) == len(lit):
                self.to("Name" if self.st == "Func" else "Tag")
            return True
        if self.st in ("Name", "Key"):
            key = self.st == "Key"
            cands = [p[0] for j, p in enumerate(self.params()) if not self.used >> j & 1] if key else [s[0] for s in SPECS]
            if b == ord(">"):
                w = self.buf.decode(errors="replace")
                if w not in cands:
                    return False
                if not key:
                    self.tool = [s[0] for s in SPECS].index(w)
                    self.to("Tag")
                    return True
                j = [p[0] for p in self.params()].index(w)
                self.key, self.used = j, self.used | 1 << j
                ty = self.params()[j][1]
                self.to("Int" if ty[0] == "int" else "Enum" if ty[1] else "Free")
                return True
            if len(self.buf) == 24:
                return False
            self.buf += bytes([b])
            return any(c.encode().startswith(self.buf) for c in cands)
        if self.st == "Tag":
            if not self.buf and ws:
                return self.space()
            p = self.params()
            left = any(not self.used >> j & 1 for j in range(len(p)))
            done = all(not x[2] or self.used >> j & 1 for j, x in enumerate(p))
            if len(self.buf) == 24:
                return False
            self.buf += bytes([b])
            p_ok, f_ok = left and PARAM.startswith(self.buf), done and CLOSE_F.startswith(self.buf)
            if p_ok and len(self.buf) == len(PARAM):
                self.to("Key")
            elif f_ok and len(self.buf) == len(CLOSE_F):
                self.to("Done")
            return p_ok or f_ok
        if self.st == "Free":
            if b == ord("<"):
                self.buf = b"<"
                return True
            if not self.buf:
                return True
            if len(self.buf) < 24:
                self.buf += bytes([b])
            w = self.buf
            if w == CLOSE_P:
                self.to("Tag")
                return True
            if w in (CLOSE_F, PARAM):
                return False
            if not (CLOSE_P.startswith(w) or CLOSE_F.startswith(w) or PARAM.startswith(w)):
                self.buf = b""
            return True
        if self.st in ("Enum", "Int"):
            ty = self.params()[self.key][1]
            if ws or b == ord("<"):
                if not self.buf:
                    return b != ord("<") and self.space()
                ok = self.buf.decode() in ty[1] if ty[0] == "str" else self.buf != b"-"
                if not ok:
                    return False
                self.to("Close")
                return self.step(b)
            if self.st == "Int":
                if (chr(b).isdigit() or (b == ord("-") and not self.buf)) and len(self.buf) < 18:
                    self.buf += bytes([b])
                    return True
                return False
            self.buf += bytes([b])
            return any(v.encode().startswith(self.buf) for v in ty[1])
        if self.st == "Done":
            return ws and self.space()
        return False


def grammar(text):
    """None if the text after <tool_call> up to </tool_call> is accepted by the automaton and ends in Done, else why."""
    if not text.startswith("<tool_call>") or not text.endswith("</tool_call>"):
        return "not <tool_call>...</tool_call>"
    body = text[len("<tool_call>"):-len("</tool_call>")]
    if SPECIAL.search(body):
        return "special token text inside the call"
    g = G()
    for i, b in enumerate(body.encode()):
        if not g.step(b):
            return f"leaves the grammar at byte {i} ({body.encode()[max(0, i - 12):i + 1]!r})"
    return None if g.st == "Done" else f"incomplete call (state {g.st})"


def schema(name, args):
    """agent.rs validate."""
    sp = dict(SPECS).get(name)
    if sp is None:
        return f"unknown tool '{name}'"
    ps = {p[0]: p for p in sp}
    for k, v in args.items():
        if k not in ps:
            return f"{name} has no parameter '{k}'"
        ty = ps[k][1]
        if (ty[0] == "int" and not re.fullmatch(r"-?\d+", v.strip())) or (ty[0] == "str" and ty[1] and v.strip() not in ty[1]):
            return f"bad value '{v}' for {name}.{k}"
    miss = [p[0] for p in sp if p[2] and p[0] not in args]
    return f"{name} needs parameter '{miss[0]}'" if miss else None


def norm_key(k):
    k = "".join("_" if c in " -." else c.lower() for c in k.strip())
    return k if 2 <= len(k) <= 32 and k[0].isascii() and k[0].islower() and re.fullmatch(r"[a-z0-9_]+", k) else None


def norm_value(v):
    v = v.strip().rstrip(".").strip("\"'").strip()
    if not v or len(v.encode()) > 120:
        return None, "value empty or longer than 120 bytes"
    if any(c in v for c in "<\n\t|"):
        return None, "markup or control characters in the value"
    if v.lower() in ("unknown", "none", "n/a", "null", "?", "-", "nessuno", "sconosciuto"):
        return None, "placeholder value"
    return v, None


def grounded(v, said):
    """agentd::grounded: every word with a digit is in what the user said, and at least half the words of 3+ chars."""
    said, v = said.lower(), v.lower()
    sig = hit = 0
    for w in [w for w in re.split(r"[^\w]|_", v) if w]:
        dig = any(c.isdigit() for c in w)
        if dig and w not in said:
            return False
        if dig or len(w) >= 3:
            sig += 1
            hit += w in said
    return sig > 0 and hit * 2 >= sig


PROGRAMS = set("""cat sort head tail wc cp mv uniq cut tr seq echo nl tac base64 md5sum sha256sum basename dirname printf
paste fold date rg jq sqlite3 lua qjs python3 cc""".split())  # T187: cc, the C compiler


def agent(name, args, said):
    """Why ringzero would refuse or fail this (valid) call, or None."""
    p = args.get("path", "").strip()
    if name in ("ls", "cat", "write_file", "mkdir", "rm"):
        if not p.startswith("/") or "/../" in p + "/" or "\n" in p:
            return "path not absolute or with .."
        if name != "ls" and name != "cat" and re.match(r"(?i)/var/lib/ringzero(/|$)", p):
            return "write to ringzero's own data"
    if name == "set_setting":
        k, v = args["key"], args["value"].strip()
        if k == "temperature" and not (re.fullmatch(r"\d+(\.\d+)?", v) and float(v) <= 2):
            return "temperature not 0..2"
        if k == "cores" and not (v.isdigit() and 1 <= int(v) <= 8):
            return "cores not 1..8"
        if k == "keyboard" and v not in ("us", "it"):
            return "keyboard not us|it"
    if name == "remember":
        if not norm_key(args["key"]):
            return "key not snake_case 2..32"
        v, why = norm_value(args["value"])
        if why:
            return why
        if not grounded(v, said):
            return f"value '{v}' not grounded in the user's text"
    if name == "forget" and not norm_key(args["key"]):
        return "key not snake_case 2..32"
    if name == "run_wasm":
        prog = p.split()[0].rsplit("/", 1)[-1].removesuffix(".wasm") if p else ""
        built = p.startswith("/") and p.split()[0].endswith(".wasm") and not p.lower().startswith("/bin/")  # T187: a program cc made
        if prog not in PROGRAMS and not built:
            return f"run_wasm program '{prog}' is not in /bin"
        if prog == "python3" and ".py" not in p + " " + args.get("args", ""):
            return "python3 without a .py file"
    if name == "run_code" and re.search(r"\bimport (os|subprocess|sys|shutil|pathlib)\b|\bopen\(", args["code"]):
        return "run_code touching files or the os (the sandbox has neither)"
    if name == "read_log" and "n" in args and not 1 <= int(args["n"]) <= 256:
        return "read_log n outside 1..256 (clamped)"
    return None


def check_call(name, args, said):
    """All three layers on one call. None = ok, else 'layer: why'."""
    for layer, why in (("schema", schema(name, args)), ("grammar", grammar(fmt.call(name, args)))):
        if why:
            return f"{layer}: {why}"
    why = agent(name, args, said)
    return f"agent: {why}" if why else None


def check_record(r):
    """Every assistant call of a record (train: r['conv']; eval: the scripted calls of r['turns']). [(where, why)]."""
    bad, said = [], ""
    for ti, t in enumerate(r["conv"]["turns"]):
        said += " " + t["user"]
        for si, s in enumerate(t.get("steps", [])):
            c = s["call"]
            why = check_call(c["name"], c["args"], said)
            if why:
                bad.append((f"turn {ti} step {si} {c['name']}", why))
    return bad


def main(paths):
    n = calls = 0
    fails = []
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            if "conv" not in r:  # an EVAL item: its scripted earlier turns
                r = {"id": r["eid"], "conv": {"turns": r["ctx"]}}
            n += 1
            calls += sum(len(t.get("steps", [])) for t in r["conv"]["turns"])
            fails += [(r["id"], w, y) for w, y in check_record(r)]
    print(f"{n} records, {calls} calls, {len(fails)} failing")
    for f in fails[:20]:
        print("  ", *f)
    sys.exit(1 if fails else 0)


def selftest():
    ok = lambda n, a, s="": check_call(n, a, s) is None
    assert ok("cat", {"path": "/notes/lista spesa.txt"})
    assert ok("read_log", {"n": "25"}) and not ok("read_log", {"n": "venti"})
    assert ok("meminfo", {}) and not ok("meminfo", {"x": "1"})
    assert not ok("set_setting", {"key": "seed", "value": "42"}) and ok("set_setting", {"key": "cores", "value": "2"})
    assert not ok("set_setting", {"key": "temperature", "value": "3"})
    assert not ok("write_file", {"path": "/a.txt"})  # content required
    assert not ok("write_file", {"path": "/a", "content": "x</function>y"})
    assert ok("write_file", {"path": "/a", "content": "a <b> c"})
    assert not ok("rm", {"path": "/var/lib/ringzero/mem"}) and ok("cat", {"path": "/var/lib/ringzero/mem/facts.log"})
    assert ok("remember", {"key": "cap", "value": "00184"}, "il mio cap è 00184")
    assert not ok("remember", {"key": "cap", "value": "00185"}, "il mio cap è 00184")
    assert ok("remember", {"key": "Cap Code", "value": "Rossi"}, "my name is rossi")
    assert ok("run_wasm", {"path": "wc", "args": "-l /a.txt"}) and not ok("run_wasm", {"path": "du"})
    assert ok("run_wasm", {"path": "cc", "args": "-o /a.wasm /a.c"}) and ok("run_wasm", {"path": "/a.wasm"}) and not ok("run_wasm", {"path": "/bin/x.wasm"})
    assert not ok("run_code", {"code": "import os\nprint(os.listdir('/'))"})
    assert grammar("<tool_call>\n<function=cat>\n<parameter=path>\n/a\n</parameter>\n</function>\n</tool_call>") is None
    assert grammar("<tool_call>\n<function=cat>\n</function>\n</tool_call>") is not None  # path required
    assert grammar("<tool_call>\n<function=read_log>\n<parameter=n>\n5\n</parameter>\n<parameter=n>\n6\n</parameter>\n</function>\n</tool_call>") is not None
    print("validate selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    else:
        main(sys.argv[1:])
