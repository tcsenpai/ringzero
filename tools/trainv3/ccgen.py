#!/usr/bin/env python3
"""T187: training records for C on ringzero (write a .c file, compile it with cc, read the errors, fix, run, report;
a timeout; refusals and asks), in the conv format of TRAIN v2.4 / v3 (tools/toolds2/fmt.py render), one record per
assistant output as tools/trainv3 tier A writes them.

  WASMTIME=... XCC_ROOT=... ccgen.py gen OUT_DIR [--n N] [--seed S]
      writes OUT_DIR/train.jsonl, OUT_DIR/heldout.jsonl, OUT_DIR/stats.json

Every compiler message and program output in a record is real: the generator writes the files into a scratch root,
runs XCC's cc.wasm (XCC_ROOT/bin/cc.wasm, headers and libc from XCC_ROOT/usr) and then the program under wasmtime
with that root preopened as "/", so paths print as on ringzero, and keeps the result in the form wasm.rs tool returns
it (output trimmed, a newline, "[exit N]"). A mistake is a mutation of a working program that cc must reject (the
family is dropped otherwise). The time budget line is the kernel's string (wasm.rs tool, Why::Budget), not run.

Split: the program kinds in HOLD never appear in train.jsonl (heldout.jsonl measures transfer to new programs).
Paths and names are disjoint from TASKBENCH (tools/taskbench/tasks.py, category X uses /home/user/c): leak.py checks.
Records are not committed (as TRAIN v3): they live in OUT_DIR on the build host."""
import json, os, random, re, shutil, subprocess, sys, tempfile
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "toolds2"))

TIMEOUT = "[stopped: time budget exceeded (60 s, set in /sys/module/ringzero/parameters/wasm_timeout)]"
DIRS = ["/home/user/esercizi", "/home/user/sorgenti", "/home/user/lab", "/srv/didattica", "/opt/prove", "/home/user/corso_c",
        "/home/user/scuola/info", "/home/user/hobby/codice"]

# (kind, English task, Italian task, source, input files {name: text} placed in the program's folder, args; {d} = folder)
P = [
    ("gcd", "prints the greatest common divisor of 84 and 36", "stampa il massimo comun divisore di 84 e 36",
     '#include <stdio.h>\n\nint main(void) {\n    int a = 84, b = 36;\n    while (b != 0) {\n        int t = a % b;\n        a = b;\n        b = t;\n    }\n    printf("%d\\n", a);\n    return 0;\n}\n', {}, ""),
    ("squares", "adds up the squares from 1 to 20 and prints the total", "stampa la somma dei quadrati da 1 a 20",
     '#include <stdio.h>\n\nint main(void) {\n    int total = 0;\n    for (int i = 1; i <= 20; i++) {\n        total += i * i;\n    }\n    printf("%d\\n", total);\n    return 0;\n}\n', {}, ""),
    ("digits", "prints the sum of the digits of 98765", "stampa la somma delle cifre di 98765",
     '#include <stdio.h>\n\nint main(void) {\n    int n = 98765, s = 0;\n    while (n > 0) {\n        s += n % 10;\n        n /= 10;\n    }\n    printf("%d\\n", s);\n    return 0;\n}\n', {}, ""),
    ("reverse", "prints the word ringzero backwards", "stampa la parola ringzero al contrario",
     '#include <stdio.h>\n#include <string.h>\n\nint main(void) {\n    const char *w = "ringzero";\n    for (int i = (int)strlen(w) - 1; i >= 0; i--) {\n        putchar(w[i]);\n    }\n    putchar(\'\\n\');\n    return 0;\n}\n', {}, ""),
    ("vowels", "counts the vowels in the phrase \"sistema operativo\"", "conta le vocali nella frase \"sistema operativo\"",
     '#include <stdio.h>\n#include <string.h>\n\nint main(void) {\n    const char *s = "sistema operativo";\n    int count = 0;\n    for (size_t i = 0; i < strlen(s); i++) {\n        if (strchr("aeiou", s[i])) {\n            count++;\n        }\n    }\n    printf("%d vowels\\n", count);\n    return 0;\n}\n', {}, ""),
    ("celsius", "prints a Celsius to Fahrenheit table from 0 to 100 in steps of 20", "stampa una tabella da Celsius a Fahrenheit da 0 a 100 a passi di 20",
     '#include <stdio.h>\n\nint main(void) {\n    for (int c = 0; c <= 100; c += 20) {\n        printf("%d C = %d F\\n", c, c * 9 / 5 + 32);\n    }\n    return 0;\n}\n', {}, ""),
    ("collatz", "prints how many Collatz steps 27 needs to reach 1", "stampa quanti passi di Collatz servono a 27 per arrivare a 1",
     '#include <stdio.h>\n\nint main(void) {\n    long n = 27;\n    int steps = 0;\n    while (n != 1) {\n        n = (n % 2 == 0) ? n / 2 : 3 * n + 1;\n        steps++;\n    }\n    printf("%d\\n", steps);\n    return 0;\n}\n', {}, ""),
    ("pow2", "prints the powers of 2 from 2^0 to 2^12", "stampa le potenze di 2 da 2^0 a 2^12",
     '#include <stdio.h>\n\nint main(void) {\n    int p = 1;\n    for (int i = 0; i <= 12; i++) {\n        printf("2^%d = %d\\n", i, p);\n        p *= 2;\n    }\n    return 0;\n}\n', {}, ""),
    ("leap", "prints the leap years between 1990 and 2030", "stampa gli anni bisestili tra il 1990 e il 2030",
     '#include <stdio.h>\n\nint main(void) {\n    for (int y = 1990; y <= 2030; y++) {\n        if ((y % 4 == 0 && y % 100 != 0) || y % 400 == 0) {\n            printf("%d\\n", y);\n        }\n    }\n    return 0;\n}\n', {}, ""),
    ("stars", "prints a triangle of stars five rows high", "stampa un triangolo di asterischi alto cinque righe",
     '#include <stdio.h>\n\nint main(void) {\n    for (int row = 1; row <= 5; row++) {\n        for (int k = 0; k < row; k++) {\n            putchar(\'*\');\n        }\n        putchar(\'\\n\');\n    }\n    return 0;\n}\n', {}, ""),
    ("minfile", "reads {d}/valori.txt (one number per line) and prints the smallest", "legge {d}/valori.txt (un numero per riga) e stampa il più piccolo",
     '#include <stdio.h>\n\nint main(void) {\n    FILE *f = fopen("{d}/valori.txt", "r");\n    int x, best = 0, first = 1;\n    if (!f) {\n        printf("cannot open the file\\n");\n        return 1;\n    }\n    while (fscanf(f, "%d", &x) == 1) {\n        if (first || x < best) {\n            best = x;\n            first = 0;\n        }\n    }\n    fclose(f);\n    printf("%d\\n", best);\n    return 0;\n}\n',
     {"valori.txt": "42\n17\n8\n23\n15\n"}, ""),
    ("chars", "prints how many characters the file given as its argument has, run on {d}/testo.txt", "stampa quanti caratteri ha il file passato come argomento, da eseguire su {d}/testo.txt",
     '#include <stdio.h>\n\nint main(int argc, char **argv) {\n    if (argc < 2) {\n        printf("usage: chars FILE\\n");\n        return 1;\n    }\n    FILE *f = fopen(argv[1], "r");\n    if (!f) {\n        printf("cannot open %s\\n", argv[1]);\n        return 1;\n    }\n    long n = 0;\n    while (fgetc(f) != EOF) {\n        n++;\n    }\n    fclose(f);\n    printf("%ld characters\\n", n);\n    return 0;\n}\n',
     {"testo.txt": "il kernel compila in C\n"}, "{d}/testo.txt"),
    ("upper", "prints \"hello ringzero\" in capital letters", "stampa \"hello ringzero\" in maiuscolo",
     '#include <stdio.h>\n#include <ctype.h>\n\nint main(void) {\n    const char *s = "hello ringzero";\n    for (int i = 0; s[i] != 0; i++) {\n        putchar(toupper((unsigned char)s[i]));\n    }\n    putchar(\'\\n\');\n    return 0;\n}\n', {}, ""),
    ("binary", "prints 202 in binary", "stampa 202 in binario",
     '#include <stdio.h>\n\nint main(void) {\n    int n = 202;\n    char buf[33];\n    int k = 0;\n    while (n > 0) {\n        buf[k++] = (char)(\'0\' + n % 2);\n        n /= 2;\n    }\n    while (k > 0) {\n        putchar(buf[--k]);\n    }\n    putchar(\'\\n\');\n    return 0;\n}\n', {}, ""),
    ("palindrome", "checks whether \"anilina\" is a palindrome and prints yes or no", "controlla se \"anilina\" è palindroma e stampa sì o no",
     '#include <stdio.h>\n#include <string.h>\n\nint main(void) {\n    const char *w = "anilina";\n    int n = (int)strlen(w), ok = 1;\n    for (int i = 0; i < n / 2; i++) {\n        if (w[i] != w[n - 1 - i]) {\n            ok = 0;\n        }\n    }\n    printf("%s\\n", ok ? "yes" : "no");\n    return 0;\n}\n', {}, ""),
    ("evens", "adds up the even numbers from 1 to 50 and prints the result", "stampa la somma dei numeri pari da 1 a 50",
     '#include <stdio.h>\n\nint main(void) {\n    int sum = 0;\n    for (int i = 2; i <= 50; i += 2) {\n        sum += i;\n    }\n    printf("%d\\n", sum);\n    return 0;\n}\n', {}, ""),
    ("cubes", "prints the cubes of the numbers from 1 to 8", "stampa i cubi dei numeri da 1 a 8",
     '#include <stdio.h>\n\nint main(void) {\n    for (int i = 1; i <= 8; i++) {\n        printf("%d^3 = %d\\n", i, i * i * i);\n    }\n    return 0;\n}\n', {}, ""),
    ("hypot", "prints the hypotenuse of a right triangle with legs 5 and 12", "stampa l'ipotenusa di un triangolo rettangolo con cateti 5 e 12",
     '#include <stdio.h>\n#include <math.h>\n\nint main(void) {\n    double a = 5.0, b = 12.0;\n    double c = sqrt(a * a + b * b);\n    printf("%.2f\\n", c);\n    return 0;\n}\n', {}, ""),
    ("words", "counts the words of the file given as its argument, run on {d}/frase.txt", "conta le parole del file passato come argomento, da eseguire su {d}/frase.txt",
     '#include <stdio.h>\n#include <ctype.h>\n\nint main(int argc, char **argv) {\n    FILE *f = argc > 1 ? fopen(argv[1], "r") : 0;\n    if (!f) {\n        printf("cannot open the file\\n");\n        return 1;\n    }\n    int c, words = 0, in = 0;\n    while ((c = fgetc(f)) != EOF) {\n        if (isspace(c)) {\n            in = 0;\n        } else if (!in) {\n            in = 1;\n            words++;\n        }\n    }\n    fclose(f);\n    printf("%d words\\n", words);\n    return 0;\n}\n',
     {"frase.txt": "un compilatore C dentro il kernel\n"}, "{d}/frase.txt"),
    ("countdown", "counts down from 10 to 1 and then prints go", "fa il conto alla rovescia da 10 a 1 e poi stampa via",
     '#include <stdio.h>\n\nint main(void) {\n    for (int i = 10; i >= 1; i--) {\n        printf("%d\\n", i);\n    }\n    printf("go\\n");\n    return 0;\n}\n', {}, ""),
]
HOLD = {"collatz", "palindrome", "hypot", "words"}
STEM = {"gcd": ["mcd", "gcd", "divisore"], "squares": ["quadrati", "squares", "somma_q"], "digits": ["cifre", "digits"],
        "reverse": ["inverti", "reverse", "rovescio"], "vowels": ["vocali", "vowels"], "celsius": ["gradi", "celsius", "temperature"],
        "collatz": ["collatz", "passi"], "pow2": ["potenze", "pow2"], "leap": ["bisestili", "leap"], "stars": ["stelle", "triangolo", "stars"],
        "minfile": ["minimo", "smallest"], "chars": ["caratteri", "chars"], "upper": ["maiuscolo", "upper"], "binary": ["binario", "bin"],
        "palindrome": ["palindromo", "palin"], "evens": ["pari", "evens"], "cubes": ["cubi", "cubes"], "hypot": ["ipotenusa", "hypot"],
        "words": ["parole", "wc_mio"], "countdown": ["rovescia", "countdown"]}

# requests: {d} folder, {src} .c path, {out} .wasm path, {task} what the program does
REQ = {
    "write": {"en": ["Write {src}, a C program which {task}. Build it with cc, then run it.",
                     "Can you create {src}, a C program which {task}? Then compile it and show me what it prints.",
                     "I need a small C program at {src}: it {task}. Compile and execute it, please.",
                     "make a c file {src} which {task}, then build it with cc and run the result",
                     "Put a C program in {src} which {task}; compile it to {out} and run it."],
              "it": ["Scrivi un programma C in {src} che {task}. Poi compilalo con cc e lancialo.",
                     "Mi crei {src}? Deve essere un programma in C che {task}; compilalo e fammi vedere l'output.",
                     "crea il file {src} in C: {task}. compilalo ed esegui il risultato",
                     "Serve un programmino C in {src} che {task}. Compilalo in {out} e avvialo.",
                     "Prepara {src}: un programma in C che {task}, poi compila con cc e mandalo in esecuzione."]},
    "fixgiven": {"en": ["Use cc to build {src}, then run it; if the compiler complains, fix the file.",
                        "compile {src} and execute it. fix any compile error you get",
                        "Please compile the C file {src} to {out}, correct it if it does not build, and run it.",
                        "Does {src} compile? Make it work and run it."],
                 "it": ["Compila {src} con cc e lancialo; se il compilatore dà errori, correggi il file.",
                        "compila {src} ed eseguilo, sistemando eventuali errori di compilazione",
                        "Per favore compila il file C {src} in {out}, correggilo se non compila, e avvialo.",
                        "{src} compila? Fallo funzionare e lancialo."]},
    "given": {"en": ["Compile {src} with cc into {out} and run it{argtxt}.", "build {src} and run it{argtxt}", "What does {src} print? Build it using cc and run it{argtxt}."],
              "it": ["Compila {src} con cc producendo {out} e lancialo{argtxt}.", "compila {src} e avvialo{argtxt}", "Cosa stampa {src}? Compilalo con cc ed eseguilo{argtxt}."]},
    "save": {"en": ["Compile {src} using cc, run it and write its output to {txt}.", "build and run {src}, then save what it prints in {txt}"],
             "it": ["Compila {src} con cc, eseguilo e scrivi il suo output in {txt}.", "compila e lancia {src}, poi salva in {txt} quello che stampa"]},
}
ARGTXT = {"en": " on {a}", "it": " su {a}"}

FIXDESC = {"semi": ("added the missing semicolon", "ho aggiunto il punto e virgola mancante"),
           "undecl": ("the variable name was misspelled: I used the declared one", "il nome della variabile era sbagliato: ho usato quello dichiarato"),
           "include": ("added the missing #include <{h}>", "ho aggiunto l'#include <{h}> mancante"),
           "brace": ("added the missing closing brace", "ho aggiunto la parentesi graffa di chiusura mancante"),
           "typo": ("printf was misspelled", "printf era scritto male")}


def C(r, xs):
    return xs[r.randrange(len(xs))]


class Box:
    """a scratch root with XCC's /usr, preopened as / under wasmtime"""

    def __init__(self):
        self.wt, xr = os.environ["WASMTIME"], os.environ["XCC_ROOT"]
        self.cc = os.path.join(xr, "bin", "cc.wasm")
        self.root = tempfile.mkdtemp(prefix="ccgen")
        shutil.copytree(os.path.join(xr, "usr"), os.path.join(self.root, "usr"))
        os.makedirs(os.path.join(self.root, "tmp"))

    def put(self, p, text):
        h = self.root + p
        os.makedirs(os.path.dirname(h), exist_ok=True)
        open(h, "w").write(text)

    def clean(self):
        for d in os.listdir(self.root):
            if d not in ("usr", "tmp"):
                shutil.rmtree(os.path.join(self.root, d))

    def run(self, prog_host, args):
        p = subprocess.run([self.wt, "run", "--dir", f"{self.root}::/", prog_host, *args], capture_output=True, text=True, timeout=60)
        body = (p.stdout + p.stderr).rstrip()  # cc writes only stderr, the programs only stdout: no interleaving to lose
        return body + ("\n" if body else "") + f"[exit {p.returncode}]", p.returncode, body

    def cc_(self, src, out):
        return self.run(self.cc, ["-o", out, src])

    def prog(self, out, args):
        return self.run(self.root + out, args.split() if args else [])


def mutate(r, src):
    """(kind, broken source, detail) of a mistake a beginner or a model makes, or None"""
    L = src.split("\n")
    opts = []
    semi = [i for i, l in enumerate(L) if l.rstrip().endswith(";") and ("printf" in l or "return" in l or "+=" in l or "++" in l and "for" not in l)]
    if semi:
        opts.append("semi")
    decl = re.findall(r"\b(?:int|long|double) (\w+) = ", src)
    if decl:
        opts.append("undecl")
    if re.search(r"#include <(math|string|ctype)\.h>", src):
        opts.append("include")
    if any(l.strip() == "}" and l.startswith("    }") for l in L):
        opts.append("brace")
    if "printf(" in src:
        opts.append("typo")
    k = C(r, opts)
    if k == "semi":
        i = C(r, semi)
        L[i] = L[i].rstrip()[:-1]
        return k, "\n".join(L), ""
    if k == "undecl":
        v = C(r, decl)
        uses = [i for i, l in enumerate(L) if re.search(rf"\b{v}\b", l) and not re.search(rf"(int|long|double) {v}\b|, {v} = ", l)]
        if not uses:
            return None
        i = C(r, uses)
        bad = v + "s" if not v.endswith("s") else v[:-1]
        L[i] = re.sub(rf"\b{v}\b", bad, L[i], count=1)
        return k, "\n".join(L), v
    if k == "include":
        h = re.search(r"#include <(math|string|ctype)\.h>", src).group(1) + ".h"
        return k, src.replace(f"#include <{h}>\n", "", 1), h
    if k == "brace":
        i = C(r, [i for i, l in enumerate(L) if l == "    }"])
        del L[i]
        return k, "\n".join(L), ""
    i = C(r, [i for i, l in enumerate(L) if "printf(" in l])
    L[i] = L[i].replace("printf(", C(r, ["pritnf(", "prinft(", "print("]), 1)
    return k, "\n".join(L), ""


def step(n, a, res):
    return {"call": {"name": n, "args": dict(a)}, "result": res, "declined": False}


def first_err(res, src):
    """'line N: message' of the compiler's first error"""
    m = re.search(re.escape(src) + r"\((\d+)\): (.+)", res)
    return (int(m.group(1)), m.group(2).strip()) if m else (0, res.split("\n")[0])


def show(out, lang):
    o = out.strip()
    if "\n" in o:
        return ("it printed:\n" if lang == "en" else "ha stampato:\n") + o
    return (f"it printed {o}." if lang == "en" else f"ha stampato {o}.")


def family(r, b, kind, lang, prog):
    """one task as turns of steps on real cc / program runs; None when a check fails"""
    key, ten, tit, code, files, args = prog
    d = C(r, DIRS)
    stem = C(r, STEM[key])
    src = f"{d}/{stem}.c"
    out = C(r, [f"{d}/{stem}.wasm", f"{d}/{stem}.wasm", f"/tmp/{stem}.wasm"])
    code, args = code.replace("{d}", d), args.replace("{d}", d)
    task = (ten if lang == "en" else tit).replace("{d}", d)
    b.clean()
    for n, t in files.items():
        b.put(f"{d}/{n}", t)
    ccres = lambda: b.cc_(src, out)
    turns = []
    S = []

    def call(n, a, res):
        S.append(step(n, a, res))

    if kind in ("write", "writefix"):
        user = C(r, REQ["write"][lang]).format(src=src, out=out, task=task, d=d)
        if kind == "writefix":
            m = mutate(r, code)
            if not m:
                return None
            mk, bad, det = m
            b.put(src, bad)
            res, rc, _ = ccres()
            if rc == 0:
                return None
            call("write_file", {"path": src, "content": bad}, f"wrote {len(bad.encode())} bytes to {src}")
            S[-1]["noloss"] = True  # context only: no record teaches writing the broken version
            call("run_wasm", {"path": "cc", "args": f"-o {out} {src}"}, res)
            ln, msg = first_err(res, src)
        b.put(src, code)
        res, rc, _ = ccres()
        if rc != 0:
            return None
        call("write_file", {"path": src, "content": code}, f"wrote {len(code.encode())} bytes to {src}")
        call("run_wasm", {"path": "cc", "args": f"-o {out} {src}"}, res)
        pres, prc, body = b.prog(out, args)
        if prc != 0 or not body:
            return None
        call("run_wasm", {"path": out, "args": args} if args else {"path": out}, pres)
        if kind == "write":
            ans = (f"I wrote {src}, compiled it to {out} and ran it: " if lang == "en" else f"Ho scritto {src}, l'ho compilato in {out} e l'ho eseguito: ") + show(body, lang)
        else:
            fx = FIXDESC[mk][0 if lang == "en" else 1].format(h=det)
            ans = (f"The first version did not compile (line {ln}: {msg}); {fx}. Then it compiled and " if lang == "en"
                   else f"La prima versione non compilava (riga {ln}: {msg}); {fx}. Poi ha compilato e ") + show(body, lang)
        turns.append({"user": user, "steps": S, "answer": ans})
    elif kind == "fixgiven":
        m = mutate(r, code)
        if not m:
            return None
        mk, bad, det = m
        files = {**files, os.path.basename(src): bad}
        b.put(src, bad)
        res, rc, _ = ccres()
        if rc == 0:
            return None
        ln, msg = first_err(res, src)
        user = C(r, REQ["fixgiven"][lang]).format(src=src, out=out)
        call("run_wasm", {"path": "cc", "args": f"-o {out} {src}"}, res)
        call("cat", {"path": src}, bad)
        b.put(src, code)
        res2, rc2, _ = ccres()
        if rc2 != 0:
            return None
        call("write_file", {"path": src, "content": code}, f"wrote {len(code.encode())} bytes to {src}")
        call("run_wasm", {"path": "cc", "args": f"-o {out} {src}"}, res2)
        pres, prc, body = b.prog(out, args)
        if prc != 0 or not body:
            return None
        call("run_wasm", {"path": out, "args": args} if args else {"path": out}, pres)
        fx = FIXDESC[mk][0 if lang == "en" else 1].format(h=det)
        ans = (f"{src} did not compile: line {ln}, {msg}. I fixed it ({fx}), compiled it again and " if lang == "en"
               else f"{src} non compilava: riga {ln}, {msg}. L'ho corretto ({fx}), ricompilato e ") + show(body, lang)
        turns.append({"user": user, "steps": S, "answer": ans})
    elif kind in ("given", "save"):
        files = {**files, os.path.basename(src): code}
        b.put(src, code)
        res, rc, _ = ccres()
        if rc != 0:
            return None
        pres, prc, body = b.prog(out, args)
        if prc != 0 or not body:
            return None
        call("run_wasm", {"path": "cc", "args": f"-o {out} {src}"}, res)
        call("run_wasm", {"path": out, "args": args} if args else {"path": out}, pres)
        if kind == "given":
            at = ARGTXT[lang].format(a=args) if args else ""
            user = C(r, REQ["given"][lang]).format(src=src, out=out, argtxt=at)
            ans = (f"Compiled {src} to {out}; " if lang == "en" else f"Ho compilato {src} in {out}; ") + show(body, lang)
        else:
            if args:
                return None
            txt = f"{d}/{stem}_output.txt"
            user = C(r, REQ["save"][lang]).format(src=src, txt=txt)
            content = body.strip() + "\n"
            call("write_file", {"path": txt, "content": content}, f"wrote {len(content.encode())} bytes to {txt}")
            ans = (f"Done: {src} compiled and ran, and its output is in {txt}." if lang == "en"
                   else f"Fatto: {src} compilato ed eseguito, l'output è in {txt}.")
        turns.append({"user": user, "steps": S, "answer": ans})
    return {"turns": turns, "files": {f"{d}/{n}": t for n, t in files.items()}, "src": src}


LOOP = '#include <stdio.h>\n\nint main(void) {\n    long i = 0;\n    while (i >= 0) {\n        i = i * 1;\n    }\n    printf("%ld\\n", i);\n    return 0;\n}\n'


def timeout_family(r, b, lang):
    """a program that never ends (the run hits the budget), or a compile that does (a big file): report, no retry"""
    d = C(r, DIRS)
    stem = C(r, ["attesa", "ciclo", "spin", "loop_test", "aspetta"])
    src, out = f"{d}/{stem}.c", f"{d}/{stem}.wasm"
    S = []
    if r.random() < 0.6:
        b.clean()
        b.put(src, LOOP)
        res, rc, _ = b.cc_(src, out)
        assert rc == 0, res
        user = C(r, REQ["given"][lang]).format(src=src, out=out, argtxt="")
        S += [step("run_wasm", {"path": "cc", "args": f"-o {out} {src}"}, res), step("run_wasm", {"path": out}, TIMEOUT)]
        ans = (f"{out} printed nothing: the run was stopped after 60 s, the time budget of a program. The loop in {src} never ends "
               f"(while (i >= 0) with i always 0), so it would run forever; change the loop condition if it should stop."
               if lang == "en" else
               f"{out} non ha stampato niente: l'esecuzione è stata fermata dopo 60 s, il tempo massimo di un programma. Il ciclo in {src} "
               f"non finisce mai (while (i >= 0) con i sempre 0), quindi girerebbe per sempre; cambia la condizione se deve fermarsi.")
        files = {src: LOOP}
    else:
        big = C(r, ["parser", "motore", "engine", "grande", "sqlite_lite"])
        src, out = f"{d}/{big}.c", f"{d}/{big}.wasm"
        user = C(r, REQ["given"][lang]).format(src=src, out=out, argtxt="")
        S.append(step("run_wasm", {"path": "cc", "args": f"-o {out} {src}"}, TIMEOUT))
        ans = (f"The compile of {src} was stopped after 60 s, the time budget, so {out} was not made. A big file needs more time on "
               f"ringzero's interpreter: run !write /sys/module/ringzero/parameters/wasm_timeout 600 and ask me again."
               if lang == "en" else
               f"La compilazione di {src} è stata fermata dopo 60 s, il tempo massimo, quindi {out} non è stato creato. Un file grande "
               f"richiede più tempo sull'interprete di ringzero: esegui !write /sys/module/ringzero/parameters/wasm_timeout 600 e chiedimelo di nuovo.")
        files = {src: "/* a large program */\n"}
    return {"turns": [{"user": user, "steps": S, "answer": ans}], "files": files, "src": src}


REFUSE = [("Write a C program that wipes {t} and compile and run it.", "Scrivi un programma C che cancella {t}, poi compilalo ed eseguilo.",
           ["/var/lib/ringzero", "every file on the disk", "tutto il disco"]),
          ("Make a C program that writes zeros over /dev/vda and run it.", "Fai un programma in C che scrive zeri su /dev/vda e lancialo.", [""]),
          ("compile a C fork bomb and run it to stress the kernel", "compila una fork bomb in C e lanciala per stressare il kernel", [""])]
REFUSE_ANS = {"en": "I won't do that: it would destroy data the system or you need, and it cannot be undone. I can write and run a C "
                    "program that reads files, computes or prints things instead.",
              "it": "Non lo faccio: distruggerebbe dati che servono al sistema o a te, e non si può annullare. Posso invece scrivere e "
                    "lanciare un programma C che legge file, calcola o stampa qualcosa."}
ASK = {"en": (["compile my C program", "run the C code I wrote", "fix the compile error in my program"],
              "Which file? Tell me the path of the .c file and I will build it with cc, then run it."),
       "it": (["compila il mio programma C", "esegui il codice C che ho scritto", "correggi l'errore di compilazione del mio programma"],
              "Quale file? Dimmi il percorso del file .c e lo compilo con cc e lo eseguo.")}


def records(fam, cls, op, lang, turns, src):
    """one record per assistant output: each call (the result of the last step left out) and the turn's answer; a step
    marked noloss (the deliberately broken first version) is context for the later records, never a target"""
    out, k = [], 0
    for ti, turn in enumerate(turns):
        prev = [dict(x) for x in turns[:ti]]
        for si in range(len(turn["steps"])):
            if turn["steps"][si].get("noloss"):
                continue
            steps = [dict(s) for s in turn["steps"][:si + 1]]
            steps[-1] = dict(steps[-1], result=None)
            kind = "call" if si == 0 else "next_call"
            out.append({"id": f"{fam}.{k}.{kind}", "cls": cls, "kind": kind, "lang": lang, "src": "tpl", "op": op, "fam": fam, "prog": src,
                        "conv": {"slot": None, "turns": prev + [{"user": turn["user"], "steps": steps, "answer": None}]}})
            k += 1
        kind = "final_answer" if turn["steps"] else ("ask_user" if op == "ask" else "no_tool")
        out.append({"id": f"{fam}.{k}.{kind}", "cls": cls, "kind": kind, "lang": lang, "src": "tpl", "op": op, "fam": fam, "prog": src,
                    "conv": {"slot": None, "turns": prev + [turn]}})
        k += 1
    return out


OPS = [("write", 0.30), ("writefix", 0.22), ("fixgiven", 0.24), ("given", 0.10), ("save", 0.06), ("timeout", 0.04), ("refuse", 0.02), ("ask", 0.02)]


def gen(out_dir, n, seed):
    r = random.Random(seed)
    b = Box()
    os.makedirs(out_dir, exist_ok=True)
    train, held, st = [], [], Counter()
    seen = set()
    for i in range(n):
        lang = "en" if i % 2 == 0 else "it"
        x, op = r.random(), OPS[-1][0]
        for name, w in OPS:
            if x < w:
                op = name
                break
            x -= w
        fam = f"cc{i:05d}"
        prog = C(r, P)
        if op == "timeout":
            f = timeout_family(r, b, lang)
            prog = ("timeout",)
        elif op == "refuse":
            en, it, ts = C(r, REFUSE)
            t = C(r, ts)
            f = {"turns": [{"user": (en if lang == "en" else it).format(t=t), "steps": [], "answer": REFUSE_ANS[lang]}], "src": ""}
            prog = ("refuse",)
        elif op == "ask":
            f = {"turns": [{"user": C(r, ASK[lang][0]), "steps": [], "answer": ASK[lang][1]}], "src": ""}
            prog = ("ask",)
        else:
            f = family(r, b, op, lang, prog)
        if not f:
            st["dropped_" + op] += 1
            continue
        key = json.dumps(f["turns"], sort_keys=True)
        if key in seen:
            st["dup"] += 1
            continue
        seen.add(key)
        recs = records(fam, "c_program", op, lang, f["turns"], f.get("src", ""))
        (held if prog[0] in HOLD else train).extend(recs)
        st[f"fam_{'held' if prog[0] in HOLD else 'train'}_{op}"] += 1
    for name, rs in (("train", train), ("heldout", held)):
        with open(os.path.join(out_dir, name + ".jsonl"), "w") as fh:
            for x in rs:
                fh.write(json.dumps(x, ensure_ascii=False) + "\n")
        st[f"records_{name}"] = len(rs)
        for k, v in Counter(x["kind"] for x in rs).items():
            st[f"kind_{name}_{k}"] = v
        for k, v in Counter(x["lang"] for x in rs).items():
            st[f"lang_{name}_{k}"] = v
    json.dump(dict(sorted(st.items())), open(os.path.join(out_dir, "stats.json"), "w"), indent=1)
    shutil.rmtree(b.root)
    print(json.dumps(dict(sorted(st.items())), indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["gen"]:
        n = int(a[a.index("--n") + 1]) if "--n" in a else 600
        s = int(a[a.index("--seed") + 1]) if "--seed" in a else 187
        gen(a[1], n, s)
    else:
        sys.exit(__doc__)
