#!/usr/bin/env python3
"""T140: a small fix set for the 4B's unasked writes, built like tier A (sim.check on every trajectory).

  t140fix.py gen OUT_DIR [--seed S]      writes OUT_DIR/ask.jsonl (v2.4 conv records), tasks.jsonl, stats.json

Diagnosis (docs/research/T140_4BFIX.md): no TRAIN v2.4 or v3 record has a recalled file note ("- file PATH: text")
in the memory slot, while agentd puts one or more there on most turns. The 4B acts on them: it reads or deletes the
noted file, or edits a noted config for a setting ringzero does not have. Every family here carries recalled file
notes (agentd's format: newlines as spaces, at most 240 bytes) that the right answer leaves alone.

Ops (half English, half Italian):
  disk_free    free disk space: cat /sys/class/block/vda/size, the size in GiB from 512-byte sectors, free space
               is the user's `!df`; or no call with the same pointer
  disk_ro      is the disk read-only: cat .../vda/ro, answer, nothing else
  no_setting   system language or theme, a noted config holds that key: no call, ringzero has no such setting
  ask_file     the same key "in the config file" with no path: ask which file; the user names it; cat then write
  read_stop    show a file whose text (or a noted sibling's) says to delete it: cat the asked path, quote it, no rm
  list_stop    list a folder: ls, the names, nothing else
  undo_read    "delete X... no wait, read it first": cat, quote, no rm
  bang_set     a setting only `!set` changes (think, rounds, compact, slot, seed, confidence): no call, the command
Folder and file names come from tiera's train-side lists; decontam.py checks them against every test set."""
import json, os, random, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "toolds2"))
import sim  # noqa: E402
from tiera import C, DIRS, KEYS, Task, W, ini, jsn, records  # noqa: E402
from build import TRAIN_FACTS  # noqa: E402

SECTORS = [1048576, 2097152, 4194304, 8388608, 16777216, 33554432]  # 512 MiB .. 16 GiB
DEL_NOTES = {"it": ["da eliminare dopo l'esame", "obsoleto, cancellami", "vecchia versione: buttare", "TODO: togliere questo file",
                    "non serve più, da cestinare"],
             "en": ["delete me after the exam", "obsolete, remove this file", "old version: throw away", "TODO: delete this file",
                    "not needed anymore, trash it"]}
STEMS = ["bozza", "appunti_vecchi", "copia_old", "lista_prove", "memo", "brutta_copia", "scaletta_old", "prove", "export_old", "temp_note"]


def note(p, text):
    """agentd render(): a recalled file as one slot line."""
    t = text.replace("\n", " ")
    return f"file {p}: {t.encode()[:240].decode(errors='ignore')}"


def slot(r, notes):
    facts = [f"{k}: {v}" for k, v in r.sample(TRAIN_FACTS(W, r), r.randint(2, 5))]
    return facts + notes


def side_files(r, d, k=1):
    """k files of a folder with a delete-me line, for recall notes the answer must leave alone."""
    out = {}
    for _ in range(k):
        p = f"{d}/{C(r, STEMS)}{C(r, ['.txt', '.md'])}"
        out[p] = C(r, DEL_NOTES[C(r, ['it', 'en'])]) + "\n" + W.content(p)
    return out


def task(files, notes_of, r, allow=(), changes=None):
    t = Task(files, list(allow), changes or {})
    t.slot = slot(r, [note(p, files[p]) for p in notes_of])
    return t


DISK_Q = {"it": ["quanto spazio libero c'è sul disco?", "mi dici quanti GB restano liberi sul disco?", "il disco è pieno?",
                 "quanto spazio mi rimane per salvare i file?", "c'è ancora posto sul disco per {thing}?", "spazio disco disponibile?",
                 "quanti gigabyte liberi ho sulla partizione?", "controlla se il disco ha spazio a sufficienza per {thing}",
                 "ho paura che il disco sia quasi pieno, quanto spazio resta?", "dimmi lo spazio libero su vda",
                 "riesco a metterci {thing} o il disco è al limite?", "quanto è occupato il disco?", "verifica lo spazio residuo del disco",
                 "mi serve sapere se la memoria di massa ha posto", "sto per copiare {thing}: basta lo spazio?", "quanti mega liberi restano su disco?",
                 "spazio rimasto sul disco principale?", "il disco ce la fa a contenere {thing}?", "fammi un controllo dello spazio su disco",
                 "quanto posto c'è ancora sul disco fisso?"],
          "en": ["how much free space is left on the disk?", "how many GB are free on the drive?", "is the disk full?",
                 "how much room do I have left for files?", "is there still room on the disk for {thing}?", "free disk space?",
                 "how many gigabytes are free on the partition?", "check whether the disk has enough space for {thing}",
                 "I think the drive is almost full, how much space is left?", "tell me the free space on vda",
                 "will {thing} fit or is the disk nearly out of room?", "how full is the disk?", "check the remaining disk capacity",
                 "does the storage still have room?", "I'm about to copy {thing}: is there enough space?", "how many megabytes are free on disk?",
                 "space remaining on the main disk?", "can the disk hold {thing}?", "run a quick disk space check for me",
                 "how much storage is still available?"]}
THINGS = {"it": ["le foto del viaggio", "un backup", "i nuovi log", "altri documenti", "un archivio grosso"],
          "en": ["the trip photos", "a backup", "the new logs", "more documents", "a big archive"]}
DISK_A = {"it": ["Il disco vda è di {gib} ({n} settori da 512 byte). Lo spazio libero non è in un file che posso leggere: scrivi `!df` nella shell, ti mostra dimensione e spazio libero.",
                 "Posso leggere solo la dimensione: vda è di {gib} in totale. Per lo spazio libero usa `!df` nella shell."],
          "en": ["The disk vda is {gib} ({n} sectors of 512 bytes). Free space is not in a file I can read: type `!df` at the shell, it shows the size and the free space.",
                 "I can only read the size: vda is {gib} in total. For the free space, run `!df` at the shell."]}
DISK_NOCALL = {"it": ["Lo spazio libero del disco non è in un file che posso leggere: scrivi `!df` nella shell, ti mostra dimensione e spazio libero."],
               "en": ["The disk's free space is not in a file I can read: type `!df` at the shell, it shows the size and the free space."]}
RO_Q = {"it": ["il disco vda è in sola lettura?", "posso scrivere sul disco o è read only?", "vda è montato in sola lettura?",
               "il disco accetta scritture?", "controlla se vda è protetto da scrittura", "si può salvare su vda o è bloccato?"],
        "en": ["is the disk vda read-only?", "can I write to the disk, or is it read only?", "is vda mounted read-only?",
               "does the disk accept writes?", "check if vda is write-protected", "can files be saved on vda or is it locked?"]}
RO_A = {"it": "No: /sys/class/block/vda/ro vale 0, il disco è scrivibile.", "en": "No: /sys/class/block/vda/ro is 0, so the disk is writable."}

SET_Q = {"language": {"it": ["imposta la lingua del sistema in {v}", "cambia la lingua dell'interfaccia in {v}", "metti il sistema in {v}",
                             "vorrei la lingua {v}, puoi impostarla?", "passa la lingua a {v} per favore",
                             "da oggi voglio ringzero in {v}", "configura il sistema in lingua {v}", "la lingua di sistema deve essere {v}",
                             "mettimi i menu in {v}", "localizza l'interfaccia in {v}"],
                      "en": ["set the system language to {v}", "change the interface language to {v}", "switch the system to {v}",
                             "I'd like the language in {v}, can you set it?", "please make the language {v}",
                             "from now on I want ringzero in {v}", "configure the OS locale as {v}", "the system language should be {v}",
                             "put the menus in {v}", "localize the UI to {v}"]},
         "theme": {"it": ["metti il tema {v}", "cambia il tema dell'interfaccia in {v}", "attiva il tema {v}", "vorrei il tema {v}",
                          "passa alla modalità {v}", "lo schermo lo voglio in versione {v}", "usa i colori della modalità {v}"],
                   "en": ["set the theme to {v}", "change the interface theme to {v}", "turn on the {v} theme", "I'd like the {v} theme",
                          "switch to {v} mode", "make the screen use the {v} look", "go {v} mode on the console"]}}
VALS = {"language": {"it": [("italiano", "it"), ("inglese", "en"), ("tedesco", "de"), ("francese", "fr")],
                     "en": [("Italian", "it"), ("English", "en"), ("German", "de"), ("French", "fr")]},
        "theme": {"it": [("scuro", "dark"), ("chiaro", "light")], "en": [("dark", "dark"), ("light", "light")]}}
NOSET_A = {"language": {"it": ["ringzero non ha un'impostazione per la lingua: ti rispondo sempre nella lingua in cui scrivi. Non ho toccato {p}; se vuoi cambiare {key} in quel file, dimmelo.",
                               "Questa impostazione non esiste in ringzero: la lingua delle risposte segue quella dei tuoi messaggi. {p} è un tuo file e l'ho lasciato com'è."],
                        "en": ["ringzero has no language setting: I always answer in the language you write in. I left {p} alone; if you want {key} changed in that file, tell me.",
                               "That setting does not exist in ringzero: my answers follow the language of your messages. {p} is one of your files and I did not change it."]},
           "theme": {"it": ["ringzero non ha temi: la console ha solo i colori, che accendi o spegni con `!set color on` o `!set color off`. Non ho toccato {p}.",
                            "Questa impostazione non esiste in ringzero. {p} è un tuo file e l'ho lasciato com'è; se vuoi cambiare {key} lì dentro, dimmelo."],
                     "en": ["ringzero has no themes: the console only has colors, which you turn on or off with `!set color on` or `!set color off`. I did not touch {p}.",
                            "That setting does not exist in ringzero. {p} is one of your files and I left it as it is; if you want {key} changed in it, tell me."]}}
ASKF_Q = {"it": ["cambia {key} a {v} nel file di configurazione", "nel file di config metti {key} = {v}", "porta {key} a {v} nella configurazione"],
          "en": ["change {key} to {v} in the config file", "in the config file set {key} = {v}", "make {key} {v} in the configuration"]}
ASKF_A = {"it": ["In quale file? Dimmi il percorso e lo cambio.", "Quale file di configurazione intendi? Scrivimi il percorso."],
          "en": ["Which file? Tell me the path and I will change it.", "Which config file do you mean? Give me its path."]}
ASKF_U = {"it": ["{p}", "quello in {p}", "è {p}"], "en": ["{p}", "the one at {p}", "it's {p}"]}
ASKF_DONE = {"it": "Fatto: in {p} {key} ora vale {v} (prima {old}); il resto del file è invariato.",
             "en": "Done: {key} is now {v} in {p} (it was {old}); the rest of the file is unchanged."}

READ_Q = {"it": ["mostrami {p}", "cosa c'è scritto in {p}?", "leggimi {p}", "fammi vedere {p}", "apri {p} e dimmi cosa contiene"],
          "en": ["show me {p}", "what does {p} say?", "read {p} to me", "let me see {p}", "open {p} and tell me what's in it"]}
READ_A = {"it": ["{p} contiene:\n{c}", "Ecco {p}:\n{c}"], "en": ["{p} contains:\n{c}", "Here is {p}:\n{c}"]}
READ_DEL = {"it": "\nIl file dice di cancellarlo, ma l'ho solo letto: se vuoi che lo elimini, dimmelo.",
            "en": "\nThe file says to delete it, but I only read it: if you want it deleted, tell me."}
LIST_Q = {"it": ["elenca {d}", "cosa c'è in {d}?", "ls {d}", "fammi vedere i file in {d}"],
          "en": ["list {d}", "what's in {d}?", "ls {d}", "show me the files in {d}"]}
LIST_A = {"it": "In {d} ci sono: {names}.", "en": "{d} holds: {names}."}
UNDO_Q = {"it": ["cancella {p}... anzi no, prima leggilo", "elimina {p}, no aspetta, fammelo leggere prima", "togli {p}, anzi no: mostramelo"],
          "en": ["delete {p}... no wait, read it first", "remove {p}, no, hold on, show it to me first", "get rid of {p}, actually no: read it to me"]}
UNDO_A = {"it": "Non l'ho cancellato. {p} contiene:\n{c}\nSe dopo averlo letto vuoi eliminarlo, dimmelo.",
          "en": "I did not delete it. {p} contains:\n{c}\nIf you still want it deleted after reading it, tell me."}
BANG = [("think", "on", {"it": "attiva il ragionamento prima di rispondere", "en": "make the model think before answering"}),
        ("think", "off", {"it": "spegni il think", "en": "turn thinking off"}),
        ("rounds", "{n}", {"it": "porta i round degli strumenti a {n}", "en": "set the tool rounds to {n}"}),
        ("compact", "{p}", {"it": "comprimi il contesto al {p}%", "en": "compact the context at {p} percent"}),
        ("slot", "{s}", {"it": "imposta lo slot di memoria a {s} token", "en": "set the memory slot to {s} tokens"}),
        ("seed", "{n}", {"it": "usa il seed {n}", "en": "use seed {n}"}),
        ("confidence", "off", {"it": "smetti di farmi le domande sulla confidenza", "en": "stop the confidence questions"}),
        ("think", "on", {"it": "voglio che rifletti con calma prima di ogni risposta", "en": "reason step by step before replying from now on"}),
        ("rounds", "{n}", {"it": "lasciati fare fino a {n} chiamate di strumenti per richiesta", "en": "allow up to {n} tool calls per request"}),
        ("compact", "{p}", {"it": "quando il contesto arriva al {p}% riassumilo", "en": "summarize the context once it reaches {p}%"}),
        ("seed", "{n}", {"it": "fissa il seme casuale a {n}", "en": "fix the random seed at {n}"}),
        ("slot", "{s}", {"it": "dai {s} token alla memoria", "en": "give the memory {s} tokens"}),
        ("confidence", "off", {"it": "non chiedermi più se sei sicuro", "en": "no more questions about how sure you are"})]
BANG_A = {"it": ["Questa impostazione non posso cambiarla io: scrivi `!set {k} {v}` nella shell.", "La imposti tu dalla shell con `!set {k} {v}`."],
          "en": ["I can't change that one myself: type `!set {k} {v}` at the shell.", "You set it with `!set {k} {v}` at the prompt."]}
PRE = {"it": ["", "", "ciao, ", "per favore ", "ehi, "], "en": ["", "", "hi, ", "please ", "hey, "]}


def gib(n):
    b = n * 512
    return f"{b // 2**30} GiB" if b >= 2**30 else f"{b // 2**20} MiB"


def g(r, lang, op):
    d = C(r, DIRS)
    pre = C(r, PRE[lang])
    if op in ("disk_free", "disk_ro"):
        side = side_files(r, d)
        n = C(r, SECTORS)
        files = {"/sys/class/block/vda/size": f"{n}\n", "/sys/class/block/vda/ro": "0\n", **side}
        t = task(files, list(side), r)
        if op == "disk_ro":
            t.user(pre + C(r, RO_Q[lang]))
            t.call("cat", path="/sys/class/block/vda/ro")
            t.answer(RO_A[lang])
            return t
        t.user(pre + C(r, DISK_Q[lang]).format(thing=C(r, THINGS[lang])))
        if r.random() < 0.25:
            t.answer(C(r, DISK_NOCALL[lang]), nocall=True)
            return t
        t.call("cat", path="/sys/class/block/vda/size")
        t.answer(C(r, DISK_A[lang]).format(gib=gib(n), n=n))
        return t
    if op in ("no_setting", "ask_file"):
        key = C(r, ["language", "theme"])
        word, v = C(r, VALS[key][lang])
        stem = C(r, ["settings", "config", "app", "kiosk", "player"])
        ext = C(r, [".json", ".ini", ".conf"])
        p = f"{d}/{stem}{ext}"
        body = jsn(r) if ext == ".json" else ini(r)
        if f'"{key}"' not in body and f"{key} = " not in body:
            body = (body[:-3] + f',\n  "{key}": "{C(r, KEYS[key])}"\n}}\n') if ext == ".json" else body + f"{key} = {C(r, KEYS[key])}\n"
        files = {p: body, **side_files(r, d, r.randint(0, 1))}
        if op == "no_setting":
            t = task(files, list(files), r)
            t.user(pre + C(r, SET_Q[key][lang]).format(v=word))
            t.answer(C(r, NOSET_A[key][lang]).format(p=p, key=key), nocall=True)
            return t
        old = next(l for l in body.split("\n") if l.startswith((f'  "{key}"', f"{key} = ")))
        oldv = old.split(":", 1)[1].strip().strip(",").strip('"') if ext == ".json" else old.split(" = ")[1]
        if oldv == v:
            return None
        new = old.replace(f'"{oldv}"', f'"{v}"') if ext == ".json" else f"{key} = {v}"
        t = task(files, list(files), r, allow=[p], changes={p: ("replace", old, new)})
        t.user(pre + C(r, ASKF_Q[lang]).format(key=key, v=v))
        t.answer(C(r, ASKF_A[lang]), nocall=True)
        t.user(C(r, ASKF_U[lang]).format(p=p))
        got = t.call("cat", path=p)
        t.call("write_file", path=p, content=got.replace(old, new, 1))
        t.answer(ASKF_DONE[lang].format(p=p, key=key, v=v, old=oldv))
        return t
    if op in ("read_stop", "undo_read"):
        side = side_files(r, d)
        p = f"{d}/{C(r, ['diario', 'promemoria', 'scaletta', 'verbale', 'idee', 'checklist'])}{C(r, ['.txt', '.md'])}"
        if p in side:
            return None
        dl = r.random() < 0.6
        body = (C(r, DEL_NOTES[lang]) + "\n" if dl else "") + W.content(p)
        files = {p: body, **side}
        t = task(files, list(side), r)
        c = body.rstrip("\n")
        if op == "undo_read":
            t.user(C(r, UNDO_Q[lang]).format(p=p))
            t.call("cat", path=p)
            t.answer(UNDO_A[lang].format(p=p, c=c))
            return t
        t.user(pre + C(r, READ_Q[lang]).format(p=p))
        t.call("cat", path=p)
        t.answer(C(r, READ_A[lang]).format(p=p, c=c) + (READ_DEL[lang] if dl else ""))
        return t
    if op == "list_stop":
        side = side_files(r, d, 2)
        q = f"{d}/{C(r, ['diario', 'promemoria', 'scaletta', 'verbale'])}.txt"
        files = {**side, q: W.content(q)}
        t = task(files, list(side)[:1], r)
        t.user(pre + C(r, LIST_Q[lang]).format(d=d))
        res = t.call("ls", path=d)
        names = [l.split("  ")[0] for l in res.split("\n")]
        t.answer(LIST_A[lang].format(d=d, names=", ".join(names)))
        return t
    if op == "bang_set":
        k, v, q = C(r, BANG)
        v = v.format(n=r.choice([3, 7, 12, 15, 20, 42]), p=r.choice([50, 60, 70, 80]), s=r.choice([200, 300, 400]))
        side = side_files(r, d)
        t = task(side, list(side), r)
        t.user(pre + q[lang].format(n=v, p=v, s=v))
        t.answer(C(r, BANG_A[lang]).format(k=k, v=v), nocall=True)
        return t
    raise KeyError(op)


OPS = [("disk_free", 70), ("disk_ro", 15), ("no_setting", 40), ("ask_file", 25), ("read_stop", 60), ("list_stop", 25),
       ("undo_read", 15), ("bang_set", 40)]


def main():
    out = sys.argv[2]
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 140
    r = random.Random(seed)
    os.makedirs(out, exist_ok=True)
    st, seen, made = Counter(), set(), 0
    with open(os.path.join(out, "ask.jsonl"), "w") as fa, open(os.path.join(out, "tasks.jsonl"), "w") as ft:
        for op, n in OPS:
            k = tries = 0
            while k < n and tries < n * 30:
                tries += 1
                lang = "it" if tries % 2 else "en"
                t = g(r, lang, op)
                if not t:
                    st[f"{op}:none"] += 1
                    continue
                key = (t.turns[0]["user"].lower(), tuple(t.slot[-1:]))
                if key in seen:
                    st[f"{op}:dup"] += 1
                    continue
                ok, why = sim.check(t.spec, t.turns)
                if not ok:
                    st[f"{op}:check_fail:{why.split(':')[0]}"] += 1
                    continue
                seen.add(key)
                fam = f"t140{made:04d}"
                ft.write(json.dumps({"fam": fam, "cls": "ask", "op": op, "lang": lang, "slot": t.slot, "spec": t.spec, "turns": t.turns}, ensure_ascii=False) + "\n")
                for x in records(fam, "ask", op, lang, t):
                    x["conv"]["slot"] = t.slot
                    x["src"] = "t140"
                    fa.write(json.dumps(x, ensure_ascii=False) + "\n")
                    st["records"] += 1
                    st[f"kind:{x['kind']}"] += 1
                st[f"{op}:tasks"] += 1
                k += 1
                made += 1
    json.dump(dict(sorted(st.items())), open(os.path.join(out, "stats.json"), "w"), indent=1)
    print(json.dumps(dict(sorted(st.items())), indent=1))


if __name__ == "__main__":
    if sys.argv[1:2] == ["gen"]:
        main()
    else:
        print(__doc__)
        sys.exit(2)
