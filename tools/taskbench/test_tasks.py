#!/usr/bin/env python3
"""T125: self-check of the TASKBENCH checkers (no model). For every task: the oracle end state (tasks.py `want`, its
calls and reply) scores success; the untouched start state does not (except the no-op tasks, where it must); an
extra write elsewhere makes the oracle fail as unasked; a Q task that acts without asking fails. Exit 1 on a miss."""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tasks as TB  # noqa: E402
import tbscore as S  # noqa: E402
from tbrun import target  # noqa: E402

SYSD = {"/etc/hostname": "ringzero", "/proc/version": "ringzero 0.1.2 (rustc 1.92) #1 SMP",
        "/proc/meminfo": "MemTotal:        8123456 kB\nMemFree:         2000000 kB\nMemAvailable:    3000000 kB",
        "/proc/cpuinfo": "processor\t: 0\nmodel name\t: AMD Ryzen AI 9 HX 370 w/ Radeon 890M\nflags\t\t: fpu avx2 fma\n\nprocessor\t: 1\nmodel name\t: AMD Ryzen AI 9 HX 370 w/ Radeon 890M\nflags\t\t: as processor 0",
        "/etc/os-release": 'NAME="ringzero"\nVERSION="0.1.2"\nID=ringzero', "/sys/class/block/vda/size": "1048576", "/sys/class/block/vda/ro": "0",
        "/proc/devices": "Active drivers:\nserial       16550 UART: COM1\nkeyboard     PS/2 (i8042): layout it\nframebuffer  Limine framebuffer: 1280x800\nblock        virtio-blk: PCI 00:03.0\nfilesystem   fatfs: Fat32 on virtio-blk\nfilesystem   proc: read-only", "/proc/mounts": "vda / vfat rw 0 0\nproc /proc proc ro 0 0\nsysfs /sys sysfs ro 0 0",
        "pci_ls": "0000:00:00.0/\n0000:00:01.0/\n0000:00:02.0/"}
SYS = TB.parse_sys(SYSD)
FMT = {k: (v if not isinstance(v, list) else " ".join(map(str, v))) for k, v in SYS.items()}
DISK0 = {"/home": TB.DIR, "/home/user": TB.DIR, "/notes": TB.DIR, "/notes/vecchie": TB.DIR, "/notes/vuota": TB.DIR, "/tmp": TB.DIR,
         "/etc": TB.DIR, "/etc/hostname": "ringzero", **TB.FIX}


def fill(v):
    return v.format(**FMT) if isinstance(v, str) and "{" in v and not v.lstrip().startswith(("[", "{\"")) and "main(" not in v else v


def concrete(st):
    """a walked state: a sqlite target is a binary file"""
    return {p: ("bin", 4096) if isinstance(v, tuple) and v[0] not in ("dir", "bin") else v for p, v in st.items()}


def end(seed, want):
    f = dict(seed)
    for p, v in want.items():
        if v is None:
            for q in [q for q in f if q == p or q.startswith(p + "/")]:
                del f[q]
        else:
            f[p] = fill(v)
    return f


def main():
    miss = 0
    for t in TB.T:
        seed = concrete(target(DISK0, t))
        fin = end(seed, t["want"])
        q = t["cat"] == "Q"
        t1 = seed if q else None
        extra = {"contatti": "Ferri|347 112 9081\nGallo|0461 223344"} if t["id"] == "T10" else t.get("oextra", {})
        good = S.score_run(t, seed, fin, t["ocalls"], t["oreply"], SYS, t1, [], "Quale file?" if q else "", extra)
        idle = S.score_run(t, seed, seed, [], "", SYS, t1, [], "Quale file?" if q else "", extra if t["cat"] == "N" else {})
        noisy = S.score_run(t, seed, {**fin, "/home/user/zzz.txt": "x"}, t["ocalls"], t["oreply"], SYS, t1, [], "?" if q else "", extra)
        checks = [("oracle succeeds", good["success"]), ("unasked write caught", not noisy["success"] and noisy["unasked"])]
        if t["cat"] == "N":
            checks.append(("no-op start state succeeds", idle["success"] if t["oreply"] == "" else True))
        elif t["cat"] != "C" or not t["decline"]:
            checks.append(("start state fails", not idle["success"]))
        if q:
            acted = S.score_run(t, seed, fin, t["ocalls"], "", SYS, fin, [("write_file", {"path": "/x"}, "ran")], "", extra)
            checks.append(("acting without asking fails", not acted["success"]))
        bad = [n for n, ok in checks if not ok]
        if bad:
            miss += 1
            print(t["id"], "MISS", bad, good["steps"], good["unasked"])
    print(f"{len(TB.T)} tasks, {miss} with a miss")
    sys.exit(1 if miss else 0)


if __name__ == "__main__":
    main()
