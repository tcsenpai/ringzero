#!/usr/bin/env python3
"""boottest.py ISO bios|uefi OUTDIR [SMP] [CMD ...] : boot ISO in QEMU/KVM headless (guest RAM MEM=6G, the
default since the embedder), log serial with host timestamps, type each CMD at the ringzero prompt (one per prompt), stop at the prompt after the
last CMD ("CMD ^C3" sends Ctrl-C 3 s after CMD, "WAIT N" sends nothing for N s; CONFIRM=n answers y/N questions no) (or at PANIC/EXCEPTION/M0 FAIL, or TIMEOUT s, default 900), save a screenshot as PNG. DISK=build/disk.img attaches a
virtio-blk data disk like the make run targets. NET=1 adds a virtio-net NIC (QEMU user networking, as make run).
T76c: these items run right after the item before them, without waiting for a prompt (for a program that is running):
"MON CMD" a QEMU monitor command (sendkey f4, mouse_move 5 5, ...), "SLEEP N", "SHOT NAME" a screenshot NAME.png,
"MOVE X Y" the PS/2 mouse to screen pixel X,Y (the first one homes it at 0,0), "CLICK", "DCLICK" (left button)."""
import atexit, os, re, shutil, signal, socket, subprocess, sys, time
from screenshot import mon, ppm_to_png

iso, mode, out = sys.argv[1], sys.argv[2], sys.argv[3]
smp = sys.argv[4] if len(sys.argv) > 4 else "8"
cmds = sys.argv[5:]
shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
mem = os.environ.get("MEM", "6G")
avail = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) // 1024
want = int(mem.rstrip("G")) * 1024 + 2048
if avail < want: sys.exit(f"refusing to start a {mem} guest: only {avail} MiB available (want > {want})")
ser_path, mon_path = f"{out}/ser", f"{out}/mon"
cmd = ["qemu-system-x86_64", "-enable-kvm", "-cpu", "host", "-M", "q35", "-m", mem, "-smp", smp,
       "-cdrom", iso, "-boot", "d", "-vga", "std", "-display", "none", "-no-reboot",
       "-serial", f"unix:{ser_path},server,nowait", "-monitor", f"unix:{mon_path},server,nowait"]
if os.environ.get("DISK"):
    cmd += ["-drive", f"file={os.environ['DISK']},if=none,id=disk0,format=raw", "-device", "virtio-blk-pci,drive=disk0"]
if os.environ.get("NET") == "1":
    cmd += ["-netdev", "user,id=net0", "-device", "virtio-net-pci,netdev=net0"]
if mode == "uefi":
    shutil.copy("/usr/share/edk2/ovmf/OVMF_VARS.fd", f"{out}/vars.fd")
    cmd += ["-drive", "if=pflash,format=raw,readonly=on,file=/usr/share/edk2/ovmf/OVMF_CODE.fd",
            "-drive", f"if=pflash,format=raw,file={out}/vars.fd"]

def pump(secs):
    """wait, reading the serial line meanwhile: QEMU stalls the guest's UART while nobody reads it"""
    global buf, last_rx
    end = time.time() + secs
    while True:
        try:
            d = ser.recv(65536)
            if d: buf = re.sub(rb"\x1b\[[0-9;]*m", b"", buf + d); last_rx = time.time()
        except socket.timeout: pass
        if time.time() >= end: return

def monq(cmds, gap=0.05):
    """several monitor commands on one connection, gap seconds apart (mon() waits 0.5 s per command)"""
    s = socket.socket(socket.AF_UNIX); s.connect(mon_path); s.settimeout(0.5)
    try: s.recv(4096)
    except OSError: pass
    for c in cmds: s.sendall((c + "\n").encode()); pump(gap)
    s.close()

def steps(d):
    return [d // abs(d) * min(100, abs(d) - 100 * k) for k in range((abs(d) + 99) // 100)] if d else []

pos = None
def imm(c):
    global pos
    if c.startswith("MON "): monq([c[4:]])
    elif c.startswith("SLEEP "): pump(float(c[6:]))
    elif c.startswith("SHOT "):
        mon(mon_path, f"screendump {out}/{c[5:]}.ppm"); pump(1); ppm_to_png(f"{out}/{c[5:]}.ppm", f"{out}/{c[5:]}.png")
    elif c.startswith("MOVE "):
        x, y = map(int, c[5:].split())
        if pos is None: monq(["mouse_move -100 -100"] * 40 + ["mouse_move 0 0"] * 3, gap=0.1); pos = (0, 0)
        dx, dy = steps(x - pos[0]), steps(y - pos[1])
        monq([f"mouse_move {a} {b}" for a, b in zip(dx + [0] * len(dy), dy + [0] * len(dx))][:max(len(dx), len(dy))], gap=0.1); pos = (x, y)
        # QEMU keeps what did not fit its PS/2 queue until the next mouse event: empty moves flush it
        monq(["mouse_move 0 0"] * 3, gap=0.3)
    elif c == "CLICK": monq(["mouse_button 1", "mouse_button 0"])
    elif c == "DCLICK": monq(["mouse_button 1", "mouse_button 0", "mouse_button 1", "mouse_button 0"])
    tlog.write(f"[{time.time() - t0:7.2f}s] (host) {c}\n"); tlog.flush()
IMM = ("MON ", "SLEEP ", "SHOT ", "MOVE ", "CLICK", "DCLICK")

t0 = time.time()
p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def stop():
    """QEMU never outlives this script (a timeout or a dropped ssh session left 6-8G guests running)"""
    if p.poll() is None:
        p.terminate()
        try: p.wait(timeout=10)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
atexit.register(stop)
for sig in (signal.SIGTERM, signal.SIGHUP): signal.signal(sig, lambda *_: sys.exit(1))
ser = None
while ser is None and time.time() - t0 < 30 and p.poll() is None:
    try: ser = socket.socket(socket.AF_UNIX); ser.connect(ser_path)
    except OSError: ser = None; time.sleep(0.1)
if ser is None: stop(); sys.exit(f"QEMU did not open {ser_path} (exit {p.returncode})")
ser.settimeout(0.05)
buf, stamps, prompts, sent, answered, wait_until = b"", [], 0, 0, 0, 0
tlog, last_rx = open(f"{out}/timed.log", "w"), time.time()
while time.time() - t0 < int(os.environ.get("TIMEOUT", "900")) and p.poll() is None:
    try:
        d = ser.recv(65536)
        if not d: break
        buf = re.sub(rb"\x1b\[[0-9;]*m", b"", buf + d); last_rx = time.time()  # T46: role colors stripped
    except socket.timeout: pass
    while b"\n" in buf:
        l, buf = buf.split(b"\n", 1)
        stamps.append((time.time() - t0, l.decode(errors="replace").rstrip("\r")))
        tlog.write(f"[{stamps[-1][0]:7.2f}s] {stamps[-1][1]}\n"); tlog.flush()
    text = "\n".join(l for _, l in stamps) + buf.decode(errors="replace")
    # T112: every fault dump (exception or panic) ends with "-> halt": stop there, not at its first line
    if any(k in text for k in ("-> halt", "M0 FAIL", "model_init failed")): break
    if stamps and time.time() - last_rx > 180: break  # silent for 3 min after output started: hung
    if not stamps and not buf and time.time() - t0 > 120: break  # no serial output at all in 2 min: not booting
    # T21: CONFIRM=n answers every y/N question no (never yes: the human gate stays closed in tests)
    if os.environ.get("CONFIRM") == "n" and text.count("[y/N]") > answered:
        answered = text.count("[y/N]"); time.sleep(0.5); ser.sendall(b"n\r")
    n_prompts = len(re.findall(r"ringzero(?:\[[^\]\n]*\])?> ", text))
    if wait_until and time.time() >= wait_until and re.search(r"ringzero(?:\[[^\]\n]*\])?> $", text):
        wait_until, prompts = 0, n_prompts - 1  # idle at a prompt again: handle it as a new one
    if n_prompts > prompts and not wait_until:
        prompts = n_prompts
        n_imm = sent
        while sent < len(cmds) and cmds[sent].startswith(IMM): imm(cmds[sent]); sent += 1
        if sent == len(cmds) and sent > n_imm: break
        if sent < len(cmds) and cmds[sent].startswith("WAIT "):
            # T21 "WAIT N": send nothing for N s, then go on at the next idle prompt (kernel event turns run meanwhile)
            wait_until = time.time() + float(cmds[sent][5:]); sent += 1
        elif sent < len(cmds):
            c, _, k = cmds[sent].partition(" ^C")  # "CMD ^C3": type CMD, then Ctrl-C after 3 s
            time.sleep(0.2); ser.sendall((c + "\r").encode()); sent += 1
            if k: time.sleep(float(k)); ser.sendall(b"\x03")
        else:
            break
        while sent < len(cmds) and cmds[sent].startswith(IMM): imm(cmds[sent]); sent += 1
if buf:
    stamps.append((time.time() - t0, buf.decode(errors="replace"))); tlog.write(f"[{stamps[-1][0]:7.2f}s] {stamps[-1][1]}\n")
tlog.close()
try: time.sleep(1); mon(mon_path, f"screendump {out}/screen.ppm"); time.sleep(1)
except OSError: pass
stop()
if not os.path.exists(f"{out}/screen.ppm"): print(open(f"{out}/timed.log").read()); sys.exit("no screendump")

ppm_to_png(f"{out}/screen.ppm", f"{out}/screen.png")
log = "\n".join(l for _, l in stamps)
at = lambda k: next((round(t, 2) for t, l in stamps if k in l), None)
res = "PASS" if "SELFTEST PASS" in log else "FAIL" if "SELFTEST FAIL" in log else \
      "CRASH" if ("PANIC" in log or "EXCEPTION" in log) else \
      "n/a" if "SELFTEST n/a" in log else "TIMEOUT"  # 4B: no golden, the prompt is the check
print(f"[{mode} smp={smp}] banner at {at('ringzero Qwen')}s, selftest {res}, {sent}/{len(cmds)} commands sent")
print(open(f"{out}/timed.log").read())
