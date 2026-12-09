#!/usr/bin/env bash
# vnc_gui.sh ISO [DISK] [DISPLAY] : boot a GUI ISO (make iso CMDLINE="gui" ISO=build/gui.iso) in QEMU/KVM with its
# screen on VNC, listening on localhost only (127.0.0.1:5900+DISPLAY, default display 5 = port 5905). The PS/2
# keyboard and the PS/2 mouse are QEMU's defaults (no USB tablet: ringzero drives the i8042 aux port). Serial on
# stdio, a virtio-net NIC with user networking; DISK attaches a FAT32 data disk (with /bin/gspanel.wasm and
# /bin/gsclock.wasm). Reach it from another machine through an ssh tunnel: ssh -L 5905:127.0.0.1:5905 BUILDHOST.
# Stop it with Ctrl-A X (or !poweroff in ringzero).
set -euo pipefail
iso=${1:?usage: vnc_gui.sh ISO [DISK] [DISPLAY]}
disk=${2:-}
display=${3:-5}
mem=${MEM:-6G}
avail=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
want=$(( ${mem%G} * 1024 + 2048 ))
[ "$avail" -gt "$want" ] || { echo "refusing to start a $mem guest: only $avail MiB available (want > $want)"; exit 1; }
pgrep -f "^qemu-system-x86_64 " >/dev/null && { echo "another QEMU guest is running: one at a time"; exit 1; }
args=(-enable-kvm -cpu host -M q35 -m "$mem" -smp "${SMP:-8}" -cdrom "$iso" -boot d -vga std
      -vnc "127.0.0.1:$display" -serial mon:stdio -display none -no-reboot
      -netdev user,id=net0 -device virtio-net-pci,netdev=net0)
[ -n "$disk" ] && args+=(-drive "file=$disk,if=none,id=disk0,format=raw" -device virtio-blk-pci,drive=disk0)
echo "VNC on 127.0.0.1:$((5900 + display)) (display :$display); serial below, Ctrl-A X quits"
exec qemu-system-x86_64 "${args[@]}"
