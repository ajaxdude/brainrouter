#!/usr/bin/env python3
"""Test stand-in for `systemctl --user` and `systemd-run --user`."""
import os, signal, subprocess, sys, time
state = os.environ["FAKE_STATE"]
pidfile = os.path.join(state, "engine.pid")
with open(os.path.join(state, "calls.log"), "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\n")

def alive():
    try:
        os.kill(int(open(pidfile).read()), 0)
        return True
    except (OSError, ValueError):
        return False

if sys.argv[1] == "run":  # systemd-run: run argv after "--"
    argv = sys.argv[sys.argv.index("--") + 1:]
    p = subprocess.Popen(argv, start_new_session=True)
    open(pidfile, "w").write(str(p.pid))
    sys.exit(0)
cmd = [a for a in sys.argv[1:] if not a.startswith("--")][0]
if os.path.exists(os.path.join(state, "systemd_broken")) and cmd in ("stop", "is-active", "show"):
    sys.exit(1)  # the bus is unreachable: neither stops nor answers
if os.path.exists(os.path.join(state, "systemd_activating")):
    if cmd == "show":
        print("ActiveState=activating\nJob=7")
        sys.exit(0)
    sys.exit(1 if cmd == "stop" else 3)  # a start in progress that stop does not cancel
if cmd == "show":
    print(f"ActiveState={'active' if alive() else 'inactive'}\nJob=")
    sys.exit(0)
if cmd == "stop":
    if alive():
        os.kill(int(open(pidfile).read()), signal.SIGTERM)
        time.sleep(0.2)
    sys.exit(0)
if cmd == "is-active":
    sys.exit(0 if alive() else 3)
sys.exit(0)  # reset-failed etc.
