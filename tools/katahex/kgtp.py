"""Minimal GTP client for KataHex.

Paths come from environment variables (defaults are relative to this folder):
  KATAHEX_BIN    engine binary          (default: bin/katahex, or bin/katahex.exe on Windows)
  KATAHEX_MODEL  network file           (default: models/hex3_27x_b28.bin.gz)
  KATAHEX_CFG    config file            (default: label.cfg)
"""
import os, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))


def _path(env, default):
    p = os.environ.get(env, default)
    return p if os.path.isabs(p) else os.path.join(HERE, p)


class Kata:
    def __init__(self):
        exe = _path("KATAHEX_BIN", os.path.join("bin", "katahex.exe" if os.name == "nt" else "katahex"))
        model = _path("KATAHEX_MODEL", os.path.join("models", "hex3_27x_b28.bin.gz"))
        cfg = _path("KATAHEX_CFG", "label.cfg")
        for p in (exe, model, cfg):
            if not os.path.exists(p):
                raise FileNotFoundError(p)
        self.p = subprocess.Popen([exe, "gtp", "-config", cfg, "-model", model], cwd=os.path.dirname(exe),
                                  text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, bufsize=1)

    def send(self, c):
        self.p.stdin.write(c + "\n"); self.p.stdin.flush()

    def readline(self):
        line = self.p.stdout.readline()
        if line == "":
            raise RuntimeError("katahex died")
        return line.rstrip("\r\n")

    def cmd(self, c, check=True):
        self.send(c)
        out = []
        while True:
            line = self.readline()
            if line == "" and out:
                break
            if line != "" or out:
                out.append(line)
        resp = "\n".join(out)
        if resp.startswith("?"):
            if check:
                raise RuntimeError(f"katahex error on {c!r}: {resp}")
            return None
        return resp[1:].strip()

    def raw_nn(self):
        """kata-raw-nn 0 -> (whiteWin, whiteLoss, 11x11 policy list with None for NAN), rows top to bottom."""
        lines = self.cmd("kata-raw-nn 0").splitlines()
        ww = float(next(l.split()[1] for l in lines if l.startswith("whiteWin ")))
        wl = float(next(l.split()[1] for l in lines if l.startswith("whiteLoss ")))
        i = lines.index("policy")
        vals = " ".join(lines[i + 1:i + 12]).split()
        return ww, wl, [None if v == "NAN" else float(v) for v in vals]

    def close(self):
        try:
            self.send("quit"); self.p.wait(10)
        except Exception:
            self.p.kill()
