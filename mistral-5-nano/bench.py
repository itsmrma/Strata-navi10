"""Measures prefill (reading) and decode (writing) speed through the Strata server for Mistral 5 Nano.

  ./mistral-5-nano/start.sh, then:
  python3 mistral-5-nano/bench.py [--url http://127.0.0.1:8080] [--model mistral-5-nano] [--sizes 18000,58000,235000] [--write 600]

Supports AMD Linux sysfs VRAM monitoring (/sys/class/drm/card*/device/mem_info_vram_*) as well as nvidia-smi.
Reading speed = prompt tokens / time to first token. Writing speed = (output tokens - 1) / (total time - TTFT).
Standard library only.
"""
import argparse
import ctypes
import glob
import http.client
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHARS_PER_TOKEN = 3.93


def source_text(chars):
    files = [f for d in ("serve", "strata_control") for f in sorted((ROOT / "terminal" / d).glob("*.py")) if not f.name.startswith("test_")]
    out, n = [], 0
    for f in files:
        t = f"\n=== {f.relative_to(ROOT).as_posix()}\n" + f.read_text(encoding="utf-8")
        out.append(t[:chars - n])
        n += len(out[-1])
        if n >= chars:
            return "".join(out)
    raise SystemExit(f"not enough text for {chars} characters")


def ask(url, model, text, max_tokens, api_key=None):
    """One streamed answer: (prompt tokens, answer tokens, seconds to first token, seconds total)."""
    u = urllib.parse.urlsplit(url)
    body = {
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": text}],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=3600)
    t0 = time.perf_counter()
    c.request("POST", u.path.rstrip("/") + "/v1/chat/completions", json.dumps(body), headers)
    r = c.getresponse()
    if r.status != 200:
        raise SystemExit(f"the server answered {r.status}: {r.read()[:500].decode('utf-8', 'replace')}")
    first, usage = None, None
    for line in r:
        if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
            continue
        j = json.loads(line[5:])
        usage = j.get("usage") or usage
        for ch in j.get("choices", []):
            d = ch.get("delta") or {}
            if first is None and (d.get("content") or d.get("reasoning_content")):
                first = time.perf_counter() - t0
    total = time.perf_counter() - t0
    c.close()
    if first is None or not usage:
        raise SystemExit("no answer, or no token count, from the server")
    return usage["prompt_tokens"], usage["completion_tokens"], first, total


def amd_vram_mib():
    """Return (used_mib, total_mib) from Linux AMDGPU sysfs if present."""
    for p in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_total")):
        dev = Path(p).parent
        used_p = dev / "mem_info_vram_used"
        if not used_p.is_file():
            continue
        try:
            total = int(Path(p).read_text().strip())
            used = int(used_p.read_text().strip())
            if total > 0:
                return used // (1024 * 1024), total // (1024 * 1024)
        except OSError:
            continue
    return None


def smi(query):
    try:
        o = subprocess.run(
            [shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        return [x.strip() for x in o.splitlines()[0].split(",")]
    except (OSError, IndexError, subprocess.SubprocessError):
        return None


def gpu_used_mib():
    amd = amd_vram_mib()
    if amd:
        return amd[0]
    nv = smi("memory.used")
    return int(nv[0]) if nv else None


def ram():
    if sys.platform.startswith("linux"):
        with open("/proc/meminfo") as f:
            m = {k: int(v.split()[0]) / 2 ** 20 for k, v in (line.split(":") for line in f)}
        return m["MemTotal"], m["MemAvailable"]
    if sys.platform != "win32":
        return None

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("total", "free", "a", "b", "c", "d", "e")]
    s = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.total / 2 ** 30, s.free / 2 ** 30


def machine():
    out = []
    amd = amd_vram_mib()
    nv = smi("name,memory.total,driver_version")
    if nv:
        out.append(f"{nv[0]}, {round(int(nv[1]) / 1024)} GB, driver {nv[2]}")
    elif amd:
        name = "AMD Radeon GPU"
        try:
            lspci = subprocess.run(["lspci"], capture_output=True, text=True, timeout=5).stdout
            for ln in lspci.splitlines():
                if "VGA" in ln and ("AMD" in ln or "ATI" in ln or "Radeon" in ln):
                    name = ln.split(":", 2)[-1].strip()
                    break
        except OSError:
            pass
        out.append(f"{name}, {round(amd[1] / 1024, 1)} GiB VRAM")
    if sys.platform.startswith("linux"):
        with open("/proc/cpuinfo") as f:
            out.append(next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), "unknown CPU"))
        out.append(f"{round(ram()[0])} GiB RAM")
        try:
            system = platform.freedesktop_os_release().get("PRETTY_NAME", "Linux")
        except OSError:
            system = "Linux"
        out.append(f"{system}, kernel {platform.release()}")
    return " | ".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="mistral-5-nano")
    ap.add_argument("--api-key", default=os.environ.get("STRATA_API_KEY", ""))
    ap.add_argument("--sizes", default="18000,58000", help="prompt sizes in tokens (e.g. 18000,58000,235000)")
    ap.add_argument("--write", type=int, default=600, help="answer tokens after each long prompt (default 600)")
    ap.add_argument("--json", help="also write the numbers to this file")
    a = ap.parse_args()

    least, most, stop = [1e9], [0], threading.Event()

    def watch():
        while not stop.wait(2):
            m, r = gpu_used_mib(), ram()
            if m is not None:
                most[0] = max(most[0], m)
            if r:
                least[0] = min(least[0], r[1])
    threading.Thread(target=watch, daemon=True).start()

    run = int(time.time())
    rows = []

    def one(name, text, n):
        p, w, first, total = ask(a.url, a.model, text, n, api_key=a.api_key or None)
        rows.append(dict(
            name=name,
            prompt=p,
            written=w,
            first_s=round(first, 2),
            read=round(p / first),
            write=round((w - 1) / (total - first), 1) if w > 1 else 0,
        ))
        print("  %-22s %7d tokens read, first word %6.1f s, %5d written at %5.1f tok/s" % (name, p, first, w, rows[-1]["write"]), flush=True)

    print("warm-up...", flush=True)
    ask(a.url, a.model, f"Run {run}. Say hello.", 400, api_key=a.api_key or None)
    one("short question", f"Run {run}. Explain in detail how a hash table works, with an example in C.", 1200)
    for i, size in enumerate(int(x) for x in a.sizes.split(",") if x.strip()):
        head = f"Run {run}, part {i + 1}. Here are source files of a server.\n"
        one(
            "%d,000-token prompt" % round(size / 1000),
            head + source_text(int(size * CHARS_PER_TOKEN)) + "\n\nWhat do these files do? Answer in 300 words, then name the weakest point of the code.",
            a.write,
        )
    stop.set()

    print("\n" + machine())
    print("\n| | Tokens read | First word | Reading | Writing |\n|---|---:|---:|---:|---:|")
    for r in rows:
        reading = "" if r["prompt"] < 1000 else f"{r['read']:,} tok/s"
        print(f"| {r['name']} | {r['prompt']:,} | {r['first_s']:.1f} s | {reading} | {r['write']:.0f} tok/s ({r['written']:,} tokens) |")
    if most[0]:
        print(f"\nCard: at most {most[0]:,} MiB in use." + (f" RAM: at least {least[0]:.1f} GiB free." if least[0] < 1e9 else ""))
    if a.json:
        Path(a.json).write_text(
            json.dumps(dict(machine=machine(), rows=rows, card_mib=most[0], ram_free_gib=round(least[0], 1)), indent=1),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
