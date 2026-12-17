import json, signal, subprocess, sys, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "llama.cpp" / "build" / "bin" / "llama-server"
TARGET = ROOT / "models" / "UD-IQ1_S" / "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
OUT = ROOT / "results" / "raw" / "mtp"
PROSE = (ROOT / "bench" / "prompts" / "prose.txt").read_text().strip()
BASE = ["-m", str(TARGET), "-ngl", "99", "-fa", "1", "-ncmoe", "24", "-c", "4096", "-np", "1",
        "-b", "2048", "-ub", "512", "--port", "8120"]
tag = sys.argv[1]
extra = {"plain": [], "mtp3": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]}[tag]
log = open(OUT / f"smoke_{tag}.server.log", "w")
p = subprocess.Popen([str(BIN)] + BASE + extra, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
for _ in range(150):
    try:
        if json.load(urllib.request.urlopen("http://127.0.0.1:8120/health", timeout=2)).get("status") == "ok": break
    except Exception: pass
    if p.poll() is not None: sys.exit(f"{tag} exited, see log")
    time.sleep(2)
body = json.dumps({"prompt": PROSE, "n_predict": 128, "temperature": 0, "cache_prompt": False}).encode()
d = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8120/completion", data=body,
              headers={"Content-Type": "application/json"}), timeout=900))
p.send_signal(signal.SIGINT)
try: p.wait(timeout=90)
except subprocess.TimeoutExpired: p.kill()
t = d["timings"]
print(tag, "tps", round(t["predicted_per_second"], 2), "draft_n", t.get("draft_n"), "accepted", t.get("draft_n_accepted"))
print(repr(d["content"][:100]))
(OUT / f"smoke_{tag}.json").write_text(json.dumps({"content": d["content"], "timings": t}, indent=1))
