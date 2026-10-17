"""Wait for the verified live T017 service, run real smoke and audit it."""
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.t017.runtime import owned

def main():
    record=json.loads((ROOT/'research/results/T017/server.json').read_text())
    for _ in range(180):
        if not owned(record): raise RuntimeError('Owned service is terminal')
        try:
            with urllib.request.urlopen('http://127.0.0.1:8040/v1/models',timeout=3) as response:
                if response.status==200: break
        except OSError: time.sleep(5)
    else: raise TimeoutError('Service initialization timed out; inspect the same live process')
    subprocess.run([sys.executable,'src/t017/study.py','run','--smoke','--workers','4'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'src/t017/audit.py','--directory','research/results/T017/smoke','--rerender'],cwd=ROOT,check=True)

if __name__=='__main__': main()
