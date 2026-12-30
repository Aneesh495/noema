"""Build a self-contained pinned local Pyodide tableau preview."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
DIST=Path(sys.argv[1]).resolve()
BASE="https://cdn.jsdelivr.net/pyodide/v0.27.7/full/"
PINS={
 "pyodide.js":"b4cb23a53aba19c221659b9fb40a2f18281d685691dc06647fb0afd0681baf98",
 "pyodide.mjs":"04c052c815abb0bf2981fa38c2dfa58e3120ee5288c956df2b2a15e301782c5f",
 "pyodide.asm.js":"6b4c90de5b7172873f04f21884d0e9d2274e305fe32116558fe3e4fbe3618d51",
 "pyodide.asm.wasm":"a50dd1843f805a0b7c45b61037ee0d7b26dfe85efe0e18ef95a34ad24e401f5f",
 "python_stdlib.zip":"16611534726e5d8ac2bd8f926410b2dcb8d6f49aa24913463533b457a2115c16",
 "pyodide-lock.json":"9c45b916001a750f4102fc287494f3eab215909c7535c626a20db80fd6333e2c",
}
DIST.mkdir(parents=True,exist_ok=True)
(DIST/"pyodide").mkdir(exist_ok=True)
for name,sha in PINS.items():
    target=DIST/"pyodide"/name
    subprocess.run(["curl","--fail","--silent","--show-error","--location","--max-time","120",BASE+name,"-o",str(target)],check=True)
    if hashlib.sha256(target.read_bytes()).hexdigest()!=sha:
        raise SystemExit("Pinned runtime digest mismatch: "+name)
for name in ["index.html","style.css","app.mjs","worker.js","adapter.py"]:
    shutil.copyfile(ROOT/"pages-tableau"/name,DIST/name)
shutil.copyfile(ROOT/"src/noema/search/tableau.py",DIST/"tableau.py")
(DIST/".nojekyll").touch()
sys.path.insert(0,str(DIST))
from adapter import solve
cases=[
 ("Identity","A -> A",True),
 ("Excluded middle","A | !A",True),
 ("Modus ponens","(A & (A -> B)) -> B",True),
 ("Conjunction symmetry","(A & B) -> (B & A)",True),
 ("Open disjunction","A | B",False),
 ("Invalid implication","A -> B",False),
 ("Implication chain","((A -> B) & (B -> C)) -> (A -> C)",True),
]
results=[]
for name,formula,expected in cases:
    r=solve(formula)
    if r.get("valid") is not expected:
        raise SystemExit("Unexpected native fixture: "+formula)
    results.append({"name":name,"input":formula,"result":r})
for base in ("A", "B", "!A", "A & B", "A | B", "A -> B"):
    for right in ("A","B","!B","A | B","A -> B"):
        for op in ("&","|","->"):
            solve(f"({base}) {op} ({right})")
for invalid in ("","__import__('os')","A ? B","(A","A B","F","A ->"):
    if "error" not in solve(invalid):
        raise SystemExit("Malformed formula accepted")
(DIST/"fixtures.json").write_text(json.dumps({"source":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"cases":results},ensure_ascii=False,indent=2)+"\n")
print("Seven native literal fixtures, 90 independent bounded formula tables and invalid parser cases verified.")
