"""Smoke-check the built dashboard: extract the inline script and syntax-check it with Node, then run it
against a tiny DOM stub so that a runtime error on load (which would blank the page) is caught."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
html = (root / "outputs" / "dashboard" / "index.html").read_text(encoding="utf8")
scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.S)
main = max(scripts, key=len)
stub = r"""
const mk=()=>{const e={style:{},dataset:{},children:[],classList:{toggle(){},add(){}},setAttribute(){},getAttribute(){return null},
 append(...c){this.children.push(...c)},replaceChildren(){this.children=[]},addEventListener(){},querySelectorAll(){return []},
 textContent:"",innerHTML:"",hidden:false,value:0,max:0,clientWidth:600};return e};
const els={};globalThis.document={getElementById:id=>els[id]||(els[id]=mk()),createElementNS:()=>mk(),createElement:()=>mk(),
 createTextNode:t=>({t}),querySelectorAll:()=>[],addEventListener(){}};
globalThis.ResizeObserver=class{constructor(f){this.f=f}observe(){this.f()}};
globalThis.MutationObserver=class{observe(){}};
"""
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "page.js"
    p.write_text(main, encoding="utf8")
    r = subprocess.run(["node", "--check", str(p)], capture_output=True, text=True)
    print("syntax:", "ok" if r.returncode == 0 else r.stderr)
    q = Path(d) / "run.js"
    q.write_text(stub + main + "\nconsole.log('runtime: ok');", encoding="utf8")
    r = subprocess.run(["node", str(q)], capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr[-2000:])
    sys.exit(0 if "runtime: ok" in r.stdout else 1)
