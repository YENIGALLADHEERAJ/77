"""Smoke-check the world dashboard: syntax-check its script with Node and run it against a DOM/canvas stub."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
html = (root / "outputs" / "world" / "index.html").read_text(encoding="utf8")
main = max(re.findall(r"<script>(.*?)</script>", html, flags=re.S), key=len)
stub = r"""
const ctx2d=new Proxy({},{get:(t,k)=>k in t?t[k]:(()=>{}),set:(t,k,v)=>{t[k]=v;return true}});
const mk=()=>({style:{},dataset:{},classList:{toggle(){}},setAttribute(){},append(){},replaceChildren(){},addEventListener(){},
 getContext:()=>ctx2d,getBoundingClientRect:()=>({left:0,top:0}),textContent:"",innerHTML:"",hidden:false,clientWidth:900,width:0,height:0,href:""});
const els={};globalThis.document={getElementById:id=>els[id]||(els[id]=mk()),createElement:()=>mk(),createTextNode:t=>({t}),
 body:mk(),documentElement:mk(),querySelectorAll:()=>[]};
globalThis.window={devicePixelRatio:1};globalThis.getComputedStyle=()=>({color:"rgb(0,0,0)",getPropertyValue:()=>""});
globalThis.matchMedia=()=>({addEventListener(){}});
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
