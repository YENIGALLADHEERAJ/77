"""HTML template for the Seven Hills risk map. Data is embedded so the file works offline."""
from __future__ import annotations

import json

import numpy as np


def _pct(x):
    return "n/a" if x is None or x != x else f"{100 * x:.0f}%"


def headline(data: dict) -> dict:
    """Key numbers for the static text, computed from the embedded results (never typed in by hand)."""
    out = {}
    lt = data.get("sept2024_lead_times", [])
    for fut in ("gfs", "none"):
        rows = [r for r in lt if r["fut"] == fut]
        if rows:
            leads = np.array([np.nan if r["lead_days"] is None else r["lead_days"] for r in rows], float)
            out[f"{fut}_n"] = len(rows)
            out[f"{fut}_warned"] = float(np.isfinite(leads).mean())
            out[f"{fut}_warned_ahead"] = float((leads >= 1).mean())
            fat = np.array([r["fatal"] for r in rows])
            out[f"{fut}_fatal_n"] = int(fat.sum())
            out[f"{fut}_fatal_warned"] = float(np.isfinite(leads[fat]).mean()) if fat.any() else float("nan")
    sm = {(r["h"], r["model"], r["fut"]): r for r in data["val"].get("scores_monsoon", [])}
    for h in (1, 3, 7):
        a, c = sm.get((h, "sevenhills", "none")), sm.get((h, "climatology", "none"))
        if a and c:
            out[f"pr_sh_{h}"], out[f"pr_clim_{h}"] = a["PR_AUC"], c["PR_AUC"]
    return out


def render(data: dict, sus_png: str) -> str:
    k = headline(data)
    title = "Seven Hills Nepal risk map"
    if "gfs_warned" in k:
        finding = (f"Trained only on 2016–2023, Seven Hills had a Warning out for {_pct(k['gfs_warned'])} of the district-days "
                   f"with reported landslides on 24–28 September 2024, {_pct(k['gfs_warned_ahead'])} at least a day ahead")
    else:
        finding = "Leakage-safe landslide hazard forecasts for Nepal's 77 districts"
    sub = ("A research forecast, tested only on years it never saw. It works at district scale for rainfall-triggered "
           "landslides. It cannot see rock-ice avalanches like Langtang in August 2026.")
    js = json.dumps(data, separators=(",", ":"))
    js = js.replace("</", "<\\/")
    html = TEMPLATE
    ninc = f"{data['n_incidents']:,}" if data.get("n_incidents") else "Thousands of"
    for key, val in {"%%TITLE%%": title, "%%FINDING%%": finding, "%%SUB%%": sub, "%%SUS%%": sus_png,
                     "%%NINC%%": ninc, "%%ERA5%%": data.get("era5_note", ""), "%%DATA%%": js}.items():
        html = html.replace(key, val)
    return html


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>%%TITLE%%</title>
<meta name="claude:search" content="An interactive district map of Nepal showing research landslide-risk forecasts with alert levels, uncertainty and the reported landslides that followed. Step through days of the September 2024 monsoon disaster or the August 2026 Langtang event, switch the forecast horizon and rain input, and read the validation against baselines. Looks like a scientific figure plate with a carmine risk scale on a white ground. Also called a landslide early-warning dashboard or hazard map.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Literata:opsz,wght@7..72,400;7..72,600;7..72,700&display=swap" rel="stylesheet">
<style>
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#0f1217);--ink:light-dark(#10131a,#e8ebf1);--mute:light-dark(#596170,#9ba4b4);
--rule:light-dark(#e2e5eb,#272c36);--panel:light-dark(#f6f7f9,#161a22);--car:light-dark(#c1121f,#ff5c68);--pru:light-dark(#0b4f8a,#79b8ff);
--nd:repeating-linear-gradient(45deg,#8a8f99 0 3px,transparent 3px 7px);--ndf:light-dark(#c9ccd3,#3a3f4a);--l0:light-dark(#eef0f3,#1c212b);--l1:light-dark(#f7d0cb,#5b2a30);--l2:light-dark(#e0605d,#b8404a);--l3:light-dark(#8f0a16,#ff6b76);--stroke:light-dark(#ffffff,#0f1217)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:72px}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Literata,Georgia,"Times New Roman",serif;overflow-x:clip}
.band{padding-block:clamp(24px,4vw,56px);padding-left:max(5vw,16px,env(safe-area-inset-left,0px));padding-right:max(5vw,16px,env(safe-area-inset-right,0px))}
.wrap{max-width:1240px;margin:0 auto}
h1{font-size:clamp(30px,4.2vw,50px);line-height:1.06;font-weight:600;margin:.2em 0 .35em;max-width:22em;letter-spacing:-.01em}
h2{font-size:clamp(24px,2.8vw,34px);line-height:1.1;font-weight:600;margin:0 0 .4em}
h3{font-size:18px;margin:1.4em 0 .4em}
p{max-width:68ch;margin:.4em 0 .8em}
.name{font-weight:700;color:var(--car);font-size:17px}
.sub{color:var(--mute);font-size:17px}
.note{color:var(--mute);font-size:14px}
a{color:var(--pru)}
.tool{display:grid;grid-template-columns:minmax(0,2.1fr) minmax(0,1fr);gap:clamp(16px,2.4vw,32px);align-items:start}
@media(max-width:860px){.tool{grid-template-columns:minmax(0,1fr)}}
.ctrls{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;margin-bottom:12px}
.seg{display:inline-flex;border:1px solid var(--rule);border-radius:10px;overflow:hidden;flex-wrap:wrap}
.seg button{font:inherit;font-size:15px;min-height:44px;padding:0 14px;border:0;background:transparent;color:var(--ink);cursor:pointer}
.seg button[aria-pressed=true]{background:var(--ink);color:var(--bg)}
button:focus-visible,input:focus-visible{outline:3px solid var(--pru);outline-offset:2px}
.day{display:flex;align-items:center;gap:10px;width:100%}
.day input{flex:1;accent-color:var(--car);height:44px}
.nav{font:inherit;min-width:44px;min-height:44px;border:1px solid var(--rule);border-radius:10px;background:var(--bg);color:var(--ink);cursor:pointer;font-size:18px}
.when{font-size:15px;color:var(--mute);margin:2px 0 8px}
.when b{color:var(--ink);font-weight:600}
svg{display:block;width:100%;height:auto}
#map path{stroke:var(--stroke);stroke-width:.8;cursor:pointer;transition:fill .15s}
#map path.sel{stroke:var(--ink);stroke-width:2.2}
#map .dot{pointer-events:none}
.panel{background:var(--panel);border-radius:14px;padding:18px 18px 8px}
.dname{font-size:26px;font-weight:600;line-height:1.1;margin:0}
.badge{display:inline-block;padding:3px 10px;border-radius:999px;font-size:14px;font-weight:600;margin:8px 0}
.big{font-size:46px;font-weight:600;line-height:1;margin:6px 0 2px}
.kv{display:grid;grid-template-columns:auto minmax(0,1fr);gap:4px 14px;font-size:15px;margin:12px 0}
.kv dt{color:var(--mute)}.kv dd{margin:0}
.legend{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:14px;color:var(--mute);margin:10px 0}
.sw{display:inline-block;width:14px;height:14px;border-radius:3px;vertical-align:-2px;margin-right:5px}
.daysum{font-size:15px;margin:10px 0 0}
.daysum b{color:var(--car)}
.rule{border:0;border-top:1px solid var(--rule);margin:0}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:clamp(18px,3vw,40px)}
.bars{display:grid;gap:7px;margin:8px 0 4px}
.br{display:grid;grid-template-columns:minmax(0,11em) minmax(0,1fr) 3.6em;gap:10px;align-items:center;font-size:14px}
.tr{position:relative;height:18px;background:var(--l0);border-radius:4px}
.fl{position:absolute;left:0;top:0;bottom:0;border-radius:4px;background:var(--mute)}
.fl.sh{background:var(--car)}.fl.ub{background:repeating-linear-gradient(135deg,var(--car) 0 5px,transparent 5px 9px);border:1px solid var(--car)}
.ci{position:absolute;top:50%;height:2px;background:var(--ink);transform:translateY(-50%)}
.ci::before,.ci::after{content:"";position:absolute;top:-4px;width:2px;height:10px;background:var(--ink)}.ci::before{left:0}.ci::after{right:0}
.num{text-align:right;font-variant-numeric:tabular-nums}
.grp{font-size:14px;color:var(--mute);margin:12px 0 2px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:7px 8px;border-bottom:1px solid var(--rule);text-align:right}
th:first-child,td:first-child{text-align:left}
th{font-weight:600;color:var(--mute)}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,190px),1fr));gap:18px;margin:18px 0 6px}
.fig b{display:block;font-size:clamp(30px,3.6vw,42px);line-height:1;font-weight:600;color:var(--car)}
.fig span{font-size:14px;color:var(--mute)}
.dark{background:light-dark(#10131a,#0a0c10);color:#e8ebf1}
.dark .note,.dark .sub{color:#a7afbd}.dark a{color:#8cc4ff}
.dark h2{color:#fff}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,210px),1fr));gap:16px;margin:16px 0}
.steps div{border-top:3px solid var(--car);padding-top:8px;font-size:15px}
.steps b{display:block;font-size:16px}
ul{padding-left:1.2em;max-width:72ch}li{margin:.3em 0}
footer{font-size:14px;color:var(--mute)}
@media(prefers-reduced-motion:reduce){#map path{transition:none}}
@media(max-width:600px){table{font-size:13px}.stack thead{display:none}.stack tr{display:grid;padding-block:10px}.stack td{display:flow-root;border:0;padding:3px 0;padding-inline-start:8em;text-align:start}.stack td::before{content:attr(data-l);float:inline-start;width:7.5em;margin-inline-start:-8em;white-space:normal}.stack td:empty{display:none}}
</style>
<script>new MutationObserver(()=>{for(const c of document.querySelectorAll('.stack td:not([data-l])')){let i=0,p=c;while(p=p.previousElementSibling)i+=p.colSpan;c.dataset.l=c.closest('table').rows[0].cells[i]?.textContent||''}}).observe(document,{childList:true,subtree:true})</script>
</head><body>

<header class="band" style="padding-bottom:8px"><div class="wrap">
<div class="name">Seven Hills</div>
<h1>%%FINDING%%</h1>
<p class="sub">%%SUB%%</p>
</div></header>

<section class="band" style="padding-top:8px" id="map-tool"><div class="wrap">
<div class="ctrls">
  <div class="seg" role="group" aria-label="Event"><button id="ev-sept2024" aria-pressed="true">Sept 2024 monsoon</button><button id="ev-aug2026" aria-pressed="false">Aug 2026 Langtang</button><button id="ev-latest" aria-pressed="false" hidden>Latest forecast</button></div>
  <div class="seg" role="group" aria-label="Horizon"><button id="h-1" aria-pressed="false">Next day</button><button id="h-3" aria-pressed="true">Next 3 days</button></div>
  <div class="seg" role="group" aria-label="Rain input"><button id="f-gfs" aria-pressed="true">GFS forecast as issued</button><button id="f-none" aria-pressed="false">No rain forecast</button></div>
</div>
<div class="tool">
  <div>
    <div class="day"><button class="nav" id="prev" aria-label="Previous day">‹</button><input type="range" id="date" min="0" max="1" value="0" aria-label="Issue date"><button class="nav" id="next" aria-label="Next day">›</button></div>
    <div class="when" id="when"></div>
    <svg id="map" role="img" aria-label="Map of Nepal's 77 districts coloured by forecast alert level"></svg>
    <div class="legend">
      <span><i class="sw" style="background:var(--l0)"></i>No alert</span><span><i class="sw" style="background:var(--l1)"></i>Watch</span>
      <span><i class="sw" style="background:var(--l2)"></i>Warning</span><span><i class="sw" style="background:var(--l3)"></i>Emergency</span>
      <span id="lg-nd" hidden><i class="sw" style="background:var(--nd)"></i>No data: treat as elevated</span>
      <span id="lg-obs"><i class="sw" style="background:var(--ink);border-radius:50%"></i>Reported landslides in the window (red: deaths or missing)</span>
      <span><i class="sw" style="background:#5c4029;opacity:.55"></i>Landslide-prone terrain (BGS METEOR)</span>
    </div>
  </div>
  <aside class="panel" aria-live="polite">
    <p class="note" style="margin:0">Select a district on the map</p>
    <h2 class="dname" id="d-name"></h2>
    <div class="note" id="d-prov"></div>
    <span class="badge" id="d-badge"></span>
    <div class="big" id="d-p"></div>
    <div class="note" id="d-int"></div>
    <dl class="kv">
      <dt>Main drivers</dt><dd id="d-drv"></dd>
      <dt>Forecast rain</dt><dd id="d-fr"></dd>
      <dt>What happened</dt><dd id="d-obs"></dd>
    </dl>
    <hr class="rule">
    <p class="daysum" id="daysum"></p>
    <p class="note" id="latest-note" hidden></p>
    <p class="note" id="aug-note" hidden>BIPAD labels end in December 2024, so 2026 forecasts cannot be scored here. The triangle marks Langtang Lirung, source of the 26 August 2026 rock-ice avalanche. No rain triggered it, so a rainfall model has nothing to react to.</p>
  </aside>
</div>
<p class="note">Probabilities are for one or more damaging landslides being reported in the district (BIPAD, NDRRMA) within the window. Alert thresholds were set on the last training year, never on the year shown. Experimental research output, not an official warning: follow DHM, NDRRMA and local authorities.</p>
</div></section>

<section class="band" id="holdout" hidden><div class="wrap">
<h2>Two years the model never saw: 2025 and 2026</h2>
<p id="ho-p"></p>
<div class="grid2">
  <div><h3>All days, next 3 days (PR-AUC)</h3><div id="ho-all"></div></div>
  <div><h3>Monsoon windows, with the rain forecast as issued (PR-AUC)</h3><div id="ho-gfs"></div></div>
</div>
<h3>What the alerts would have done</h3>
<div class="scroll"><table class="stack" id="ho-alerts"></table></div>
<p class="note" id="ho-note"></p>
</div></section>

<section class="band" style="background:var(--panel)" id="skill"><div class="wrap">
<h2>Skill on years the model never saw</h2>
<p>Each year from 2019 to 2024 was forecast by a model trained only on earlier years, with a 30-day purge gap. Precision–recall area (PR-AUC) is the main score because landslide days are rare: 1–6% of district-days. Whiskers are 95% block-bootstrap intervals over district-months. Monsoon months (June–September) only.</p>
<div class="figs" id="figs"></div>
<div class="grid2">
  <div><h3>PR-AUC by model, next 3 days</h3><div id="bars3"></div></div>
  <div><h3>PR-AUC by model, next day and next 7 days</h3><div id="bars17"></div></div>
</div>
<div class="grid2">
  <div><h3>Forecast rain as actually issued (2024 monsoon only)</h3>
    <p class="note">The archive of GFS forecasts by lead time starts in 2024, so this is one season: indicative, not conclusive.</p><div id="barsg"></div></div>
  <div><h3>Reliability: does 20% mean 20%?</h3><svg id="rel" style="max-width:420px" aria-label="Reliability diagram"></svg>
    <p class="note">Forecast probability (x) against observed frequency (y) in ten equal-count bins, next 3 days. Points on the diagonal are perfectly calibrated.</p></div>
</div>
<h3>Alerts at the operating thresholds (all test years, monsoon)</h3>
<div class="scroll"><table class="stack" id="alerts"></table></div>
<div class="grid2">
  <div><h3>How a careless split inflates skill</h3><div id="leak"></div>
    <p class="note">Same model and features, scored on the same held-out 2024 rows. The random split puts neighbouring days, with overlapping rain and label windows, on both sides of the split.</p></div>
  <div><h3>Unseen provinces and unseen years</h3><div id="lpo"></div>
    <p class="note">Trained on 2016–2022 in the other six provinces, tested on 2023–2024 in the province shown. Grey: seasonal climatology (monthly rate) learned from the other provinces, since unseen districts have no history.</p></div>
</div>
</div></section>

<section class="band dark" id="blind-spot"><div class="wrap">
<h2>What it cannot see: Langtang, 26 August 2026</h2>
<div class="grid2">
<div>
<p>A rock-ice avalanche from the Langtang Lirung massif became a debris flow down the Bhote Koshi–Trishuli. Nepal's official toll is 5,366 dead and 1,370 missing (NDRRMA, 3 December 2026). No rain was reported that morning. In the satellite rainfall the days before were ordinary monsoon days.</p>
<p>A rainfall-driven forecaster, whether Seven Hills, NASA's LHASA or any published Nepal model, has no signal for this. The chart shows what Seven Hills' 3-day forecast for Rasuwa looked like around the event. We show it to mark the boundary of the method, not to claim a catch.</p>
<p>The reported precursor was the ice mass moving and accelerating for weeks. That is the job of Seven Hills' second track: displacement time series from InSAR or optical offset tracking, an acceleration test, an inverse-velocity failure window with uncertainty, and the settlements downstream within reach. The algorithms are built and tested on synthetic data. Running them operationally needs Sentinel-1 and Sentinel-2 processing that this prototype does not yet do.</p>
</div>
<div><svg id="rain26" aria-label="Daily rainfall and forecast probability for Rasuwa, August 2026"></svg>
<p class="note">Bars: daily rain at Rasuwa's most landslide-prone terrain (NASA POWER / MERRA-2). Line: Seven Hills 3-day probability with GFS forecast rain. Dashed: its warning threshold.</p></div>
</div>
</div></section>

<section class="band" id="method"><div class="wrap">
<h2>How it works, and its limits</h2>
<div class="steps">
<div><b>Labels</b>%%NINC%% verified landslide incidents from Nepal's BIPAD portal, 2016–2024 (Nepal local dates), aggregated to district-days.</div>
<div><b>Inputs up to yesterday</b>Rain sums over 1–90 days, wetness index, soil wetness (MERRA-2), METEOR susceptibility, DEM relief and slope.</div>
<div><b>Rain forecast</b>Trained on observed rain, used with the GFS forecast for the window (lead ≥ 1 day per window day).</div>
<div><b>Model</b>Ten LightGBM models with monotone rain constraints, bootstrapped by year. Calibrated on the last training year.</div>
<div><b>Alerts</b>Watch, Warning and Emergency thresholds from the last training year, with two-day hysteresis, output in CAP 1.2.</div>
</div>
<h3>Limitations to keep in mind</h3>
<ul>
<li>Labels are reported impacts (police and local reports). They undercount remote landslides and grow over time: 2024 has twice the records of 2022.</li>
<li>District scale only. BIPAD records carry no coordinates, so slope-scale or ward-scale timing is not claimed.</li>
<li>Rainfall comes from MERRA-2 (0.5°), which smooths mountain storms. %%ERA5%%</li>
<li>The as-issued forecast test covers only the 2024 monsoon. Seven test years in all, so year-to-year variation is large.</li>
<li>Design choices were frozen after looking at two test years (2022 and 2024) during development. The only decision that look informed was leaving out a district-history feature.</li>
<li>Glacier, rock-avalanche, earthquake and dam-break hazards are outside the rainfall model (see above).</li>
</ul>
<h3>Data</h3>
<p class="note">BIPAD portal (NDRRMA, Government of Nepal), via the MIT-licensed <a href="https://github.com/kelsdoerksen/landslide-forecast-nepal">landslide-forecast-nepal</a> repository. NASA POWER (MERRA-2): the data was obtained from NASA Langley Research Center's POWER project, funded through the NASA Earth Science Division. GFS forecasts: weather data by <a href="https://open-meteo.com/">Open-Meteo.com</a> (CC-BY 4.0), previous-runs API. BGS METEOR susceptibility map, ODbL (<a href="https://zenodo.org/records/18891753">Zenodo 18891753</a>). Copernicus GLO-90 DEM. OCHA COD district boundaries.</p>
<footer>Seven Hills research prototype, December 2026. Not an official warning service.</footer>
</div></section>

<script>
{
const D=%%DATA%%;
const SUS="%%SUS%%";
const $=id=>document.getElementById(id);
const NS="http://www.w3.org/2000/svg";
const LV=["No alert","Watch","Warning","Emergency"];
const LC=["var(--l0)","var(--l1)","var(--l2)","var(--l3)"];
const S={ev:"sept2024",h:3,fut:"gfs",di:0,sel:null};
const geo=D.geo;
const fmtD=s=>{const [y,m,d]=s.split("-").map(Number);return new Date(y,m-1,d).toLocaleDateString("en-GB",{day:"numeric",month:"short",year:"numeric"})};
const addDays=(s,k)=>{const [y,m,d]=s.split("-").map(Number);const t=new Date(y,m-1,d+k);return t.getFullYear()+"-"+String(t.getMonth()+1).padStart(2,"0")+"-"+String(t.getDate()).padStart(2,"0")};
const pct=p=>p==null?"–":(p<0.01?"<1%":Math.round(p*100)+"%");

// ---------- map
const map=$("map");
map.setAttribute("viewBox",`0 0 ${D.W} ${D.H}`);
const img=document.createElementNS(NS,"image");
img.setAttribute("href",SUS);img.setAttribute("x",0);img.setAttribute("y",0);img.setAttribute("width",D.W);img.setAttribute("height",D.H);img.setAttribute("preserveAspectRatio","none");img.style.pointerEvents="none";
const gP=document.createElementNS(NS,"g"),gO=document.createElementNS(NS,"g");
map.append(gP,img,gO);
const paths=geo.map((g,i)=>{const p=document.createElementNS(NS,"path");p.setAttribute("d",g.d);const t=document.createElementNS(NS,"title");t.textContent=g.n;p.append(t);p.addEventListener("click",()=>{S.sel=i;draw()});gP.append(p);return p});

function variant(){const ev=D[S.ev];let k=`h${S.h}_${S.fut}`;if(!ev.v[k])k=`h${S.h}_none`;return [ev,ev.v[k],k]}
function obsIn(start,h){const end=addDays(start,h-1);const m=new Map();for(const o of (D[S.ev].obs||[])){if(o.d>=start&&o.d<=end){const a=m.get(o.i)||{n:0,k:0};a.n+=o.n;a.k+=o.k;m.set(o.i,a)}}return m}

function draw(){
  const [ev,v,key]=variant();
  const n=ev.dates.length;const r=$("date");r.max=n-1;if(S.di>n-1)S.di=n-1;r.value=S.di;
  const day=ev.dates[S.di];
  const p=v.p[S.di],lv=v.lv[S.di];
  if(S.sel==null){let b=0;p.forEach((x,i)=>{if(x!=null&&x>(p[b]??-1))b=i});S.sel=b}
  paths.forEach((el,i)=>{el.style.fill=lv[i]==null?"var(--l0)":lv[i]<0?"var(--ndf)":LC[lv[i]];el.classList.toggle("sel",i===S.sel)});
  $("lg-nd").hidden=!lv.some(x=>x!=null&&x<0);
  gP.append(paths[S.sel]);
  const end=addDays(day,S.h-1);
  $("when").innerHTML="";const b=document.createElement("b");b.textContent="Issued "+fmtD(day);$("when").append(b,document.createTextNode(S.h===1?` · covers ${fmtD(day)}`:` · covers ${fmtD(day)} to ${fmtD(end)}`), document.createTextNode(key.endsWith("none")&&S.fut==="gfs"?" · no GFS archive for this day, showing the no-forecast model":""));
  // observed dots
  gO.replaceChildren();
  const obs=obsIn(day,S.h);
  for(const [i,a] of obs){const g=geo[i];const c=document.createElementNS(NS,"circle");c.setAttribute("cx",g.x);c.setAttribute("cy",g.y);c.setAttribute("r",3+2.2*Math.sqrt(a.n));c.setAttribute("class","dot");c.style.fill=a.k>0?"var(--car)":"var(--ink)";c.style.stroke="var(--stroke)";c.style.strokeWidth="1.5";gO.append(c)}
  if(S.ev==="aug2026"){const t=document.createElementNS(NS,"path");const x=D.langtang.x,y=D.langtang.y;t.setAttribute("d",`M${x},${y-11}L${x+9},${y+6}L${x-9},${y+6}Z`);t.style.fill="var(--pru)";t.style.stroke="var(--stroke)";t.style.strokeWidth="1.5";gO.append(t)}
  $("lg-obs").hidden=S.ev!=="sept2024";$("aug-note").hidden=S.ev!=="aug2026";$("latest-note").hidden=S.ev!=="latest";
  if(S.ev==="latest"&&D.latest.note){const n=D.latest.note;$("latest-note").textContent=`Live forecast generated ${n.generated.replace("T"," ")} Nepal time. NASA POWER observations run to ${n.last_observed?fmtD(n.last_observed):"–"}; up to ${n.gap_max} later day(s) were filled with the GFS model's own analysis. ${n.no_data} district(s) lacked inputs and are shown as no data.`}
  // panel
  const i=S.sel,g=geo[i];
  $("d-name").textContent=g.n;$("d-prov").textContent=g.pv+" Province";
  const L=lv[i]??0;const bd=$("d-badge");bd.textContent=L<0?"No data: treat as elevated":LV[L];bd.style.background=L<0?"var(--ndf)":LC[L];bd.style.color=L>=2?"#fff":"var(--ink)";
  $("d-p").textContent=pct(p[i]);
  $("d-int").textContent=L<0?"Inputs missing for this district: use local observations":p[i]==null?"No forecast for this day":`80% interval ${pct(v.lo[S.di][i])} to ${pct(v.hi[S.di][i])} · chance of a reported damaging landslide`;
  const dr=v.dr[S.di][i]||[];$("d-drv").textContent=dr.length?dr.map(k=>ev.drivers[k]).join(", "):"–";
  const fr=v.fr?v.fr[S.di][i]:null;$("d-fr").textContent=key.endsWith("none")?"not used":(fr==null?"–":fr.toFixed(0)+" mm over the window");
  const o=obs.get(i);
  $("d-obs").textContent=S.ev==="latest"?"too early to know":S.ev!=="sept2024"?"not scored (labels end 2024)":(o?`${o.n} landslide${o.n>1?"s":""} reported${o.k?`, ${o.k} dead or missing`:""}`:"none reported");
  // day summary
  if(S.ev==="sept2024"){let w=0,hit=0,ev2=0;lv.forEach((x,j)=>{if(x>=2)w++;if(obs.has(j)){ev2++;if(x>=2)hit++}});
    $("daysum").replaceChildren(document.createTextNode(`${w} districts at Warning or above. Landslides were reported in ${ev2} districts during this window, and `),Object.assign(document.createElement("b"),{textContent:`${hit} of them`}),document.createTextNode(" were warned."))}
  else{let w=0,nd=0;lv.forEach(x=>{if(x>=2)w++;if(x!=null&&x<0)nd++});$("daysum").textContent=`${w} districts at Warning or above`+(nd?`, ${nd} with no data.`:".")}
}
function press(group,id){document.querySelectorAll(`[id^=${group}-]`).forEach(b=>b.setAttribute("aria-pressed",String(b.id===id)))}
if(D.latest){const b=$("ev-latest");b.hidden=false;b.textContent="Latest forecast, "+fmtD(D.latest.dates[0])}
for(const e of ["sept2024","aug2026","latest"])$("ev-"+e).addEventListener("click",()=>{if(!D[e])return;S.ev=e;press("ev","ev-"+e);S.di=e==="sept2024"?D.sept2024.dates.indexOf("2024-09-26"):e==="aug2026"?D.aug2026.dates.indexOf("2026-08-24"):0;if(S.di<0)S.di=0;S.sel=null;draw()});
for(const h of [1,3])$("h-"+h).addEventListener("click",()=>{S.h=h;press("h","h-"+h);draw()});
for(const f of ["gfs","none"])$("f-"+f).addEventListener("click",()=>{S.fut=f;press("f","f-"+f);draw()});
$("date").addEventListener("input",e=>{S.di=+e.target.value;draw()});
$("prev").addEventListener("click",()=>{S.di=Math.max(0,S.di-1);draw()});
$("next").addEventListener("click",()=>{S.di=Math.min(D[S.ev].dates.length-1,S.di+1);draw()});
document.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT")return;if(e.key==="ArrowLeft")$("prev").click();if(e.key==="ArrowRight")$("next").click()});
S.di=Math.max(0,D.sept2024.dates.indexOf("2024-09-26"));
draw();

// ---------- skill
const V=D.val||{};
const sm=V.scores_monsoon||[];
const get=(arr,h,m,f)=>arr.find(r=>r.h===h&&r.model===m&&r.fut===f);
const NAMES={climatology:"Climatology",rain_threshold:"Rain threshold",logistic:"Logistic regression",sevenhills:"Seven Hills"};
const fx=v=>v==null||isNaN(v)?"–":v.toFixed(2);
function bars(el,rows){rows=rows.filter(r=>r.grp||(r.v!=null&&!isNaN(r.v)));const mx=Math.max(...rows.map(r=>r.hi??r.v??0),0.01)*1.05;
  el.innerHTML=rows.map(r=>r.grp?`<div class="grp">${r.grp}</div>`:`<div class="br"><span>${r.lab}</span><span class="tr"><span class="fl ${r.cls||""}" style="width:${100*r.v/mx}%"></span>${r.lo!=null?`<span class="ci" style="left:${100*r.lo/mx}%;width:${100*(r.hi-r.lo)/mx}%"></span>`:""}</span><span class="num">${r.v.toFixed(2)}</span></div>`).join("")}
function rowsFor(arr,h){const out=[{grp:"Without a rain forecast"}];
  for(const m of ["climatology","rain_threshold","sevenhills"]){const r=get(arr,h,m,"none");if(r)out.push({lab:NAMES[m],v:r.PR_AUC,lo:r.PR_AUC_lo,hi:r.PR_AUC_hi,cls:m==="sevenhills"?"sh":""})}
  out.push({grp:"With observed future rain (upper bound, not skill)"});
  for(const m of ["rain_threshold","logistic","sevenhills"]){const r=get(arr,h,m,"perfect");if(r)out.push({lab:NAMES[m],v:r.PR_AUC,lo:r.PR_AUC_lo,hi:r.PR_AUC_hi,cls:m==="sevenhills"?"ub":""})}
  return out}
if(sm.length){
  bars($("bars3"),rowsFor(sm,3));
  const r17=[];for(const h of [1,7]){r17.push({grp:h===1?"Next day":"Next 7 days"});for(const [m,f] of [["climatology","none"],["sevenhills","none"],["sevenhills","perfect"]]){const r=get(sm,h,m,f);if(r)r17.push({lab:NAMES[m]+(f==="perfect"?" (upper bound)":""),v:r.PR_AUC,lo:r.PR_AUC_lo,hi:r.PR_AUC_hi,cls:m!=="sevenhills"?"":f==="perfect"?"ub":"sh"})}}
  bars($("bars17"),r17);
  const s3=get(sm,3,"sevenhills","none"),c3=get(sm,3,"climatology","none");
  const figs=[[fx(s3?.PR_AUC),"PR-AUC, next 3 days, no rain forecast"],[fx(c3?.PR_AUC),"Climatology PR-AUC, same test"],[s3&&s3.BSS_vs_clim!=null?(s3.BSS_vs_clim*100).toFixed(0)+"%":"–","Brier skill over climatology"],[s3?pct(s3.warning_POD):"–","Landslide windows caught at Warning"]];
  $("figs").innerHTML=figs.map(f=>`<div class="fig"><b>${f[0]??"–"}</b><span>${f[1]}</span></div>`).join("");
  const at=[["Next day",1],["Next 3 days",3],["Next 7 days",7]].flatMap(([lab,h])=>["none","perfect"].map(f=>[lab+(f==="none"?", no rain forecast":", observed rain (bound)"),get(sm,h,"sevenhills",f)])).filter(x=>x[1]);
  $("alerts").innerHTML="<thead><tr><th>Forecast</th><th>Watch: caught</th><th>Warning: caught</th><th>Warning: false-alarm ratio</th><th>Warning: CSI</th><th>Days at Warning</th><th>Deadly windows warned</th></tr></thead><tbody>"+
   at.map(([lab,r])=>`<tr><td>${lab}</td><td>${pct(r.watch_POD)}</td><td>${pct(r.warning_POD)}</td><td>${pct(r.warning_FAR)}</td><td>${fx(r.warning_CSI)}</td><td>${pct(r.warning_alert_rate)}</td><td>${pct(r.fatal_POD_warning)}</td></tr>`).join("")+"</tbody>";
}
const gs=V.scores_gfs_subset||[];
if(gs.length){const rr=[];for(const h of [1,3]){rr.push({grp:h===1?"Next day":"Next 3 days"});for(const [m,f,lab,cls] of [["climatology","none","Climatology",""],["sevenhills","none","Seven Hills, no forecast","sh"],["sevenhills","gfs","Seven Hills + GFS as issued","sh"],["sevenhills","perfect","Seven Hills + observed rain (bound)","ub"]]){const r=get(gs,h,m,f);if(r)rr.push({lab,v:r.PR_AUC,lo:r.PR_AUC_lo,hi:r.PR_AUC_hi,cls})}}bars($("barsg"),rr)}
else $("barsg").textContent="Not available";
if(V.leakage){const L=V.leakage;bars($("leak"),[{lab:"Random row split (leaky)",v:L.random_split_PR_AUC},{lab:"Trained before 2024 (honest)",v:L.forward_PR_AUC??L.forward_2024_PR_AUC,cls:"sh"}])}
if(V.leave_province_out){const rr=[];for(const r of V.leave_province_out){rr.push({grp:r.province+` (${r.n_events} event windows)`});rr.push({lab:"Seven Hills",v:r.PR_AUC,cls:"sh"});rr.push({lab:"Seasonal climatology",v:r.PR_AUC_clim})}bars($("lpo"),rr)}

// reliability
const HO=D.holdout;
if(HO){
  $("holdout").hidden=false;
  const g=(subset,m,f)=>HO.scores.find(r=>r.subset===subset&&r.model===m&&r.fut===f);
  const rowsHO=(subset,list)=>list.map(([lab,m,f,cls])=>{const r=g(subset,m,f);return r?{lab,v:r.PR_AUC,lo:r.PR_AUC_lo,hi:r.PR_AUC_hi,cls}:null}).filter(Boolean);
  bars($("ho-all"),rowsHO("all",[["Climatology","climatology","none",""],["Seven Hills, no forecast","sevenhills","none","sh"]]));
  bars($("ho-gfs"),rowsHO("gfs_window",[["Climatology","climatology","none",""],["No forecast","sevenhills","none",""],["With GFS as issued","sevenhills","gfs","sh"],["Observed future rain (bound)","sevenhills","perfect","ub"]]));
  const L=HO.decision.labels;
  $("ho-p").textContent=`The models that run every day, trained on 2016–2024, were scored once on ${L.event_windows_h3.toLocaleString()} landslide windows from ${fmtD(L.start)} to ${fmtD(L.end)}. The test design was committed before any 2025 or 2026 prediction was scored.`;
  const A=HO.alerts.filter(r=>(r.subset==="gfs_window"&&r.fut==="gfs")||(r.subset==="all"&&r.fut==="none"));
  A.sort((a,b)=>(a.fut+a.year).localeCompare(b.fut+b.year));
  $("ho-alerts").innerHTML="<thead><tr><th>Forecast</th><th>Year</th><th>Warning: caught</th><th>Warning: false-alarm ratio</th><th>Deadly windows warned</th></tr></thead><tbody>"+
   A.map(r=>`<tr><td>${r.fut==="gfs"?"With GFS (monsoon)":"No forecast (all days)"}</td><td>${r.year}</td><td>${pct(r.hit_rate_warning)}</td><td>${pct(r.false_alarm_ratio)}</td><td>${pct(r.fatal_hit_rate_warning)}</td></tr>`).join("")+"</tbody>";
  const c=HO.decision.season_calibration;
  $("ho-note").textContent=`Late reports in BIPAD can leave the final weeks under-recorded, which lowers scores. Season-aware calibration was tested here too: ${c.adopt?"it passed and is now in the daily job.":"it did not pass, so the daily job keeps the earlier calibration."}`;
}
const rel=$("rel");
function drawRel(){const w=rel.clientWidth||380,h=w*0.8,m=34;rel.setAttribute("viewBox",`0 0 ${w} ${h}`);
  const R=(V.reliability||{});const ser=[["h3_none","var(--car)","No rain forecast"],["h3_perfect","var(--pru)","Observed rain"]];
  let mx=0.02;for(const [k] of ser)for(const [a,b] of (R[k]||[]))mx=Math.max(mx,a,b);mx=Math.min(1,mx*1.1);
  const X=v=>m+(w-m-10)*v/mx,Y=v=>h-m-(h-m-10)*v/mx;
  let s=`<line x1="${X(0)}" y1="${Y(0)}" x2="${X(mx)}" y2="${Y(mx)}" stroke="var(--mute)" stroke-dasharray="4 4"/>`;
  s+=`<line x1="${X(0)}" y1="${Y(0)}" x2="${X(mx)}" y2="${Y(0)}" stroke="var(--rule)"/><line x1="${X(0)}" y1="${Y(0)}" x2="${X(0)}" y2="${Y(mx)}" stroke="var(--rule)"/>`;
  for(const t of [0,mx/2,mx])s+=`<text x="${X(t)}" y="${h-m+16}" font-size="12" text-anchor="middle" fill="var(--mute)">${Math.round(t*100)}%</text><text x="${m-6}" y="${Y(t)+4}" font-size="12" text-anchor="end" fill="var(--mute)">${Math.round(t*100)}%</text>`;
  ser.forEach(([k,c,lab],j)=>{const pts=R[k]||[];if(!pts.length)return;s+=`<polyline fill="none" stroke="${c}" stroke-width="2" points="${pts.map(([a,b])=>X(a)+","+Y(b)).join(" ")}"/>`+pts.map(([a,b])=>`<circle cx="${X(a)}" cy="${Y(b)}" r="3.5" fill="${c}"/>`).join("")+`<text x="${m+8}" y="${16+j*17}" font-size="13" fill="${c}">${lab}</text>`});
  rel.innerHTML=s}
const roRel=new ResizeObserver(drawRel);roRel.observe(rel);

// 2026 rain + probability for Rasuwa
const rc=$("rain26");
function drawRain(){const w=rc.clientWidth||420,h=Math.max(220,w*0.55),m=30;rc.setAttribute("viewBox",`0 0 ${w} ${h}`);
  const rain=(D.aug2026_rain||[]).filter(r=>r.district==="Rasuwa").map(r=>({d:r.date,v:r.power_r1}));
  // power_r1 at date t is rain on t-1: shift back one day for display
  const days=rain.map(r=>({d:addDays(r.d,-1),v:r.v}));
  if(!days.length){rc.innerHTML="";return}
  const ev=D.aug2026,v=ev.v.h3_gfs||ev.v.h3_none,ri=geo.findIndex(g=>g.n==="Rasuwa");
  const pr=ev.dates.map((d,j)=>({d,p:v.p[j][ri]}));
  const all=days.map(x=>x.d);const x0=all[0],n=all.length;const idx=d=>{const [y,m1,dd]=d.split("-").map(Number),[y0,m0,d0]=x0.split("-").map(Number);return Math.round((new Date(y,m1-1,dd)-new Date(y0,m0-1,d0))/864e5)};
  const X=i=>m+(w-m-8)*(i+0.5)/n;const top=h*0.5;
  const mxr=Math.max(...days.map(x=>x.v||0),20);
  let s=`<text x="${m}" y="14" font-size="12" fill="#a7afbd">daily rain, mm (max ${mxr.toFixed(0)})</text>`;
  days.forEach((x,i)=>{const bh=(top-24)*(x.v||0)/mxr;s+=`<rect x="${X(i)-(w-m)/n*0.4}" y="${top-bh}" width="${(w-m)/n*0.8}" height="${bh}" fill="#79b8ff"/>`});
  const mp=Math.max(0.1,...pr.map(q=>q.p||0))*1.15;const Yp=p=>h-m-(h-m-top-14)*p/mp;
  const thr=(D.meta?.h3_gfs?.thresholds?.warning)??(D.meta?.h3_none?.thresholds?.warning);
  s+=`<text x="${m}" y="${top+16}" font-size="12" fill="#a7afbd">3-day probability, Rasuwa</text>`;
  if(thr&&thr<mp)s+=`<line x1="${m}" x2="${w-8}" y1="${Yp(thr)}" y2="${Yp(thr)}" stroke="#ff6b76" stroke-dasharray="5 4"/><text x="${w-10}" y="${Yp(thr)-4}" font-size="12" text-anchor="end" fill="#ff6b76">warning threshold</text>`;
  s+=`<polyline fill="none" stroke="#ffffff" stroke-width="2" points="${pr.filter(q=>q.p!=null).map(q=>X(idx(q.d))+","+Yp(q.p)).join(" ")}"/>`;
  const e=idx("2026-08-26");s+=`<line x1="${X(e)}" x2="${X(e)}" y1="20" y2="${h-m}" stroke="#ff6b76" stroke-width="2"/><text x="${X(e)+5}" y="32" font-size="12" fill="#ff6b76">26 Aug avalanche</text>`;
  s+=`<text x="${m}" y="${h-8}" font-size="12" fill="#a7afbd">${fmtD(x0)}</text><text x="${w-8}" y="${h-8}" font-size="12" text-anchor="end" fill="#a7afbd">${fmtD(all[n-1])}</text>`;
  rc.innerHTML=s}
const roRain=new ResizeObserver(drawRain);roRain.observe(rc);
}
</script>
</body></html>
"""
