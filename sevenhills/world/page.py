"""HTML template for the Seven Hills world risk map."""
from __future__ import annotations

import json


def _finding(d: dict) -> str:
    sc = [r for r in d.get("scores", []) if r["region"] not in ("All", "Seven seas (open ocean)", "Antarctica")]
    by = {}
    for r in sc:
        by.setdefault(r["region"], {})[(r["model"], r["fut"])] = r
    tested = [k for k, v in by.items() if ("sevenhills", "none") in v and ("climatology", "none") in v]
    better = [k for k in tested if by[k][("sevenhills", "none")]["PR_AUC"] > by[k][("climatology", "none")]["PR_AUC"]]
    n = len(d["cell"])
    if tested:
        return (f"Seven Hills watches {n:,} landslide-prone places on Earth. Where landslides are catalogued, its "
                f"forecasts beat climatology on {len(better)} of {len(tested)} continents")
    return f"Seven Hills watches {n:,} landslide-prone places on Earth"


def render(d: dict) -> str:
    js = json.dumps(d, separators=(",", ":")).replace("</", "<\\/")
    m = d["meta"]
    rf = m.get("rain_forecast", "none")
    with_fc = rf.startswith("GEFS")
    fc_txt = (f" and NOAA's GEFS rain forecast ({rf[len('GEFS control run, '):] if with_fc else ''} run)" if with_fc else "")
    sub = (f"Next-3-day landslide chance from NOAA's global rain-gauge analysis (rain to {m['cpc_last_day']}){fc_txt}, issued for "
           f"{m['issue_day']}. Skill is tested only where landslides are catalogued; elsewhere it is unknown, and the map says so.")
    if not with_fc and d.get("gefs_decision", {}).get("use_gefs"):
        sub += " Today's GEFS run was unavailable, so this map uses the antecedent-rain model only."
    limits = ("Not yet included: soil moisture, ensemble rain-forecast spread and catalogues after 2023. Places without "
              "catalogued landslides have untested skill." if d.get("gefs_decision", {}).get("use_gefs") else
              "Not yet included: a validated global rain forecast (the GEFS test is reported above), soil moisture, and "
              "catalogues after 2023. Places without catalogued landslides have untested skill.")
    return (TEMPLATE.replace("%%FINDING%%", _finding(d)).replace("%%SUB%%", sub).replace("%%LIMITS%%", limits)
            .replace("%%DATA%%", js))


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Seven Hills world risk map</title>
<meta name="claude:search" content="A world map of research landslide-risk forecasts for about 25,000 landslide-prone grid cells, coloured by the chance of a reported landslide in the next three days. Click a place to see its probability, uncertainty, recent rain and whether the forecast has been tested there; switch to regional views and read skill by continent against climatology. Looks like a scientific figure plate with a warm risk scale. Also called a global landslide hazard map or early-warning dashboard.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Literata:opsz,wght@7..72,400;7..72,600;7..72,700&display=swap" rel="stylesheet">
<style>
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#0f1217);--ink:light-dark(#10131a,#e8ebf1);--mute:light-dark(#596170,#9ba4b4);
--rule:light-dark(#e2e5eb,#272c36);--panel:light-dark(#f6f7f9,#161a22);--car:light-dark(#c1121f,#ff5c68);--pru:light-dark(#0b4f8a,#79b8ff);
--land:light-dark(#eceef2,#1d222c);--coast:light-dark(#b9bfca,#3a414e);--sea:light-dark(#ffffff,#0f1217)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:72px}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Literata,Georgia,"Times New Roman",serif;overflow-x:clip}
.band{padding-block:clamp(24px,4vw,56px);padding-left:max(5vw,16px,env(safe-area-inset-left,0px));padding-right:max(5vw,16px,env(safe-area-inset-right,0px))}
.wrap{max-width:1240px;margin:0 auto}
h1{font-size:clamp(30px,4.2vw,48px);line-height:1.06;font-weight:600;margin:.2em 0 .35em;max-width:24em;letter-spacing:-.01em}
h2{font-size:clamp(24px,2.8vw,34px);line-height:1.1;font-weight:600;margin:0 0 .4em}
h3{font-size:18px;margin:1.4em 0 .4em}
p{max-width:68ch;margin:.4em 0 .8em}
.name{font-weight:700;color:var(--car);font-size:17px}
.sub{color:var(--mute);font-size:17px}
.note{color:var(--mute);font-size:14px}
a{color:var(--pru)}
.tool{display:grid;grid-template-columns:minmax(0,2.3fr) minmax(0,1fr);gap:clamp(16px,2.4vw,32px);align-items:start}
@media(max-width:900px){.tool{grid-template-columns:minmax(0,1fr)}}
.ctrls{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px}
.ctrls button,.tog{font:inherit;font-size:15px;min-height:44px;padding:0 13px;border:1px solid var(--rule);border-radius:10px;background:var(--bg);color:var(--ink);cursor:pointer}
.ctrls button[aria-pressed=true]{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.tog{display:inline-flex;align-items:center;gap:8px}
.tog input{width:20px;height:20px;accent-color:var(--car)}
button:focus-visible,input:focus-visible{outline:3px solid var(--pru);outline-offset:2px}
#mapbox{position:relative;border-radius:12px;overflow:hidden;background:var(--sea);border:1px solid var(--rule)}
canvas{display:block;width:100%;cursor:crosshair}
.panel{background:var(--panel);border-radius:14px;padding:18px 18px 10px}
.dname{font-size:24px;font-weight:600;line-height:1.15;margin:0}
.big{font-size:44px;font-weight:600;line-height:1;margin:10px 0 2px}
.kv{display:grid;grid-template-columns:auto minmax(0,1fr);gap:4px 14px;font-size:15px;margin:12px 0}
.kv dt{color:var(--mute)}.kv dd{margin:0}
.tag{display:inline-block;padding:3px 10px;border-radius:999px;font-size:14px;font-weight:600;margin-top:6px}
.legend{display:flex;align-items:center;gap:10px;flex-wrap:wrap;font-size:14px;color:var(--mute);margin:10px 0}
.ramp{height:12px;width:220px;border-radius:3px;background:linear-gradient(90deg,#fff1b8,#f6b26b,#e0605d,#a10f1e,#4a0610)}
ol{padding-left:1.4em;margin:6px 0}
ol li{margin:2px 0}
ol button{font:inherit;font-size:15px;background:none;border:0;color:var(--pru);cursor:pointer;padding:6px 0;text-align:left;min-height:32px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:clamp(18px,3vw,40px)}
.bars{display:grid;gap:7px;margin:8px 0 4px}
.br{display:grid;grid-template-columns:minmax(0,11em) minmax(0,1fr) 3.6em;gap:10px;align-items:center;font-size:14px}
.tr{position:relative;height:18px;background:var(--land);border-radius:4px}
.fl{position:absolute;left:0;top:0;bottom:0;border-radius:4px;background:var(--mute)}
.fl.sh{background:var(--car)}.fl.lab{background:var(--pru)}
.ci{position:absolute;top:50%;height:2px;background:var(--ink);transform:translateY(-50%)}
.ci::before,.ci::after{content:"";position:absolute;top:-4px;width:2px;height:10px;background:var(--ink)}.ci::before{left:0}.ci::after{right:0}
.num{text-align:right;font-variant-numeric:tabular-nums}
.grp{font-size:14px;color:var(--mute);margin:12px 0 2px}
.dark{background:light-dark(#10131a,#0a0c10);color:#e8ebf1}.dark .note{color:#a7afbd}.dark a{color:#8cc4ff}.dark h2{color:#fff}
ul{padding-left:1.2em;max-width:72ch}li{margin:.3em 0}
footer{font-size:14px;color:var(--mute)}
</style>
</head><body>
<header class="band" style="padding-bottom:8px"><div class="wrap">
<div class="name">Seven Hills</div>
<h1>%%FINDING%%</h1>
<p class="sub">%%SUB%%</p>
</div></header>

<section class="band" style="padding-top:6px" id="map-tool"><div class="wrap">
<div class="ctrls" id="views" role="group" aria-label="Map view"></div>
<div class="ctrls"><label class="tog" for="tested"><input type="checkbox" id="tested"> Only places where skill was tested</label></div>
<div class="tool">
  <div>
    <div id="mapbox"><canvas id="map" aria-label="World map of landslide forecast probability by grid cell"></canvas></div>
    <div class="legend"><span>Chance of a reported landslide in the next 3 days</span><span>&lt;0.1%</span><span class="ramp"></span><span>&gt;10%</span></div>
    <p class="note">Each square is a 0.5° cell (about 55 km) where at least a tenth of the land is moderately to highly landslide-prone (NASA global susceptibility map). Probabilities reflect landslides that end up in catalogues, so where reporting is sparse, real landslides are more frequent than shown.</p>
  </div>
  <aside class="panel" aria-live="polite">
    <p class="note" style="margin:0">Select a place on the map</p>
    <h2 class="dname" id="c-name"></h2>
    <div class="note" id="c-pos"></div>
    <div class="big" id="c-p"></div>
    <div class="note" id="c-int"></div>
    <span class="tag" id="c-tag"></span>
    <dl class="kv">
      <dt>Rain, last 7 days</dt><dd id="c-r7"></dd>
      <dt>Versus normal</dt><dd id="c-an"></dd>
      <dt id="c-frl" hidden>Forecast rain, 4 days</dt><dd id="c-fr" hidden></dd>
    </dl>
    <h3 style="margin-top:.6em">Highest chance today</h3>
    <ol id="top"></ol>
  </aside>
</div>
</div></section>

<section class="band" style="background:var(--panel)" id="skill"><div class="wrap">
<h2>Tested on years the model never saw, continent by continent</h2>
<p>Each year from 2014 to 2021 was forecast by a model trained only on earlier years, with a 30-day purge gap. A day counts as "no landslide" only in places with catalogued landslides in the previous three years, because silence elsewhere may just mean nobody reported. Whiskers are 95% block-bootstrap intervals.</p>
<div class="grid2">
  <div><h3>PR-AUC by continent, next 3 days, no rain forecast</h3><div id="bars"></div></div>
  <div><h3>Where the labels come from</h3><div id="labs"></div>
    <p class="note">Catalogued, dated, rain-related landslide cell-days per continent (UGLC, 2006–2023). The imbalance is in reporting, not in nature. Africa and much of Asia are under-recorded.</p></div>
</div>
<div class="grid2">
  <div><h3>A continent the model never saw (ROC-AUC, 0.5 = chance)</h3><div id="loco"></div>
    <p class="note">Trained on the other continents up to 2015, tested on the held-out continent in 2016–2018. The transfer variant drops calendar features, because wet seasons fall in different months in different places. Grey: a seasonal baseline from the other continents. Skill transfers only partly, so local labels still matter.</p></div>
  <div><h3 id="ub-h">What observed future rain would add</h3><div id="ub"></div>
    <p class="note" id="ub-note">The same model given the actual rain of the next days, an upper bound on what a good rainfall forecast could add. In Nepal, real GFS forecasts recovered about half of this gap.</p></div>
</div>
</div></section>

<section class="band dark" id="nepal"><div class="wrap">
<h2>Proving ground: Nepal</h2>
<p>With Nepal's verified BIPAD records, Seven Hills was replayed on the September 2024 disaster using only data to 2023. With the GFS rain forecast, Warnings covered two-thirds of the district-days with reported landslides on 24–28 September, mostly a day or more ahead. The same page shows where the method stops: the rain-free Langtang rock-ice avalanche of August 2026.</p>
<p><a id="nepal-link" href="#">Open the Nepal case study</a></p>
</div></section>

<section class="band" id="method"><div class="wrap">
<h2>How the world layer works, and its limits</h2>
<ul>
<li>Rain: NOAA CPC global daily gauge analysis, 0.5°. Because its day ends at a country-dependent local hour, observed rain is used only up to two days before issue; the day before belongs to the forecast window.</li>
<li>Labels: Unified Global Landslide Catalogue (UGLC, CC-BY-NC-4.0), dated records with rainfall or unrecorded triggers, location within 25 km; earthquake-triggered inventories removed.</li>
<li>Model: LightGBM ensemble with rain-monotone constraints and hemisphere-adjusted season; negatives subsampled and re-weighted; calibrated on the last training year.</li>
<li id="gefs-li" hidden>Rain forecast: the control run of NOAA's GEFSv12 ensemble, issued at 00 UTC the day before, covering four UTC days. The model learned how far to trust it from GEFSv12 reforecasts (2009–2019), and was tested on years it never saw and on forecasts as NOAA issued them (2020–2023). The test design was fixed and committed before any result existed.</li>
<li>%%LIMITS%%</li>
<li>Gauge density sets the quality of the rain input: sparse gauges in high mountains and much of Africa smooth out storms.</li>
</ul>
<p class="note">Data: NOAA CPC Global Unified Gauge-Based Analysis of Daily Precipitation, provided by the NOAA PSL, Boulder, Colorado, USA, from their website at <a href="https://psl.noaa.gov">psl.noaa.gov</a>. Unified Global Landslide Catalogue (UGLC), CC-BY-NC-4.0 (<a href="https://zenodo.org/records/18643456">Zenodo 18643456</a>); non-commercial use only. NASA global landslide susceptibility map (Stanley &amp; Kirschbaum 2017). NOAA GEFSv12 forecasts via NOAA Open Data Dissemination on AWS. Natural Earth country outlines (public domain).</p>
<footer>Seven Hills research prototype. Not an official warning service: follow national meteorological and disaster agencies.</footer>
</div></section>

<script>
{
const D=%%DATA%%;
const $=id=>document.getElementById(id);
const N=D.cell.length;
const latOf=c=>89.75-0.5*Math.floor(c/720), lonOf=c=>-179.75+0.5*(c%720);
const VIEWS=[["World",-180,180,-58,74],["South Asia",60,100,5,38],["East Asia",95,150,18,46],["Southeast Asia",92,135,-11,24],
 ["East Africa",22,52,-14,16],["Andes",-82,-60,-42,12],["Central America",-110,-58,6,30],["Europe",-12,32,35,62],["North America",-130,-60,24,55]];
let V=VIEWS[0],sel=-1,onlyTested=false;
const pct=p=>p==null?"–":p<0.001?"<0.1%":p<0.01?(p*100).toFixed(1)+"%":Math.round(p*100)+"%";
const STOPS=[[255,241,184],[246,178,107],[224,96,93],[161,15,30],[74,6,16]];
function col(p){const t=Math.max(0,Math.min(1,(Math.log10(Math.max(p,1e-4))+4)/3));const x=t*(STOPS.length-1),i=Math.min(STOPS.length-2,Math.floor(x)),f=x-i;
 const a=STOPS[i],b=STOPS[i+1];return `rgb(${Math.round(a[0]+(b[0]-a[0])*f)},${Math.round(a[1]+(b[1]-a[1])*f)},${Math.round(a[2]+(b[2]-a[2])*f)})`}
const cv=$("map"),ctx=cv.getContext("2d");
// canvas cannot read light-dark() values: resolve each colour through a probe element
const probe=document.createElement("span");probe.hidden=true;document.body.append(probe);
const rc=v=>{probe.style.color=`var(${v})`;return getComputedStyle(probe).color};
let W=800,H=400;
function proj(lon,lat){const [,L0,L1,B,T]=V;return [(lon-L0)/(L1-L0)*W,(T-lat)/(T-B)*H]}
function draw(){
  const box=$("mapbox"),w=box.clientWidth||800,[,L0,L1,B,T]=V,mid=(T+B)/2*Math.PI/180;
  W=w;H=Math.round(w*(T-B)/((L1-L0)*(V[0]==="World"?1:Math.cos(mid))));H=Math.min(H,Math.round(w*0.9));
  const r=window.devicePixelRatio||1;cv.width=W*r;cv.height=H*r;cv.style.height=H+"px";ctx.setTransform(r,0,0,r,0,0);
  ctx.fillStyle=rc("--sea");ctx.fillRect(0,0,W,H);
  ctx.fillStyle=rc("--land");ctx.strokeStyle=rc("--coast");ctx.lineWidth=0.6;
  for(const rings of D.outline)for(const ring of rings){ctx.beginPath();for(let k=0;k<ring.length;k+=2){const [x,y]=proj(ring[k],ring[k+1]);k?ctx.lineTo(x,y):ctx.moveTo(x,y)}ctx.closePath();ctx.fill();ctx.stroke()}
  const cw=0.5/(L1-L0)*W,ch=0.5/(T-B)*H;
  for(let i=0;i<N;i++){if(onlyTested&&!D.lab[i])continue;const lat=latOf(D.cell[i]),lon=lonOf(D.cell[i]);if(lon<L0-1||lon>L1+1||lat<B-1||lat>T+1)continue;
    const [x,y]=proj(lon-0.25,lat+0.25);ctx.fillStyle=col(D.p[i]);ctx.fillRect(x,y,Math.max(cw,1),Math.max(ch,1))}
  if(sel>=0){const [x,y]=proj(lonOf(D.cell[sel])-0.25,latOf(D.cell[sel])+0.25);ctx.strokeStyle=rc("--ink");ctx.lineWidth=2;ctx.strokeRect(x-2,y-2,Math.max(cw,1)+4,Math.max(ch,1)+4)}
}
function find(c){let lo=0,hi=N-1;while(lo<=hi){const m=(lo+hi)>>1;if(D.cell[m]===c)return m;D.cell[m]<c?lo=m+1:hi=m-1}return -1}
cv.addEventListener("click",e=>{const b=cv.getBoundingClientRect(),[,L0,L1,B,T]=V;const lon=L0+(e.clientX-b.left)/W*(L1-L0),lat=T-(e.clientY-b.top)/H*(T-B);
  const c=Math.floor((90-lat)/0.5)*720+(Math.floor((lon+180)/0.5)%720);const k=find(c);if(k>=0){sel=k;panel();draw()}});
function panel(){if(sel<0)return;const lat=latOf(D.cell[sel]),lon=lonOf(D.cell[sel]);
  $("c-name").textContent=D.ci[sel]>=0?D.countries[D.ci[sel]]:"Unnamed land";
  $("c-pos").textContent=`${Math.abs(lat).toFixed(2)}°${lat>=0?"N":"S"}, ${Math.abs(lon).toFixed(2)}°${lon>=0?"E":"W"}`;
  $("c-p").textContent=pct(D.p[sel]);$("c-int").textContent=`80% interval ${pct(D.lo[sel])} to ${pct(D.hi[sel])} · next 3 days`;
  const t=$("c-tag");t.textContent=D.lab[sel]?"Skill tested here":"Skill untested here: no catalogued landslides to check against";
  t.style.background=D.lab[sel]?"var(--pru)":"var(--land)";t.style.color=D.lab[sel]?"#fff":"var(--ink)";
  $("c-r7").textContent=D.r7[sel].toFixed(0)+" mm (to two days before issue)";
  $("c-an").textContent=D.anom[sel]>0?(D.anom[sel]).toFixed(1)+"× the usual for this time of year":"–";
  if(D.fr){$("c-frl").hidden=false;$("c-fr").hidden=false;$("c-fr").textContent=D.fr[sel]==null?"–":D.fr[sel].toFixed(0)+" mm (GEFS, day before issue to day 3)"}}
function views(){$("views").replaceChildren(...VIEWS.map(v=>{const b=document.createElement("button");b.textContent=v[0];b.setAttribute("aria-pressed",String(v===V));
  b.addEventListener("click",()=>{V=v;views();draw()});return b}))}
$("tested").addEventListener("change",e=>{onlyTested=e.target.checked;draw()});
const order=[...Array(N).keys()].sort((a,b)=>D.p[b]-D.p[a]).slice(0,10);
$("top").replaceChildren(...order.map(k=>{const li=document.createElement("li"),b=document.createElement("button");
  b.textContent=`${D.ci[k]>=0?D.countries[D.ci[k]]:"Unnamed"} (${latOf(D.cell[k]).toFixed(1)}, ${lonOf(D.cell[k]).toFixed(1)}): ${pct(D.p[k])}`;
  b.addEventListener("click",()=>{sel=k;panel();draw()});li.append(b);return li}));
sel=order[0];views();panel();
const ro=new ResizeObserver(draw);ro.observe($("mapbox"));
const themeObs=new MutationObserver(draw);themeObs.observe(document.documentElement,{attributes:true,attributeFilter:["data-theme"]});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change",draw);
$("nepal-link").href=D.nepal_page;

// skill bars
const fx=v=>v==null||isNaN(v)?"–":v.toFixed(2);
function bars(el,rows){rows=rows.filter(r=>r.grp||(r.v!=null&&!isNaN(r.v)));const mx=Math.max(...rows.map(r=>r.hi??r.v??0),0.01)*1.05;
  el.innerHTML=rows.map(r=>r.grp?`<div class="grp">${r.grp}</div>`:`<div class="br"><span>${r.lab}</span><span class="tr"><span class="fl ${r.cls||""}" style="width:${100*r.v/mx}%"></span>${r.lo!=null?`<span class="ci" style="left:${100*r.lo/mx}%;width:${100*(r.hi-r.lo)/mx}%"></span>`:""}</span><span class="num">${r.txt??fx(r.v)}</span></div>`).join("")}
const S=D.scores||[];const g=(reg,m,f)=>S.find(r=>r.region===reg&&r.model===m&&r.fut===f);
const regs=["All",...[...new Set(S.map(r=>r.region))].filter(r=>r!=="All"&&r!=="Seven seas (open ocean)"&&r!=="Antarctica")];
const rows=[],ub=[];
for(const reg of regs){const s=g(reg,"sevenhills","none"),c=g(reg,"climatology","none"),p=g(reg,"sevenhills","perfect");if(!s||!c)continue;
  rows.push({grp:`${reg==="All"?"All continents":reg} (${s.events.toLocaleString()} event windows)`});
  rows.push({lab:"Seven Hills",v:s.PR_AUC,lo:s.PR_AUC_lo,hi:s.PR_AUC_hi,cls:"sh"});rows.push({lab:"Climatology",v:c.PR_AUC,lo:c.PR_AUC_lo,hi:c.PR_AUC_hi});
  if(p){ub.push({grp:reg==="All"?"All continents":reg});ub.push({lab:"No rain forecast",v:s.PR_AUC,cls:"sh"});ub.push({lab:"Observed future rain",v:p.PR_AUC,cls:"lab"})}}
bars($("bars"),rows);
const GS=D.gefs_scores||[];
if(GS.length){const gg=(reg,m,f)=>GS.find(r=>r.region===reg&&r.model===m&&r.fut===f);ub.length=0;
  for(const reg of regs){const n=gg(reg,"sevenhills","none"),f=gg(reg,"sevenhills","gefs"),p=gg(reg,"sevenhills","perfect");if(!n||!f)continue;
    ub.push({grp:`${reg==="All"?"All continents":reg} (${n.events.toLocaleString()} event windows)`});
    ub.push({lab:"No rain forecast",v:n.PR_AUC,lo:n.PR_AUC_lo,hi:n.PR_AUC_hi,cls:"sh"});
    ub.push({lab:"GEFS forecast",v:f.PR_AUC,lo:f.PR_AUC_lo,hi:f.PR_AUC_hi,cls:"lab"});
    if(p)ub.push({lab:"Observed future rain",v:p.PR_AUC})}
  $("ub-h").textContent="What a real rain forecast adds (PR-AUC, 2014–2019)";
  $("ub-note").textContent="Same model and rows, trained on years before each test year. GEFS: NOAA's GEFSv12 control run issued the day before (reforecast archive). Grey: observed future rain, the upper bound no forecast can reach.";
  $("gefs-li").hidden=!(D.gefs_decision&&D.gefs_decision.use_gefs)}
bars($("ub"),ub);
const L=D.label_counts||{};bars($("labs"),Object.entries(L).map(([k,v])=>({lab:k,v:v,txt:v.toLocaleString(),cls:"lab"})));
const LC=D.leave_continent_out||[];const lr=[];for(const r of LC){lr.push({grp:`${r.continent} (${r.events} event windows)`});
  if(r.ROC_AUC_full==null){lr.push({lab:"Too few labels to test",v:0,txt:"–"});continue}
  lr.push({lab:"All features",v:r.ROC_AUC_full,cls:"sh"});lr.push({lab:"Transfer (no calendar)",v:r.ROC_AUC_transfer,cls:"lab"});
  lr.push({lab:"Seasonal baseline",v:r.ROC_AUC_seasonal})}
bars($("loco"),lr);
}
</script>
</body></html>
"""
