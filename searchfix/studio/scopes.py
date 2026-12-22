"""Offline per-edit scope editor. UMAP is a view, vectors are the model input."""

import json
from pathlib import Path

from searchfix.generalize.scopes import _encode
from searchfix.studio.visualization import project


def render(model, queries, path, method):
    if isinstance(queries, str):
        raise TypeError("Expected query collection")
    allq = dict.fromkeys(queries)
    edits = []
    for e in model.edits:
        for kind in ("include", "exclude"):
            e[kind] = list(e[kind])
        allq.update(dict.fromkeys([e["source"], *e["include"], *e["exclude"]]))
        edits.append(e)
    if not edits:
        raise ValueError("No active manual feedback")
    qs = list(allq)
    vs = _encode(model._embed, qs)
    xy, name = project(qs, lambda _: vs, method)
    data = dict(
        version=model.version,
        signed=model.config["policy"] in ("feedback", "percentile", "reason", "routed"),
        edits=edits,
        qs=qs,
        xy=xy,
        vs=vs.round(8).tolist(),
        protected=list(model._protected),
    )
    html = PAGE.replace("PROJECTION", name).replace(
        "DATA_HERE",
        json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c"),
    )
    if model.config["policy"] == "scoped":
        html = html.replace(
            "강도 0은 이 피드백의 전이만 끕니다. 직접 수정한 원본 검색어는 보호됩니다.",
            "강도 0은 원본 검색어를 포함해 이 피드백의 벡터 보정을 끕니다. 비활성화된 편집은 restore로 복원하세요.",
        )
    if model.config["policy"] == "routed":
        html = (
            html.replace("자동 적용 범위", "자동 판단 후보")
            .replace(
                "파란색은 원래 임베딩에서 판정한 범위입니다. 실제 순위가 바뀌는지는 상품과 점수에 따라 달라집니다. 규칙이 이미 있는 검색어에는 기존 규칙이 우선합니다.",
                "파란색은 자동 판단 후보입니다. 실제 적용 여부는 검색 결과와 다른 피드백에 따라 달라집니다. 직접 포함한 검색어는 자동 판단보다 우선합니다.",
            )
            .replace("model.apply_map", "profile.apply_map")
            .replace(
                "강도 0은 이 피드백의 전이만 끕니다. 직접 수정한 원본 검색어는 보호됩니다.",
                "강도 0은 이 피드백 전체를 끕니다.",
            )
        )
    Path(path).write_text(html, encoding="utf8")
    return Path(path)


PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SearchFix · 적용 영역</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1420px;padding:26px 4vw;background:#f4f6f8;color:#162a3a;font:15px/1.6 system-ui,sans-serif;word-break:keep-all}header,nav,.line{display:flex;align-items:center;gap:10px;flex-wrap:wrap}header,.line{justify-content:space-between}header{padding-bottom:16px;border-bottom:1px solid #d1dce1}strong{font-size:19px}b{color:#006e61}h1{font-size:28px;margin:22px 0 4px;letter-spacing:-1px}p,small{color:#536975;margin:4px 0 12px}main{display:grid;grid-template-columns:minmax(0,1.95fr) minmax(290px,1fr);gap:16px;margin:16px 0}section{padding:20px;min-width:0;background:white;border:1px solid #dbe3e9;border-radius:16px;overflow-wrap:anywhere}input,button,select{font:inherit;color:inherit;max-width:100%;background:white;padding:7px 12px;border:1px solid #cfdae1;border-radius:8px;cursor:pointer}button:hover,select:hover{border-color:#047f71}button:disabled{opacity:.48;cursor:default}button.on,#save{background:#006c60;color:white;border-color:#006c60}button.on[data-act=exclude]{background:#b94734;border-color:#b94734}input[type=range]{width:100%;padding:0;accent-color:#00796a}select{width:100%;text-overflow:ellipsis;margin:8px 0}svg{width:100%;margin:12px 0;background:radial-gradient(#d4dfe4 1px,transparent 1px) 0 0/18px 18px;touch-action:none;user-select:none;border-radius:8px}circle{cursor:pointer;stroke:white;stroke-width:1.3}circle:hover{stroke:#152c41;stroke-width:2.8}#hover{min-height:49px;background:#f4f7f9;padding:10px;border-radius:8px;font-size:14px}#list{max-height:235px;overflow:auto;margin-top:10px}#list button{text-align:left;width:100%;padding:5px 0;display:block;font-size:14px;border:0;border-bottom:1px solid #edf1f4;border-radius:0}#list button:hover{background:#eef8f6}#find{width:100%;cursor:text;margin-top:12px}#pair{font-size:13px;color:#4d6371}hr{border:0;border-top:1px solid #e4eaed;margin:16px 0}.pill{background:#ebf6f3;padding:4px 10px;border-radius:7px;color:#056458;font-size:13px}#key{font-size:13px}#key span{white-space:nowrap;margin-right:8px}@media(max-width:820px){main{grid-template-columns:1fr}body{padding:14px}section{padding:12px}button{font-size:14px}}
</style>
<header><nav><strong>SearchFix</strong> / Region editor <span class="pill" id="version"></span></nav><nav><b id="count"></b><button id="save">변경 저장 ↓</button></nav></header>
<h1>피드백 적용 영역</h1><p>피드백을 고르고 지도에서 점을 클릭하거나 빈 곳부터 드래그하세요. 포함과 제외 표시는 새 검색어의 적용 여부를 정하는 기준이 됩니다.</p>
<main><section>
<div class="line"><strong>PROJECTION · 검색어 지도</strong><b id="total"></b></div>
<select id="source" aria-label="피드백"></select><div id="pair"></div><hr>
<nav><button class="on" data-act="include">＋ 포함</button><button data-act="exclude">− 제외</button><button data-act="erase">표시 지우기</button><button id="undo">실행 취소</button></nav>
<svg id="plot" viewBox="0 0 740 410" aria-label="영역 드래그 편집"></svg>
<div id="key"><span style="color:#513faa">● 원본</span><span style="color:#008971">● 포함</span><span style="color:#c34130">● 제외</span><span style="color:#3976ce">● 자동 적용 범위</span><span style="color:#8699aa">● 범위 밖</span></div>
<div id="hover">점 위에 마우스를 올리면 검색어와 판정 근거가 표시됩니다.</div></section>
<section><div class="line"><strong>범위 조정</strong><button id="reset">이 피드백 초기화</button></div>
<p>최소 유사도를 낮추면 적용 영역이 넓어집니다.</p>
<label class="line" for="cut">최소 코사인 유사도 <b id="cv"></b></label><input type="range" min="0" max="1" step=".01" id="cut">
<label class="line" for="weight">보정 강도 <b id="wv"></b></label><input type="range" min="0" max="5" step=".05" id="weight">
<small>강도 0은 이 피드백의 전이만 끕니다. 직접 수정한 원본 검색어는 보호됩니다.</small>
<hr><div class="line"><strong>검색어</strong><b id="stats"></b></div>
<input placeholder="검색어 찾기" id="find" aria-label="검색어 찾기"><select id="show" aria-label="필터"><option value="all">전체 · 유사도 순</option><option value="inside">적용 영역</option><option value="marked">직접 표시</option><option value="out">영역 밖</option></select>
<div id="list"></div></section></main>
<p>파란색은 원래 임베딩에서 판정한 범위입니다. 실제 순위가 바뀌는지는 상품과 점수에 따라 달라집니다. 규칙이 이미 있는 검색어에는 기존 규칙이 우선합니다. JSON 파일을 저장한 뒤 model.apply_map으로 불러오세요.</p>
<script>
const data=DATA_HERE,$=id=>document.getElementById(id),plot=$('plot'),q=data.qs,idx=new Map(q.map((v,i)=>[v,i])),original=data.edits,items=structuredClone(original),undo=[],cache=new Map();
let k=0,act='include',start=null,rect,rows=[],slide=null;
$('version').textContent=data.version.slice(0,10);
original.forEach((e,i)=>$('source').add(new Option((i+1)+' / '+original.length+'　'+e.source,i)));
function sims(t){if(!cache.has(t)){let a=data.vs[idx.get(t)];cache.set(t,data.vs.map(v=>v.reduce((s,b,i)=>s+b*a[i],0)))}return cache.get(t)}
function record(){undo.push([k,structuredClone(items[k])])}
function edit(indices){record();let e=items[k];for(let i of indices){let t=q[i];if(t===e.source)continue;for(let l of ['include','exclude'])e[l]=e[l].filter(v=>v!==t);if(act!=='erase')e[act].push(t)}draw()}
function shape(tag,attrs){let n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(let a in attrs)n.setAttribute(a,attrs[a]);plot.append(n);return n}
function updates(){let out={};items.forEach((e,i)=>{if(JSON.stringify(e)!==JSON.stringify(original[i]))out[e.id]={include:e.include,exclude:e.exclude,reset:true,minimum:e.minimum,strength:e.strength}});return out}
function describe(r){$('hover').textContent=q[r.i]+'　·　포함 유사도 '+r.pos.toFixed(3)+'　·　제외 유사도 '+(r.neg===-1?'없음':r.neg.toFixed(3))+(data.protected.includes(q[r.i])?'　·　기존 규칙 보호':'')}
function listing(){
 let kind=$('show').value,word=$('find').value.toLowerCase();$('list').replaceChildren();
 for(let r of [...rows].sort((a,b)=>b.pos-a.pos)){
 if(!q[r.i].toLowerCase().includes(word)||kind==='inside'&&!r.inside||kind==='marked'&&!r.mark||kind==='out'&&r.inside)continue;
 let b=document.createElement('button');b.textContent=(r.mark|| (r.inside?'적용':'밖'))+'　'+r.pos.toFixed(2)+'　'+q[r.i];b.onclick=()=>edit([r.i]);b.onmouseenter=()=>describe(r);$('list').append(b)
 }}
function draw(){
 let e=items[k],p=[e.source,...e.include].map(sims),n=e.exclude.map(sims);
 $('source').value=k;$('pair').textContent='선호 '+e.prefer+'　↑　비교 '+e.over;
 $('cv').textContent=e.minimum.toFixed(2);$('wv').textContent=e.strength.toFixed(2);$('cut').value=e.minimum;$('weight').value=e.strength;
 $('stats').textContent='포함 '+e.include.length+' · 제외 '+e.exclude.length;
 let count=Object.keys(updates()).length;$('count').textContent=count+'개 변경';$('save').disabled=!count;$('undo').disabled=!undo.length;
 plot.replaceChildren();
 rows=q.map((t,i)=>{let pos=Math.max(...p.map(a=>a[i])),neg=Math.max(-1,...n.map(a=>a[i])),mark=t===e.source?'원본':e.include.includes(t)?'포함':e.exclude.includes(t)?'제외':'',inside=e.enabled!==false&&e.strength>0&&mark!=='제외'&&(!!mark||(data.signed&&e.minimum===0&&!n.length)||pos+1e-7>=e.minimum&&pos>neg+.025);return {i,pos,neg,inside,mark,x:22+data.xy[i][0]*696,y:20+data.xy[i][1]*370}});
 $('total').textContent=rows.filter(r=>r.inside).length+' / '+rows.length+'개 영역 내';
 for(let r of [...rows].sort((a,b)=>Number(!!a.mark)-Number(!!b.mark))){
 let color=({'원본':'#513faa','포함':'#008971','제외':'#c34130'})[r.mark]||(r.inside?'#3976ce':'#b3c3cf');
 let c=shape('circle',{cx:r.x,cy:r.y,r:r.mark?8:r.inside?6:4.5,fill:color});c.onclick=()=>{edit([r.i]);describe(rows[r.i])};c.onpointerenter=()=>describe(r)
 }listing()}
function pt(e){return new DOMPoint(e.clientX,e.clientY).matrixTransform(plot.getScreenCTM().inverse())}
plot.onpointerdown=e=>{if(e.target!==plot)return;plot.setPointerCapture(e.pointerId);start=pt(e);rect=shape('rect',{fill:'#05645822',stroke:'#056458'})};
plot.onpointermove=e=>{if(!start)return;let p=pt(e);for(let [a,b] of Object.entries({x:Math.min(start.x,p.x),y:Math.min(start.y,p.y),width:Math.abs(p.x-start.x),height:Math.abs(p.y-start.y)}))rect.setAttribute(a,b)};
plot.onpointerup=e=>{if(!start)return;let p=pt(e),s=start;start=null;edit(rows.filter(r=>(r.x-p.x)*(r.x-s.x)<=0&&(r.y-p.y)*(r.y-s.y)<=0).map(r=>r.i))};
plot.onpointercancel=()=>{start=null;draw()};
document.querySelectorAll('[data-act]').forEach(b=>b.onclick=()=>{act=b.dataset.act;document.querySelectorAll('[data-act]').forEach(c=>c.classList.toggle('on',c===b))});
$('reset').onclick=()=>{record();items[k]=structuredClone(original[k]);draw()};
$('source').onchange=e=>{k=Number(e.target.value);draw()};$('undo').onclick=()=>{let [i,e]=undo.pop();k=i;items[k]=e;draw()};
for(let [id,field] of [['cut','minimum'],['weight','strength']]){$(id).oninput=e=>{if(slide!==id)record();slide=id;items[k][field]=Number(e.target.value);draw()};$(id).onchange=()=>slide=null}
$('find').oninput=$('show').onchange=listing;
$('save').onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({version:data.version,changes:updates()},null,2)],{type:'application/json'}));a.download='regions.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1200)};
draw()
</script></html>"""
