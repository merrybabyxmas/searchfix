"""Local interactive review. Projection never determines acceptance."""

import json
from pathlib import Path

from searchfix.studio.visualization import project


def render(plan, path, embed, method):
    coords, name = project([p.query for p in plan.proposals], embed, method)
    data = [
        dict(
            q=p.query,
            rank=p.rank,
            t=p.titles[: p.rank],
            ids=p.ids[: p.rank],
            v=p.verdict,
            m=p.margin,
            x=32 + x * 616,
            y=32 + y * 346,
        )
        for p, (x, y) in zip(plan.proposals, coords)
    ]
    page = (
        PAGE.replace("PROJECTION", name)
        .replace("REVIEW_ID", plan.id)
        .replace("PAYLOAD", json.dumps(data, allow_nan=False).replace("<", "\\u003c"))
    )
    Path(path).write_text(page, encoding="utf8")
    return Path(path)


PAGE = r"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SearchFix · 검색어 검토</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:30px 4vw;max-width:1440px;background:#f4f6f7;color:#142d38;font:15px/1.55 system-ui,sans-serif;word-break:keep-all}header,.row,nav{display:flex;align-items:center;gap:10px;flex-wrap:wrap}header,.row{justify-content:space-between}h1{font-size:26px;letter-spacing:-1px;margin:14px 0 2px}h2{font-size:21px;margin:9px 0}b{color:#08776b}small,p{color:#54707a;margin:4px 0 12px}button,input,select{font:inherit;border-radius:8px;padding:8px 13px;border:1px solid #d7dfe3;background:white;color:inherit}button{cursor:pointer}button:hover{border-color:#008676}button:disabled{opacity:.45;cursor:default}.go{background:#086958;color:white;border:none;font-weight:bold}main{display:grid;grid-template-columns:1.8fr 1fr;gap:18px;margin:18px 0}section{border:1px solid #dbe4e8;border-radius:16px;background:white;padding:20px;overflow-wrap:anywhere;min-width:0}svg{width:100%;background:radial-gradient(#d9e2e4 1px,transparent 1px) 0 0/18px 18px;margin:14px 0;border-radius:8px;touch-action:none;user-select:none}circle{cursor:pointer;stroke:white;stroke-width:2}circle:hover,.active{stroke:#162933;stroke-width:3}#details{max-height:360px;overflow:auto}article{padding:12px;border-radius:10px;background:#f3f6f7;margin:10px 0;font-size:14px}article:first-child{background:#e1f6ee}#list{max-height:300px;overflow:auto;margin-top:12px}#list button{display:block;border:0;border-bottom:1px solid #eef2f3;width:100%;text-align:left;border-radius:0}#list button:hover,#list .current{background:#eaf4f2}#tip{position:fixed;pointer-events:none;background:#112d38;color:white;border-radius:7px;padding:5px 10px;max-width:300px}input{max-width:100%}@media(max-width:830px){main{grid-template-columns:1fr}section{padding:12px}}
</style>
<header><strong>SearchFix　 /　 REVIEW</strong><nav><b id="count"></b><button class="go" id="download">선택 저장 ↓</button></nav></header>
<h1>다른 검색어에 적용할 수정</h1><p>점을 누르면 1위 변경안을 볼 수 있어요. 드래그해서 영역을 선택하거나 제외하세요. 지도에서 가까워도 검색 의도는 다를 수 있어요.</p>
<main><section><div class="row"><strong>PROJECTION · 검색어 지도</strong><small>🟢 선택　🔵 통과　🟠 검토　⚪ 반려</small></div>
<svg id="plot" viewBox="0 0 680 410" aria-label="검색어 분포"></svg>
<nav><select id="mode"><option value="add">드래그로 추가</option><option value="remove">드래그로 제외</option></select><button id="all">보이는 통과 건 선택</button><button id="clear">전체 해제</button></nav></section>
<section><b id="status"></b><h2 id="query"></h2><div id="details"></div><button class="go" id="toggle">선택</button></section></main>
<section><div class="row"><strong id="summary"></strong><nav><input id="filter" placeholder="검색어 찾기" aria-label="검색어 찾기"><select id="kind"><option value="">전체</option><option value="pass">통과</option><option value="review">검토</option><option value="reject">반려</option><option value="chosen">선택됨</option></select></nav></div><div id="list"></div></section>
<p>로컬 검토용 · 선택한 검색어가 JSON 파일에 저장됩니다. 반려 건은 잠겨 있으며, Python에서 선택 파일을 불러오기 전까지 검색 결과는 유지됩니다.</p>
<div id="tip" hidden></div>
<script>
const data=PAYLOAD,$=id=>document.getElementById(id),plot=$('plot'),chosen=new Set(),names={pass:'통과',review:'검토',reject:'반려'};
let current=data.find(d=>d.v==='pass')||data[0],start=null,box;
const visible=()=>data.filter(d=>d.q.toLowerCase().includes($('filter').value.toLowerCase())&&(!$('kind').value||($('kind').value==='chosen'?chosen.has(d):d.v===$('kind').value)));
function shape(name,attrs){let el=document.createElementNS('http://www.w3.org/2000/svg',name);for(let k in attrs)el.setAttribute(k,attrs[k]);plot.append(el);return el}
function draw(){
 plot.replaceChildren();$('list').replaceChildren();$('details').replaceChildren();$('tip').hidden=true;
 let rows=visible();if(!rows.includes(current))current=rows[0];
 $('summary').textContent='검색어 '+rows.length+' / '+data.length;
 $('count').textContent=chosen.size+'건 선택';$('download').disabled=!chosen.size;
 for(let d of rows){
 let c=shape('circle',{cx:d.x,cy:d.y,r:current===d?11:8,fill:chosen.has(d)?'#099a79':({pass:'#4984ce',reject:'#c6cfd4',review:'#ec9d36'})[d.v],class:d===current?'active':''});
 let b=document.createElement('button');b.textContent=(chosen.has(d)?'✓ 선택':names[d.v])+'　'+d.rank+' → 1　'+d.q;b.className=d===current?'current':'';
 b.onclick=c.onclick=()=>{current=d;draw()};$('list').append(b);
 c.onpointermove=e=>{let t=$('tip');t.hidden=false;t.textContent=d.q;t.style.left=Math.min(innerWidth-300,e.clientX+12)+'px';t.style.top=e.clientY+10+'px'};c.onpointerleave=()=>$('tip').hidden=true;
 }
 let d=current;$('toggle').disabled=!d||d.v==='reject';$('toggle').textContent=chosen.has(d)?'선택 해제':'선택에 추가';$('query').textContent=d?d.q:'표시할 검색어가 없어요';$('status').textContent=d?names[d.v]+(d.m===null?'':' · 점수 차이 '+d.m.toFixed(2)):'';
 if(!d)return;
 for(let i of [d.rank-1,...Array.from({length:d.rank-1},(_,k)=>k)]){
 let a=document.createElement('article'),label=document.createElement('b');label.textContent=(i+1)+' → '+(i===d.rank-1?1:i+2)+'위  ·  '+d.ids[i];a.append(label,document.createElement('br'),document.createTextNode(d.t[i]));$('details').append(a)}
 $('details').scrollTop=0;
}
function point(e){return new DOMPoint(e.clientX,e.clientY).matrixTransform(plot.getScreenCTM().inverse())}
plot.onpointerdown=e=>{if(e.target!==plot)return;plot.setPointerCapture(e.pointerId);start=point(e);box=shape('rect',{fill:'#00a57c22',stroke:'#00886b'})};
plot.onpointermove=e=>{if(!start)return;let p=point(e);for(let [k,v] of Object.entries({x:Math.min(start.x,p.x),y:Math.min(start.y,p.y),width:Math.abs(start.x-p.x),height:Math.abs(start.y-p.y)}))box.setAttribute(k,v)};
plot.onpointerup=e=>{if(!start)return;let p=point(e);for(let d of visible())if(d.v!=='reject'&&(d.x-p.x)*(d.x-start.x)<=0&&(d.y-p.y)*(d.y-start.y)<=0)chosen[$('mode').value==='add'?'add':'delete'](d);start=null;draw()};
plot.onpointercancel=()=>{start=null;draw()};
$('toggle').onclick=()=>{if(current&&current.v!=='reject')chosen[chosen.has(current)?'delete':'add'](current);draw()};
$('all').onclick=()=>{visible().filter(d=>d.v==='pass').forEach(d=>chosen.add(d));draw()};$('clear').onclick=()=>{chosen.clear();draw()};
$('kind').onchange=$('filter').oninput=draw;
$('download').onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({review:'REVIEW_ID',queries:[...chosen].map(d=>d.q)})],{type:'application/json'}));a.download='selection.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
draw();
</script></html>"""
