// ---------- 値の書式 ----------
const D=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id);
const REV=D.context.is_revenue;
const MONEY=D.context.currency==='JPY'?'円':D.context.currency?' '+D.context.currency:'';
const OUT=REV?'売上':'KPI',INC='増分'+OUT,OUTU=REV?MONEY:'';
const ok=v=>v!==null&&v!==undefined&&Number.isFinite(v);
const esc=s=>String(s).replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const fix=(v,d)=>v.toLocaleString('ja-JP',{minimumFractionDigits:d,maximumFractionDigits:d});
const SCALES=[[1e12,'兆'],[1e8,'億'],[1e4,'万'],[1,'']];
const scaleOf=v=>SCALES.find(s=>Math.abs(v)>=s[0])||[1,''];
const amount=v=>{if(!ok(v))return'—';const[k,u]=scaleOf(v),x=v/k,a=Math.abs(x);return fix(x,a>=100||(k===1&&Number.isInteger(x))?0:k>1||a>=10?1:a>=1?2:3)+u};
const spend=v=>ok(v)?amount(v)+MONEY:'—',outcome=v=>ok(v)?amount(v)+OUTU:'—';
const pct=(v,d=1)=>ok(v)?fix(v*100,d)+'%':'—';
const ratio=v=>!ok(v)?'—':fix(v,Math.abs(v)>=100?0:Math.abs(v)>=1||v===0?2:Math.abs(v)>=0.01?3:4);
const signed=(v,f)=>!ok(v)?'—':(v>0?'+':v<0?'−':'±')+f(Math.abs(v));
const status={pass:['✓','問題なし'],review:['!','要確認'],fail:['✕','不合格']};
const st=s=>`<span class="st ${s}"><b>${status[s][0]}</b>${status[s][1]}</span>`;
const dot=c=>`<span class="nm"><span class="dot" style="--c:${c.col}"></span><span>${c.h}</span></span>`;
const names=l=>l.map(c=>c.name).join('、');
const desc=(l,f)=>[...l].sort((a,b)=>f(b)-f(a));
const sum=l=>l.reduce((a,b)=>a+b,0);
// 8 色を入力順に割り当て、9 番目からは同じ灰色にする
const paint=l=>{l.forEach((c,i)=>{c.h=esc(c.name);c.col=i<8?`var(--s${i+1})`:'var(--other)'});
 // 名前の列は、いちばん長い名前に合わせて広げる（上限は CSS）
 document.documentElement.style.setProperty('--longest',Math.ceil(Math.max(...l.map(c=>textWidth(c.name)))*1.2+20)+'px')};
const meta=sub=>{$('sub').textContent=sub;$('meta').innerHTML=D.context.meta.map(([k,v])=>`<span>${esc(k)} <b>${esc(v)}</b></span>`).join('')};
const tiles=(id,l)=>{$(id).innerHTML=l.map(([k,v,d])=>`<div class="tile"><div class="l">${k}</div><div class="v num">${v}</div>${d?`<div class="d">${d}</div>`:''}</div>`).join('')};
const table=(id,head,rows)=>{$(id).innerHTML=`<thead><tr>${head.map(h=>`<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr${r.sum?' class="sum"':''}>${r.map(v=>`<td>${v}</td>`).join('')}</tr>`).join('')}</tbody>`};
const legend=(id,l)=>{$(id).innerHTML=l.map(s=>`<span><i style="background:${s.col}"></i>${s.h}</span>`).join('')};
const shareBar=(l,f,fmt,h=34)=>{const T=sum(l.map(c=>Math.max(0,f(c))))||1;return`<div class="share" style="height:${h}px">${l.map(c=>`<div style="flex:${Math.max(0,f(c))/T};background:${c.col}" data-tip="${c.h}\n${fmt(f(c))}（${pct(Math.max(0,f(c))/T)}）"></div>`).join('')}</div>`};

// ---------- 図の部品 ----------
const ticks=(lo,hi,n=4)=>{const r=hi-lo||1,p=10**Math.floor(Math.log10(r/n)),s=[1,2,2.5,5,10].map(m=>m*p).find(m=>r/m<=n),a=[];for(let i=Math.ceil(lo/s-1e-9);i*s<=hi+s*1e-6;i++)a.push(+(i*s).toPrecision(12));return a};
const tick=v=>v.toLocaleString('ja-JP',{maximumSignificantDigits:4});
const textWidth=s=>[...s].reduce((a,c)=>a+(c.charCodeAt(0)<256?7:12.5),0);
const line=(xs,ys,X,Y)=>xs.map((x,i)=>(i?'L':'M')+X(x).toFixed(1)+','+Y(ys[i]).toFixed(1)).join('');
const band=(xs,lo,hi,X,Y)=>line(xs,hi,X,Y)+line([...xs].reverse(),[...lo].reverse(),X,Y).replace('M','L')+'Z';
const svg=(w,h,s)=>`<svg viewBox="0 0 ${w} ${h}" height="${h}" role="img">${s}</svg>`;
// 縦軸の目盛り。値は軸の最大値に合わせた単位（億・万）で書く
const yAxis=(w,p,Y,lo,hi,unit,n=4)=>{const[k,u]=scaleOf(Math.max(Math.abs(lo),Math.abs(hi)));return ticks(lo/k,hi/k,n).map(v=>`<line x1="${p.l}" x2="${w-p.r}" y1="${Y(v*k)}" y2="${Y(v*k)}" stroke="var(${v===0?'--axis':'--grid'})"/><text x="${p.l-6}" y="${Y(v*k)+4}" text-anchor="end">${tick(v)}</text>`).join('')+(u+unit?`<text x="0" y="${p.t-8}">単位: ${u+unit}</text>`:'')};
const charts=[];
// draw(幅) は SVG の文字列か、時系列なら {svg, x, n, p, h, tip} を返す
const chart=(el,draw)=>charts.push([el,draw]);
const ciScale=(l,extra=[])=>{const v=l.flatMap(e=>[e.lo,e.hi,e.mean]).concat(extra).filter(ok),lo=Math.min(0,...v),hi=Math.max(...v)*1.04||1;return{at:x=>(Math.max(lo,Math.min(hi,x))-lo)/(hi-lo)*100,lo,hi}};
const ciBar=(e,s,o={})=>`<div class="ci" style="--c:${o.col}" data-tip="${o.tip}">${ok(o.ref)&&o.ref<=s.hi?`<div class="ref" style="left:${s.at(o.ref)}%"></div>`:''}${o.prior?`<div class="prior" style="left:${s.at(o.prior[0])}%;width:${s.at(o.prior[1])-s.at(o.prior[0])}%"></div>`:''}<div class="rng" style="left:${s.at(e.lo)}%;width:${s.at(e.hi)-s.at(e.lo)}%"></div><div class="p" style="left:${s.at(o.point??e.mean)}%"></div></div>`;
const ciTicks=(s,cls='row val')=>`<div class="${cls}"><span></span><div class="ticks">${ticks(s.lo,s.hi,4).map(v=>`<span style="left:${s.at(v)}%">${tick(v)}</span>`).join('')}</div><span></span></div>`;
// 応答曲線。points は [{x, y, fill, label}]、range は制約の範囲
const curveChart=(el,c,cv,points,range)=>chart(el,w=>{const h=190,p={l:46,r:10,t:22,b:22},xm=cv.spend.at(-1)||1,lo=Math.min(0,...cv.lo),hi=Math.max(...cv.hi)*1.04||1,X=v=>p.l+v/xm*(w-p.l-p.r),Y=v=>p.t+(hi-v)/(hi-lo)*(h-p.t-p.b);
 let s=range?`<rect x="${X(range[0])}" y="${p.t}" width="${X(Math.min(range[1],xm))-X(range[0])}" height="${h-p.t-p.b}" fill="var(--zone)"/>`:'';
 s+=yAxis(w,p,Y,lo,hi,OUTU,3)+[0,.5,1].map(f=>`<text x="${X(f*xm)}" y="${h-5}" text-anchor="${['start','middle','end'][f*2]}">${f?spend(f*xm):0}</text>`).join('');
 s+=`<path d="${band(cv.spend,cv.lo,cv.hi,X,Y)}" fill="${c.col}" opacity=".16"/><path d="${line(cv.spend,cv.mean,X,Y)}" fill="none" stroke="${c.col}" stroke-width="2"/>`;
 s+=points.map(q=>`<circle cx="${X(q.x)}" cy="${Y(q.y)}" r="5" fill="${q.fill?'var(--ink)':'var(--surface)'}" stroke="${q.fill?'var(--surface)':'var(--ink)'}" stroke-width="2" data-tip="${c.h}（${q.label}）\n費用 ${spend(q.x)}\n${INC} ${outcome(q.y)}"/>`).join('');
 return svg(w,h,s)});

// ---------- 表示テーマ・描画・ツールチップ ----------
const start=()=>{
 const root=document.documentElement,btns=[...document.querySelectorAll('.seg button')];
 const set=t=>{if(t)root.dataset.theme=t;else delete root.dataset.theme;btns.forEach(b=>b.setAttribute('aria-pressed',b.dataset.t===t));try{localStorage.setItem('rm-report-theme',t)}catch{}};
 let saved='';try{saved=localStorage.getItem('rm-report-theme')||''}catch{}
 set(saved);btns.forEach(b=>b.onclick=()=>set(b.dataset.t));
 const tip=$('tip'),hide=()=>tip.style.opacity=0;
 const show=(text,x,y)=>{tip.textContent=text;const r=tip.getBoundingClientRect();tip.style.left=Math.max(8,Math.min(x+14,innerWidth-r.width-8))+'px';tip.style.top=(y-r.height-10<8?y+18:y-r.height-10)+'px';tip.style.opacity=1};
 charts.forEach(([el,draw])=>new ResizeObserver(()=>{const w=el.clientWidth;if(!w)return;const o=draw(w);if(typeof o==='string'){el.innerHTML=o;return}
  el.innerHTML=o.svg+'<div class="xh"></div>';const xh=el.querySelector('.xh');xh.style.top=o.p.t+'px';xh.style.height=o.h-o.p.t-o.p.b+'px';
  el.onpointermove=e=>{const px=e.clientX-el.getBoundingClientRect().left,i=Math.max(0,Math.min(o.n-1,Math.round((px-o.p.l)/(w-o.p.l-o.p.r)*(o.n-1))));xh.style.display='block';xh.style.left=o.x(i)+'px';show(o.tip(i),e.clientX,e.clientY)};
  el.onpointerleave=()=>{xh.style.display='none';hide()}}).observe(el));
 document.addEventListener('pointermove',e=>{const t=e.target.closest?.('[data-tip]');if(t)show(t.dataset.tip,e.clientX,e.clientY);else if(!e.target.closest?.('.chart'))hide()});
 document.addEventListener('scroll',hide,{passive:true});
};
