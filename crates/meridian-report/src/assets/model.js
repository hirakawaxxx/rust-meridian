const all=D.contributors,T=D.total,n=D.times.length;
paint(all);
const paid=all.filter(c=>c.paid),dates=D.times.map(t=>new Date(t+'T00:00:00Z')),dated=n>1&&dates.every(d=>!isNaN(d));
const gap=dated?(dates[1]-dates[0])/864e5:0,PER=gap===7?'週':gap===1?'日':gap>=28&&gap<=31?'か月':'期';
const converged=D.checks[0].status!=='fail';
const baseline={name:'ベースライン',h:'ベースライン',col:'var(--base)',share:T.baseline_share.mean,weekly:D.weekly.baseline,total:sum(D.weekly.baseline)};
all.forEach(c=>c.total=c.incremental.mean);
// 積み上げの図では、9 番目からの施策を 1 つにまとめる
const rest=all.slice(8),layers=[baseline,...all.slice(0,8)];
if(rest.length)layers.push({name:'その他',h:`その他（${rest.length} 件）`,col:'var(--other)',share:sum(rest.map(c=>c.share)),total:sum(rest.map(c=>c.total)),weekly:D.times.map((_,t)=>sum(rest.map(c=>c.weekly[t])))});
// KPI が売上でなければ、ROI の代わりに CPIK（事後中央値）を使う
const eff=REV?{n:'ROI',of:p=>p.roi,at:e=>e.mean,f:ratio,better:(a,b)=>b-a}:{n:'CPIK',of:p=>p.cpik,at:e=>e.median,f:spend,better:(a,b)=>a-b};
const val=c=>eff.at(eff.of(c.paid)),range=e=>`${eff.f(e.lo)} 〜 ${eff.f(e.hi)}`;
const byEff=[...paid].sort((a,b)=>eff.better(val(a),val(b))),byInc=desc(all,c=>c.total),byM=desc(paid,c=>c.paid.mroi.mean);
const best=byEff[0],second=byEff[1];
const overlap=second&&eff.of(best.paid).lo<=eff.of(second.paid).hi&&eff.of(second.paid).lo<=eff.of(best.paid).hi;
const mediaShare=T.incremental.mean/T.expected;

// ---------- サマリー ----------
meta(`${D.times[0]} 〜 ${D.times.at(-1)}（${n} ${PER}）・有料メディア ${paid.length} チャネル`);
if(!converged)$('alert').innerHTML=`<div class="alert" style="--c:var(--bad)">${st('fail')}<div><b>この結果は意思決定に使えません。</b>${esc(D.checks[0].finding)}。${esc(D.checks[0].value)}。以下の数値は、原因を調べるための参考です。</div></div>`;
$('finding').textContent=converged?`有料メディアは${OUT}の ${pct(mediaShare,0)} を生んだ。${eff.n} が最も${REV?'高い':'低い'}のは${best.name}（${eff.f(val(best))}）${overlap?`だが、区間は${second.name}と重なる`:''}。`:'学習が収束していないため、チャネルの比較はまだできない。';
const total=REV?T.roi:T.cpik;
tiles('tiles',[[`期間の${OUT}`,outcome(T.observed),'実績の合計'],[`有料メディアの${INC}`,outcome(T.incremental.mean),`90% 区間 ${outcome(T.incremental.lo)} 〜 ${outcome(T.incremental.hi)}`],['メディア費用',spend(T.spend),`${paid.length} チャネルの合計`],[`全体の ${eff.n}`,eff.f(eff.at(total)),`90% 区間 ${range(total)}`]]);
$('scSub').textContent=`費用、${INC}、${eff.n}（90% 区間）${REV?'、限界 ROI':''}`;
const maxS=Math.max(...paid.map(c=>c.paid.spend)),maxI=Math.max(...paid.map(c=>c.total)),effScale=ciScale(paid.map(c=>eff.of(c.paid)));
const effTip=c=>`${c.h}\n${eff.n} ${eff.f(val(c))}\n90% 区間 ${range(eff.of(c.paid))}`;
const effBar=(c,o={})=>ciBar(eff.of(c.paid),effScale,{col:c.col,tip:effTip(c),point:val(c),ref:REV?1:null,...o});
const bar=(v,max,col,label)=>`<div class="bw" style="--c:${col}"><div class="t"><div class="bar" style="width:${Math.max(0,v/max*100)}%"></div></div><span>${label}</span></div>`;
$('scorecard').innerHTML=[['チャネル',''],['費用','opt'],[INC,'opt'],[`${eff.n}（90% 区間）`,''],[REV?'限界 ROI':eff.n,'r']].map(([h,k])=>`<div class="h ${k}">${h}</div>`).join('')+paid.map(c=>`<div class="n">${dot(c)}</div><div class="opt">${bar(c.paid.spend,maxS,'var(--axis)',spend(c.paid.spend))}</div><div class="opt">${bar(c.total,maxI,c.col,outcome(c.total))}</div><div>${effBar(c)}</div><div class="r num">${REV?ratio(c.paid.mroi.mean):eff.f(val(c))}</div>`).join('');
$('mixTitle').textContent=`${OUT}の内訳`;
const mixRow=(k,b)=>`<div class="row"><span>${k}</span>${b}</div>`;
$('shares').innerHTML=mixRow(OUT,shareBar(layers,c=>c.total,outcome))+mixRow('有料メディア',shareBar(paid,c=>c.total,outcome))+mixRow('費用',shareBar(paid,c=>c.paid.spend,spend));
legend('shareLegend',layers);
$('baseNote').textContent=`ベースラインは ${pct(T.baseline_share.mean)}（90% 区間 ${pct(T.baseline_share.lo)} 〜 ${pct(T.baseline_share.hi)}）。`;

// ---------- 健全性 ----------
const count=s=>D.checks.filter(c=>c.status===s).length,bad=count('fail'),warn=count('review');
$('healthTitle').textContent=!converged?'学習が収束していないため、ほかの項目は判定していない':bad?`${bad} 項目が不合格。原因を直すまで結果を使わない`:warn?`収束は良好。${warn} 項目は解釈に注意が必要`:'収束は良好で、全項目に問題なし';
$('verdict').innerHTML=`<span class="big">${bad?'修正が必要':warn?'利用可（注意点あり）':'利用可'}</span>`+['pass','review','fail'].map(s=>`<span>${st(s)} ${count(s)}</span>`).join('');
$('checks').innerHTML=D.checks.map(c=>`<div class="ck">${st(c.status)}<b>${c.name}</b><span class="f">${esc(c.finding)}</span><span class="m">${esc(c.value)}</span></div>`).join('');
const G=D.diagnostics,groups=new Map;
G.parameters.filter(p=>ok(p.r_hat)).forEach(p=>{const k=p.name.split('[')[0];groups.set(k,[...groups.get(k)||[],p])});
chart($('rhat'),w=>{const h=groups.size*26+30,l=86,top=Math.max(1.25,...G.parameters.map(p=>p.r_hat||0))*1.01,lo=Math.min(.99,...G.parameters.map(p=>p.r_hat||1)),X=v=>l+(v-lo)/(top-lo)*(w-l-12);
 let s=ticks(1,top,5).map(t=>`<line x1="${X(t)}" x2="${X(t)}" y1="0" y2="${h-22}" stroke="var(--grid)"/><text x="${X(t)}" y="${h-6}" text-anchor="middle">${tick(t)}</text>`).join('')+`<line x1="${X(1.2)}" x2="${X(1.2)}" y1="0" y2="${h-22}" stroke="var(--bad)" stroke-dasharray="4 3"/>`;
 [...groups].forEach(([k,ps],i)=>{const y=i*26+14;s+=`<text x="0" y="${y+4}" class="lbl">${esc(k)}</text>`+ps.map((p,j)=>`<circle cx="${X(p.r_hat)}" cy="${y+(j%3-1)*4}" r="4.5" fill="var(--${p.r_hat>=1.2?'bad':'ink2'})" stroke="var(--surface)" stroke-width="1.5" data-tip="${esc(p.name)}\nR-hat ${fix(p.r_hat,3)}"/>`).join('')});
 return svg(w,h,s)});
tiles('mcmc',[['チェーン × draw',`${G.n_chains} × ${fix(G.n_draws,0)}`],['最大 R-hat',ok(G.max_r_hat)?fix(G.max_r_hat,3):'—'],['最小の有効サンプル数',ok(G.min_ess)?fix(G.min_ess,0):'—'],['発散',`${fix(G.divergences,0)} 回`]]);

// ---------- 適合 ----------
const F=(scope,set)=>D.fit.find(f=>f.scope===scope&&f.set===set),nat=F('national','all'),test=F('national','test');
$('fitTitle').textContent=test?`学習に使っていない期間の wMAPE は ${pct(test.wmape)}（学習期間は ${pct(F('national','train').wmape)}）`:`予測と実績のずれは、平均で実績の ${pct(nat.wmape)}（wMAPE）。R² は ${fix(nat.r2,2)}`;
const SETS={all:'全体',train:'学習',test:'検証'},SCOPE={national:'全国',geo:'地域別'},multi=D.fit.some(f=>f.scope==='geo');
table('fitTable',[multi||test?'対象':'','R²','MAPE','wMAPE'],D.fit.map(f=>[[multi?SCOPE[f.scope]:'',test?SETS[f.set]:multi?'':'全期間'].filter(Boolean).join('・'),fix(f.r2,3),pct(f.mape),pct(f.wmape)]));
const W=D.weekly,idx=D.times.map((_,i)=>i),exp=W.expected;
const timeChart=(el,lo,hi,body,tip)=>chart(el,w=>{const h=Math.max(250,Math.min(340,w*.38)),p={l:50,r:8,t:24,b:26},x=i=>p.l+i/(n-1||1)*(w-p.l-p.r),Y=v=>p.t+(hi-v)/(hi-lo)*(h-p.t-p.b),step=Math.max(1,Math.ceil(n/Math.max(2,Math.floor((w-p.l)/90))));
 let s=body(x,Y,h,p,w)+yAxis(w,p,Y,lo,hi,OUTU);
 for(let i=0;i<n;i+=step)s+=`<text x="${x(i)}" y="${h-6}" text-anchor="${i?i>n-step/2?'end':'middle':'start'}">${esc(dated?D.times[i].slice(0,7):D.times[i])}</text>`;
 return{svg:svg(w,h,s),x,n,p,h,tip}});
const lows=[...W.baseline,...exp.map(e=>e.lo),...W.actual],highs=[...W.actual,...exp.map(e=>e.hi),...W.baseline];
timeChart($('fitChart'),Math.min(0,...lows),Math.max(...highs)*1.04,(x,Y,h,p)=>{const half=(x(1)-x(0))/2||0;
 return W.holdout.map((o,i)=>o?`<rect x="${x(i)-half}" y="${p.t}" width="${half*2+.5}" height="${h-p.t-p.b}" fill="var(--zone)"/>`:'').join('')+`<path d="${band(idx,exp.map(e=>e.lo),exp.map(e=>e.hi),x,Y)}" fill="var(--s1)" opacity=".18"/><path d="${line(idx,W.baseline,x,Y)}" fill="none" stroke="var(--ink2)" stroke-width="1.5" stroke-dasharray="5 4"/><path d="${line(idx,exp.map(e=>e.mean),x,Y)}" fill="none" stroke="var(--s1)" stroke-width="2"/><path d="${line(idx,W.actual,x,Y)}" fill="none" stroke="var(--ink)" stroke-width="1.5"/>`},
 i=>`${D.times[i]}${W.holdout[i]?'（検証期間）':''}\n実績 ${outcome(W.actual[i])}\n予測 ${outcome(exp[i].mean)}\n90% 区間 ${outcome(exp[i].lo)} 〜 ${outcome(exp[i].hi)}\nベースライン ${outcome(W.baseline[i])}`);
$('fitLegend').innerHTML=`<span><i class="ln" style="background:var(--ink)"></i>実績</span><span><i class="ln" style="background:var(--s1)"></i>予測</span><span><i style="background:var(--s1);opacity:.25"></i>90% 信用区間</span><span><i class="ln" style="background:repeating-linear-gradient(90deg,var(--ink2) 0 4px,transparent 4px 7px)"></i>ベースライン</span>${W.holdout.some(Boolean)?'<span><i style="background:var(--zone)"></i>検証期間</span>':''}`;

// ---------- 貢献 ----------
$('contribTitle').textContent=!converged?`${OUT}の内訳と推移（未収束）`:byInc.length>1?`施策で貢献が最も大きいのは${byInc[0].name}（${outcome(byInc[0].total)}）、次が${byInc[1].name}（${outcome(byInc[1].total)}）`:`${byInc[0].name}の貢献は ${outcome(byInc[0].total)}`;
const pos=Array(n).fill(0),neg=Array(n).fill(0),stack=layers.map(L=>{const lo=[],hi=[];L.weekly.forEach((v,t)=>{if(v>=0){lo.push(pos[t]);hi.push(pos[t]+=v)}else{hi.push(neg[t]);lo.push(neg[t]+=v)}});return{...L,lo,hi}});
timeChart($('area'),Math.min(0,...neg),Math.max(...pos)*1.04,(x,Y)=>stack.map(L=>`<path d="${band(idx,L.lo,L.hi,x,Y)}" fill="${L.col}" stroke="var(--surface)" stroke-width=".75"/>`).join(''),
 i=>`${D.times[i]}\n`+[...layers].reverse().map(L=>`${L.name} ${outcome(L.weekly[i])}`).join('\n'));
legend('areaLegend',layers);
const incTotal=T.incremental.mean,mx=Math.max(...paid.flatMap(c=>[c.paid.spend_share,c.total/incTotal]));
$('spendShare').innerHTML=paid.map(c=>`<div class="row"><span>${dot(c)}</span><div>${bar(c.paid.spend_share,mx,'var(--axis)',pct(c.paid.spend_share))}${bar(c.total/incTotal,mx,'var(--ink)',pct(c.total/incTotal))}</div></div>`).join('');
const quarter=d=>`${d.getUTCFullYear()} Q${Math.floor(d.getUTCMonth()/3)+1}`,qs=dated?[...new Set(dates.map(quarter))].slice(-8):[];
$('rankPanel').hidden=qs.length<2;
if(qs.length>1){const ents=[baseline,...all],by=ents.map(e=>qs.map(q=>sum(e.weekly.filter((_,t)=>quarter(dates[t])===q))));
 table('rank',['',...qs.map(q=>q.slice(2))],ents.map((e,i)=>[dot(e),...qs.map((_,q)=>by[i][q]===0?'—':1+by.filter(r=>r[q]>by[i][q]).length)]))}

// ---------- ROI ----------
$('roiTitle').textContent=!converged?`チャネルごとの ${eff.n}（未収束）`:REV?`${best.name}の ROI ${ratio(val(best))} が最も高い。限界 ROI が最も高いのは${byM[0].name}（${ratio(byM[0].paid.mroi.mean)}）`:`増分 1 単位の費用が最も低いのは${best.name}（${spend(val(best))}）`;
$('roiLead').textContent=REV?'ROI は使った費用 1 単位あたりの増分売上、限界 ROI は次に追加する費用 1 単位あたりの増分売上です。追加の配分を考えるときは限界 ROI を見ます。':'KPI が売上でないため、CPIK（増分 KPI 1 単位あたりの費用、事後中央値）で比べます。低いほど効率が良い指標です。図と表の ROI は、費用 1 単位あたりの増分 KPI です。';
$('ciTitle').textContent=`${eff.n}（90% 信用区間）`;$('ciSub').textContent=REV?'点は事後平均。点線は ROI = 1':'点は事後中央値';
$('ciRows').innerHTML=byEff.map(c=>`<div class="row val"><span>${dot(c)}</span>${effBar(c)}<span class="r num">${eff.f(val(c))}</span></div>`).join('')+ciTicks(effScale);
const bubble=(el,xs,ys,xl,yl,diag)=>chart(el,w=>{const h=Math.max(240,Math.min(320,w*.85)),p={l:46,r:16,t:26,b:36},top=v=>Math.max(...v)*1.18||1,low=v=>Math.min(0,...v)*1.1,xv=paid.map(xs),yv=paid.map(ys),x0=low(xv),x1=top(xv),y0=low(yv),y1=top(yv),X=v=>p.l+(v-x0)/(x1-x0)*(w-p.l-p.r),Y=v=>p.t+(y1-v)/(y1-y0)*(h-p.t-p.b);
 let s=ticks(y0,y1).map(v=>`<line x1="${p.l}" x2="${w-p.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--grid)"/><text x="${p.l-6}" y="${Y(v)+4}" text-anchor="end">${tick(v)}</text>`).join('')+ticks(x0,x1).map(v=>`<text x="${X(v)}" y="${h-p.b+16}" text-anchor="middle">${tick(v)}</text>`).join('')+`<text x="${w-p.r}" y="${h-3}" text-anchor="end">${xl} →</text><text x="0" y="12">↑ ${yl}</text>`;
 if(diag){const m=Math.min(x1,y1);s+=`<line x1="${X(0)}" y1="${Y(0)}" x2="${X(m)}" y2="${Y(m)}" stroke="var(--axis)" stroke-dasharray="4 3"/>`}
 const radius=c=>4+Math.sqrt(c.paid.spend/maxS)*14,placed=paid.map(c=>({x:X(xs(c))-radius(c),w:radius(c)*2,y:Y(ys(c))+4,h:radius(c)+6}));let labels='';
 desc(paid,c=>c.paid.spend).forEach(c=>{const r=radius(c),cx=X(xs(c)),cy=Y(ys(c)),tw=textWidth(c.name),left=cx+r+4+tw>w,lx=left?cx-r-4-tw:cx+r+4;let ly=cy+4;
  while(placed.some(q=>Math.abs(q.y-ly)<q.h&&lx<q.x+q.w&&q.x<lx+tw))ly+=14;
  // 混み合って近くに置けない名前は省く（色とツールチップで分かる）
  s+=`<circle cx="${cx}" cy="${cy}" r="${r}" fill="${c.col}" fill-opacity=".8" stroke="var(--surface)" stroke-width="2" data-tip="${c.h}\n${xl} ${ratio(xs(c))}\n${yl} ${ratio(ys(c))}\n費用 ${spend(c.paid.spend)}"/>`;
  if(ly<=Math.min(cy+34,h-p.b)){placed.push({x:lx,y:ly,w:tw,h:14});labels+=`<text class="lbl" x="${lx}" y="${ly}">${c.h}</text>`}});
 return svg(w,h,s+labels)});
const perK=c=>c.paid.media_units>0?c.total/c.paid.media_units*1000:0;
bubble($('bubbleM'),c=>c.paid.roi.mean,c=>c.paid.mroi.mean,'ROI','限界 ROI',true);
bubble($('bubbleE'),perK,c=>c.paid.roi.mean,'効果','ROI');
const cells=[c=>spend(c.paid.spend),c=>pct(c.paid.spend_share),c=>outcome(c.total),c=>pct(c.share),...(REV?[]:[c=>eff.f(val(c)),c=>range(c.paid.cpik)]),c=>ratio(c.paid.roi.mean),c=>`${ratio(c.paid.roi.lo)} 〜 ${ratio(c.paid.roi.hi)}`,c=>ratio(c.paid.mroi.mean),c=>ratio(perK(c)),c=>amount(c.paid.media_units)];
const sumRow=['有料メディア合計',spend(T.spend),'100%',outcome(T.incremental.mean),pct(mediaShare),...(REV?[]:[spend(T.cpik.median),range(T.cpik)]),ratio(T.roi.mean),`${ratio(T.roi.lo)} 〜 ${ratio(T.roi.hi)}`,'—','—','—'];sumRow.sum=true;
const others=all.filter(c=>!c.paid);
table('metrics',['チャネル','費用','費用の割合',INC,`${OUT}に占める割合`,...(REV?[]:['CPIK','90% 区間']),'ROI','90% 区間','限界 ROI','効果（1,000 単位）','投下量'],[...paid.map(c=>[dot(c),...cells.map(f=>f(c))]),sumRow,...others.map(c=>[dot(c),'—','—',outcome(c.total),pct(c.share),...Array(cells.length-4).fill('—')])]);

// ---------- 応答曲線 ----------
const flat=c=>c.paid.mroi.mean/c.paid.roi.mean,byFlat=paid.filter(c=>c.paid.roi.mean>0).sort((a,b)=>flat(a)-flat(b));
$('curveTitle').textContent=!converged?'費用を動かしたときの増分（未収束）':byFlat.length>1?`最も飽和が進んでいるのは${byFlat[0].name}、伸びしろが最も残るのは${byFlat.at(-1).name}`:'費用を動かしたときの増分';
$('cards').innerHTML=paid.map((c,i)=>{const a=c.paid.adstock,half=a.findIndex(v=>v<.5);return`<div class="panel"><h3>${dot(c)}</h3><div class="chart" id="cv${i}"></div><div class="cvst"><span>現在の費用 <b>${spend(c.paid.spend)}</b></span><span>ROI <b>${ratio(c.paid.roi.mean)}</b></span><span>限界 ROI <b>${ratio(c.paid.mroi.mean)}</b></span></div><div class="ad" style="--c:${c.col}" data-tip="${c.h} の効果の残り方\n${a.slice(0,6).map((v,l)=>`${l} ${PER}後 ${pct(v,0)}`).join('\n')}">${a.map(v=>`<div style="height:${v*100}%"></div>`).join('')}</div><p class="note" style="margin-top:4px">${half<0?`${a.length-1} ${PER}後も半分以上が残る`:`${half} ${PER}後に半分を下回る`}</p></div>`}).join('');
paid.forEach((c,i)=>curveChart($('cv'+i),c,c.paid.curve,[{x:c.paid.spend,y:c.total,label:'現在'}]));
const hills=paid.filter(c=>c.paid.hill.length);
$('hillPanel').hidden=!hills.length;
chart($('hill'),w=>{const h=260,p={l:40,r:10,t:10,b:26},xm=D.hill_x.at(-1),X=v=>p.l+v/xm*(w-p.l-p.r),Y=v=>p.t+(1-v)*(h-p.t-p.b);
 return svg(w,h,[0,.25,.5,.75,1].map(v=>`<line x1="${p.l}" x2="${w-p.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--grid)"/><text x="${p.l-6}" y="${Y(v)+4}" text-anchor="end">${v}</text>`).join('')+ticks(0,xm,6).map(v=>`<text x="${X(v)}" y="${h-6}" text-anchor="middle">${tick(v)}</text>`).join('')+hills.map(c=>`<path d="${line(D.hill_x,c.paid.hill,X,Y)}" fill="none" stroke="${c.col}" stroke-width="2" data-tip="${c.h}\n中央値の投下量で ${pct(c.paid.hill[D.hill_x.findIndex(x=>x>=1)],0)}"/>`).join(''))});
legend('hillLegend',hills);

// ---------- 付録 ----------
const withPrior=paid.filter(c=>c.paid.prior_roi&&c.paid.prior_roi.every(ok));
$('priorPanel').hidden=!withPrior.length;
if(withPrior.length){const s=ciScale(withPrior.map(c=>c.paid.roi),withPrior.flatMap(c=>c.paid.prior_roi));
 $('prior').innerHTML=withPrior.map(c=>{const p=c.paid;return`<div class="row"><span>${dot(c)}</span>${ciBar(p.roi,s,{col:c.col,prior:p.prior_roi,tip:`${c.h}\n事前 ${p.prior_roi.map(ratio).join(' 〜 ')}\n事後 ${ratio(p.roi.lo)} 〜 ${ratio(p.roi.hi)}`})}</div>`}).join('')+ciTicks(s,'row')}
$('spec').innerHTML=`<tbody>${D.spec.map(([k,v])=>`<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`).join('')}</tbody>`;
table('params',['パラメータ','事後平均','5%','95%','R-hat','有効サンプル数'],G.parameters.map(p=>[`<code>${esc(p.name)}</code>`,...[p.mean,p.lo,p.hi].map(v=>ok(v)?fix(v,3):'—'),ok(p.r_hat)?p.r_hat>=1.2?`<b class="down">${fix(p.r_hat,3)}</b>`:fix(p.r_hat,3):'—',ok(p.ess)?fix(p.ess,0):'—']));
