const chs=D.channels,P=D.planned,O=D.optimized;
chs.forEach(c=>c.name=c.channel);paint(chs);
const inc=a=>a.incremental_outcome.mean;
// 予算の刻みより小さい差は、変化なしとみなす
const moved=c=>Math.abs(c.optimized.spend-c.planned.spend)>P.spend*1e-4;
chs.forEach(c=>{const m=moved(c);c.dS=m?c.optimized.spend-c.planned.spend:0;c.dI=m?inc(c.optimized)-inc(c.planned):0});
const ups=desc(chs.filter(c=>moved(c)&&c.dS>0),c=>c.dS),downs=desc(chs.filter(c=>moved(c)&&c.dS<0),c=>-c.dS);
const gain=O.incremental_outcome-P.incremental_outcome,rel=gain/P.incremental_outcome,fixed=!ok(D.target_roi)&&!ok(D.target_mroi);
// 総額を固定しても、探索の刻みのぶんだけ合計はずれる
const flatTotal=Math.abs(O.spend-P.spend)<=P.spend*.005;
const change=c=>signed(moved(c)?c.dS/c.planned.spend:0,v=>pct(v,0));
const tone=v=>v>0?'up':v<0?'down':'';

meta(`${D.start_date} 〜 ${D.end_date}・${chs.length} チャネル`);
// 最適化が出す注意（英語）のうち、決まった文を日本語にする
const JA=[[/potentially non-concave response curves/,()=>'応答曲線が S 字になる可能性があるため、この配分が最善とは限りません（slope_m が 1 を超えるサンプルがあります）。'],[/non-monotonic response curves for channels: \[(.*?)\]/,m=>`費用を増やすと成果が減る応答曲線があるため、この配分が最善とは限りません（${m[1].replace(/'/g,'')}）。`],[/^Target ROI constraint was not met.*target ROI is ([\d.]+), but the actual ROI is ([\d.]+?)\.?$/,m=>`目標の ROI ${m[1]} に届きませんでした（結果は ${ratio(+m[2])}）。`],[/^Target marginal ROI constraint was not met.*target marginal ROI is ([\d.]+),/,m=>`目標の限界 ROI ${m[1]} に届かないチャネルがあります。`],[/^mROI is very small/,()=>'限界 ROI がとても小さいチャネルがあり、配分の精度が落ちている可能性があります。']];
const ja=w=>{for(const[r,f]of JA){const m=w.match(r);if(m)return f(m)}return w};
if(D.warnings.length)$('alert').innerHTML=`<div class="alert" style="--c:var(--warn)">${st('review')}<ul>${D.warnings.map(w=>`<li>${esc(ja(w))}</li>`).join('')}</ul></div>`;
const move=[downs.length&&`${names(downs.slice(0,2))}を減らし`,ups.length&&`${names(ups.slice(0,2))}を増やす`].filter(Boolean).join('、').replace(/減らし$/,'減らす');
$('finding').textContent=!move?'今の配分から動かしても、増分はほとんど変わらない。':`${move}と、${fixed?'予算の総額を変えずに':`費用は ${signed(O.spend-P.spend,spend)}、`}${INC}は ${signed(gain,outcome)}（${signed(rel,pct)}）になる見込み。`;
const room=chs.map(c=>[1-c.spend_lower/c.planned.spend,c.spend_upper/c.planned.spend-1]).filter(r=>r.every(ok)),same=room.length&&room.every(r=>Math.abs(r[0]-room[0][0])<.005&&Math.abs(r[1]-room[0][1])<.005);
$('lead').textContent=(fixed?'予算の総額を固定し、':`予算の総額も動かし、${ok(D.target_roi)?`全体の ROI ${D.target_roi} 以上`:`各チャネルの限界 ROI ${D.target_mroi} 以上`}を条件に、`)+(same?`各チャネルの費用を最適化前の −${pct(room[0][0],0)} 〜 +${pct(room[0][1],0)} の範囲で動かした結果です。`:'チャネルごとに決めた範囲で費用を動かした結果です。');
const pair=(k,a,b,d,v)=>`<div class="tile"><div class="l">${k}</div><div class="pair"><span class="before num">${a}</span><span>→</span><span class="v num">${b}</span></div><div class="d ${tone(v)}">${d}</div></div>`;
$('tiles').innerHTML=pair('費用',spend(P.spend),spend(O.spend),flatTotal?'据え置き（刻みによる端数を除く）':signed(O.spend-P.spend,spend),0)+pair(INC,outcome(P.incremental_outcome),outcome(O.incremental_outcome),`${signed(gain,outcome)}（${signed(rel,pct)}）`,gain)+pair('ROI',ratio(P.roi),ratio(O.roi),signed(O.roi-P.roi,ratio),O.roi-P.roi)+(REV?'':pair('CPIK',spend(P.spend/P.incremental_outcome),spend(O.spend/O.incremental_outcome),'増分 KPI 1 単位あたりの費用',0));
const deltas=(id,k,f)=>{const m=Math.max(...chs.map(c=>Math.abs(c[k])))||1;$(id).innerHTML=chs.map(c=>{const v=c[k];return`<div class="row val"><span>${dot(c)}</span><div class="dv" data-tip="${c.h}\n${signed(v,f)}"><div style="${v>=0?'left:50%;border-radius:0 4px 4px 0;background:var(--up)':'right:50%;border-radius:4px 0 0 4px;background:var(--down)'};width:${Math.abs(v)/m*50}%"></div></div><span class="r ${tone(v)}">${signed(v,f)}</span></div>`}).join('')};
deltas('spendDelta','dS',spend);deltas('outDelta','dI',outcome);
$('outTitle').textContent=`${INC}の変化`;

// ---------- 配分 ----------
const atLimit=chs.filter(c=>moved(c)&&(Math.abs(c.optimized.spend-c.spend_upper)<=P.spend*1e-4||Math.abs(c.optimized.spend-c.spend_lower)<=P.spend*1e-4));
$('allocTitle').textContent=atLimit.length?`${names(atLimit.slice(0,3))}${atLimit.length>3?`など ${atLimit.length} チャネル`:''}は範囲の端まで動いた。範囲を広げると結果が変わる余地がある`:'どのチャネルも、動かしてよい範囲の内側に収まった';
$('shares').innerHTML=[['最適化前','planned'],['最適化後','optimized']].map(([k,s])=>`<div class="row"><span>${k}</span>${shareBar(chs,c=>c[s].spend,spend)}</div>`).join('');
legend('shareLegend',chs);
const two=(c,f)=>`${f(c.planned)} → <b>${f(c.optimized)}</b>`;
const foot=['合計',`${spend(P.spend)} → ${spend(O.spend)}`,signed(flatTotal?0:O.spend/P.spend-1,v=>pct(v,0)),'—','100%',`${outcome(P.incremental_outcome)} → ${outcome(O.incremental_outcome)}`,'—',`${ratio(P.roi)} → ${ratio(O.roi)}`,'—'];foot.sum=true;
table('table',['チャネル','費用','変化','範囲','割合',INC,'最適化後の 90% 区間','ROI','限界 ROI'],[...chs.map(c=>[dot(c),two(c,a=>spend(a.spend)),`<span class="${moved(c)?tone(c.dS):''}">${change(c)}</span>`,`${spend(c.spend_lower)} 〜 ${spend(c.spend_upper)}`,two(c,a=>pct(a.share)),two(c,a=>outcome(inc(a))),`${outcome(c.optimized.incremental_outcome.ci_lower)} 〜 ${outcome(c.optimized.incremental_outcome.ci_upper)}`,two(c,a=>ratio(a.roi)),two(c,a=>ratio(a.mroi))]),foot]);

// ---------- 応答曲線 ----------
const drawn=chs.filter(c=>c.curve.spend.length),top=desc(chs.filter(c=>ok(c.optimized.mroi)),c=>c.optimized.mroi)[0];
$('curves').hidden=!drawn.length;
const even=top&&chs.every(c=>!ok(c.optimized.mroi)||c.optimized.mroi>top.optimized.mroi*.98);
if(top)$('curveTitle').textContent=even&&chs.length>1?`最適化後の限界 ROI は、どのチャネルもほぼ同じ（${ratio(top.optimized.mroi)}）`:`最適化後に限界 ROI が最も高いのは${top.name}（${ratio(top.optimized.mroi)}）`;
$('cards').innerHTML=drawn.map((c,i)=>`<div class="panel"><h3>${dot(c)}</h3><div class="chart" id="cv${i}"></div><div class="cvst"><span>費用 ${two(c,a=>spend(a.spend))}</span><span class="${moved(c)?tone(c.dS):''}">${change(c)}</span><span>限界 ROI ${two(c,a=>ratio(a.mroi))}</span></div></div>`).join('');
drawn.forEach((c,i)=>curveChart($('cv'+i),c,c.curve,[{x:c.planned.spend,y:inc(c.planned),label:'最適化前'},{x:c.optimized.spend,y:inc(c.optimized),label:'最適化後',fill:true}],[c.spend_lower,c.spend_upper]));
