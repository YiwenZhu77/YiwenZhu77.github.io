/* Compact source + real trace + illustrative matrix tiles beside the hardware. */
(()=>{
 const $=id=>document.getElementById(id);let D,state=null,codeInfo=null;
 const colors=['#2464a5','#7b55a1','#2464a5','#af621c','#247655','#7b55a1','#247655','#64717d'];
 const focus={
  1:['LocalRankLayout','for (uint32_t i = startTokenId_;','sendCountTensor.SetValue(expertIdx, curCnt)'],
  2:['SetLayoutStatus();'],3:['WaitLayoutStatusAndFetchCounts(gmAllRankSendCount)'],
  4:['prefixSum += curCount'],5:['AscendC::DataCopy(xInTensor[index]'],
  6:['quant::ComputeMaxExp'],7:['AscendC::DataCopy(dstWinGMTensor'],8:['AscendC::PipeBarrier<PIPE_MTE3>();'],
  9:['WaitGroupTokenNumReady(groupTokenNumStateTensor'],10:['copyGmToL1A(tensorL1A'],
  11:['copyL1ToL0A(tensorL0A'],12:['tileMmad(tensorL0C'],13:['copyL0CToDst(tensorC'],
  14:['CheckSyncFlag(reinterpret_cast<__gm__ int32_t*>(statusDataSpaceGm + IPCStateOffset::DispatchgGmm1::SOFT_SYNC_OFFSET)'],
  15:['AscendC::DataCopy(localCLeftXType'],16:['AscendC::Mul(localSwiglu, localSilu'],
  17:['AscendC::DataCopy(tensorX2, fp8TokenLocalTensor'],18:['Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();'],
  19:['blockMmad(tensorBlockA, tensorBlockB'],20:['copyL1ToL0A(tensorL0A'],21:['blockMmad(tensorBlockA, tensorBlockB'],
  22:['CheckSyncFlag('],23:['while ((sumOfFlag < minTarget)'],24:['LocalShmemCopy()'],
  25:['expertScales'],26:['DataCopy']};
 function findSource(s,index){
  if(!s)return null;const ref=s.source.match(/([\w.]+\.(?:h|cpp)):(\d+)/);if(!ref)return null;
  const file=D.sources[ref[1]];if(!file)return null;let line=+ref[2];
  const anchors=focus[index]||[];
  // Search near the cited location first; avoid silently choosing a shared or
  // unrelated overload earlier in the same file.
  for(const anchor of anchors.slice().reverse()){
   let candidates=file.lines.map((t,i)=>t.includes(anchor)?i+1:0).filter(Boolean);
   if(candidates.length)line=candidates.reduce((a,b)=>Math.abs(a-(+ref[2]))<Math.abs(b-(+ref[2]))?a:b);
  }
  const start=Math.max(1,line-1),end=Math.min(file.lines.length,line+3);
  return{file:file.path,line,start,end,lines:file.lines.slice(start-1,end),full:file.lines};
 }
 function drawCode(){
  const pre=$('compact-code'),source=$('compact-source'),link=$('compact-full-source');
  const previous=codeInfo;
  const info=codeInfo=findSource(state?.step,state?.index);
  if(!info){
   pre.replaceChildren();
   source.textContent='选择一步查看关键代码';
   $('source-scroll-tools').hidden=true;
   link.removeAttribute('href');
   return;
  }
  source.textContent=info.file.split('/').pop()+':'+info.line;
  source.title=info.file;
  $('source-scroll-tools').hidden=false;
  $('source-length').textContent='共 '+info.full.length+' 行';
  link.href='source.html?file='+encodeURIComponent(info.file)+'&line='+info.line+'#L'+info.line;
  if(previous?.file!==info.file){
   const fragment=document.createDocumentFragment();
   info.full.forEach((text,index)=>{
    const row=document.createElement('span');
    row.className='code-row';
    row.dataset.line=index+1;
    const number=document.createElement('span');
    number.className='code-line-no';
    number.textContent=index+1;
    const code=document.createElement('span');
    code.className='code-content';
    code.textContent=text||' ';
    row.append(number,code);
    fragment.append(row);
   });
   pre.replaceChildren(fragment);
  }else{
   pre.children[previous.line-1].classList.remove('focus-code');
   info.syntax=previous.syntax;
  }
  const active=pre.children[info.line-1];
  active.classList.add('focus-code');
  pre.scrollTop=active.offsetTop-pre.clientHeight/2+active.offsetHeight/2;
  pre.scrollLeft=0;
  if(window.codeSyntax&&!info.syntax){
   codeSyntax.load(info.file).then(data=>{
    if(codeInfo!==info)return;
    info.syntax=data;
    data.html.forEach((html,index)=>{pre.children[index].lastElementChild.innerHTML=html||' ';});
   }).catch(()=>{});
  }
 }
 const ns='http://www.w3.org/2000/svg';
 function el(tag,attrs,text){const n=document.createElementNS(ns,tag);for(const[k,v]of Object.entries(attrs||{}))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n;}
 function matrix(svg,x,y,w,h,title,rows,cols,areas){
  svg.append(el('text',{x,y:y-7,'font-size':11,fill:'#202932'},title));
  svg.append(el('rect',{x,y,width:w,height:h,fill:'#edf1f5',stroke:'#bdc8d2'}));
  for(const a of areas||[])svg.append(el('rect',{x:x+a.c0/cols*w,y:y+a.r0/rows*h,width:(a.c1-a.c0)/cols*w,height:(a.r1-a.r0)/rows*h,fill:a.color||'#3e78b0',opacity:.78}));
  for(let i=1;i<Math.min(rows,4);i++)svg.append(el('path',{d:`M${x} ${y+h*i/Math.min(rows,4)} H${x+w}`,stroke:'#b5c3d0','stroke-width':.5}));
  for(let i=1;i<Math.min(8,cols)&&!(areas?.length>1);i++)svg.append(el('path',{d:`M${x+w*i/Math.min(8,cols)} ${y} V${y+h}`,stroke:'#b5c3d0','stroke-width':.5}));
  svg.append(el('text',{x:x+w/2,y:y+h+16,'font-size':11,fill:'#536271','text-anchor':'middle'},`${rows} × ${cols}`));
 }
 function tile(){
  const s=state?.step;const root=$('compact-tile'),w=Math.max(285,root.clientWidth),svg=el('svg',{viewBox:`0 0 ${w} 118`,width:'100%',height:118,role:'img','aria-label':'当前矩阵与tile范围，深色为本步示例处理块'});let note='';
  const group=s?.group||'GMM1';
  if(state?.index===18){
   matrix(svg,12,25,w-24,59,'本卡 Workspace：gmX2（本例2个专家）',8,512,[{r0:0,r1:8,c0:0,c1:512}]);note='本卡的结果全部写好，才能开始第二次矩阵乘。';
  }else if(s?.gate==='S3'){
   matrix(svg,12,25,w-24,59,'当前专家收到的 X：行=token，列=h',4,512,[{r0:0,r1:4,c0:0,c1:512}]);note='这个专家要收的 4 行都到了，就可以开始计算。';
  }else if(group==='Layout' && state.index>1){
   const i=state.index;
   if(i===2){
    matrix(svg,12,25,w-24,59,'本卡发送数：每列一个专家',1,4,[{r0:0,r1:1,c0:0,c1:4}]);
    note='先发一句“数好了”，对方下一步来读这张表。';
   }else{
    matrix(svg,12,25,w-24,59,'计数表：每行一个来源 rank，每列一个专家',2,4,[{r0:0,r1:i===3?1:2,c0:0,c1:4}]);
    note=i===3?'深色的一行，记录一张卡要给各专家发几个 token。':'把数量依次加起来，就知道下一批从哪一行开始放。';
   }
  }else if(group==='Layout'){
   matrix(svg,12,25,w-24,59,'expert_ids：行=token，列=topK',4,2,[{r0:0,r1:1,c0:0,c1:1}]);note='表里每个数都是专家编号。数到几，就给几号专家加 1。';
  }else if(group==='Dispatch'){
   const a=(w-50)/2;matrix(svg,8,25,a,59,'源 x：行=token，列=h',4,512,[{r0:0,r1:1,c0:0,c1:512}]);
   svg.append(el('text',{x:w/2,y:59,'font-size':17,'text-anchor':'middle',fill:'#536271'},'→'));
   matrix(svg,w-a-8,25,a,59,'本次一行 / 量化后数据',1,512,[{r0:0,r1:1,c0:0,c1:512}]);note='发给一个专家时，要把这个 token 的 512 个特征一起发过去。';
  }else if(group==='Combine'){
   const a=(w-50)/2;matrix(svg,8,25,a,59,'一个token的专家结果',2,512,[{r0:0,r1:2,c0:0,c1:512}]);svg.append(el('text',{x:w/2,y:59,'font-size':17,'text-anchor':'middle',fill:'#536271'},'→'));matrix(svg,w-a-8,25,a,59,'该token最终输出',1,512,[{r0:0,r1:1,c0:0,c1:512}]);note='两个专家各给一行答案，按权重合成一行。';
  }else{
   const map=window.tilingMap.describe(state?.index,D.tileConfig);
   if(map){
    const areas=(bands,m)=>bands.map(({range:[c0,c1],color})=>({r0:0,r1:m,c0,c1,color}));
    const areasK=map.kChunks.map(([c0,c1],i)=>({r0:0,r1:map.m,c0,c1,color:i%2?'#e2edf1':'#92b6c8'}));
    if(map.swi){
     matrix(svg,5,26,w*.55-9,46,'GMM1 · gate | up',map.m,map.n,areas(map.output,map.m));
     matrix(svg,w*.55+5,26,w*.45-10,46,'激活结果 x2',map.m,512,areas(map.activation,map.m));
     note='同色 gate / up 列成对处理，输出到 x2 的对应列。';
    }else{
     matrix(svg,5,26,w*.42-9,46,'输入 A · K 分段',map.m,map.k,areasK);
     matrix(svg,w*.42+5,26,w*.58-10,46,'输出 C · 两核分列',map.m,map.n,areas(map.output,map.m));
     const slices=map.kChunks.map(window.tilingMap.slice).join(' → ');
     const width=map.kChunks[0][1];
     note=`每个颜色对应一个 AIC。两核沿 K 累加各自的输出列。 ${map.level} 每段 A 块为 4×${width}（K ${slices}）。`;
    }
    map.groups.forEach((task,index)=>{
     const cols=map.swi?[task.left]:task.cols;
     const x=5+index*w/2;
     svg.append(el('rect',{x,y:100,width:9,height:9,rx:1,fill:task.color}));
     svg.append(el('text',{x:x+13,y:108,'font-size':10,fill:'#405565'},'AIC '+task.core+'：'+cols.map(window.tilingMap.slice).join(' + ')));
    });
   }else{
    matrix(svg,10,26,w-20,48,'本卡专家结果示意',4,1024,[]);
    note='选择计算步骤查看各核负责的列和核内 K 分段。';
   }
  }
  root.replaceChildren(svg);$('compact-tile-note').textContent=note+'';
 }
 function phaseFor(s){if(!s)return null;if(s.group==='Dispatch')return s.title.includes('Vector')?'Quant':'Dispatch';if(s.gate==='S3')return 'Recv';if(s.group==='SwiGLU')return 'SwiGLU';if(s.group==='GMM2'||s.group==='Combine')return 'GMM2/Combine';return s.group;}
 function trace(){
  if(!D)return;const c=$('compact-trace'),w=c.clientWidth,h=c.clientHeight||140,dpr=devicePixelRatio||1;c.width=w*dpr;c.height=h*dpr;const ctx=c.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
  const lanes=new Map();
  D.tracks.forEach((_,id)=>lanes.set(id,lanes.size));
  if(!lanes.size)return;
  const phase=phaseFor(state?.step),selected=D.phases.indexOf(phase);
  const left=85,right=w-15,top=8,row=(h-30)/lanes.size;
  let lo=Infinity,hi=-Infinity;
  for(const [id,start,duration] of D.events){
   if(lanes.has(id)){lo=Math.min(lo,start);hi=Math.max(hi,start+duration);}
  }
  ctx.font='11px Arial';ctx.textAlign='left';
  for(const [id,lane] of lanes){
   ctx.fillStyle='#536271';ctx.fillText(D.tracks[id].replace(/CHIP(\d+)\.KERNEL\d+\.CORE0\./,'卡$1 / '),3,top+lane*row+row*.7);
   ctx.fillStyle='#f2f5f8';ctx.fillRect(left,top+lane*row,right-left,row-3);
  }
  for(const [id,start,duration,phaseId] of D.events){
   if(!lanes.has(id))continue;
   const active=selected<0||phaseId===selected;
   ctx.globalAlpha=active?.75:.08;ctx.fillStyle=active?colors[phaseId]:'#536271';
   const scale=(right-left)/(hi-lo);
   ctx.fillRect(left+(start-lo)*scale,top+lanes.get(id)*row,Math.max(.65,duration*scale),row-3);
  }
  ctx.globalAlpha=1;ctx.fillStyle='#536271';ctx.fillText(lo.toFixed(3),left,h-3);
  ctx.textAlign='right';ctx.fillText(hi.toFixed(3)+' μs（PV）',right,h-3);
  $('compact-trace-label').textContent=`PV 仿真 · 两卡各采集核组 0 · 深色标出${phase||'全部环节'}的指令`;

 }
 function update(){
  if(!state||!D)return;const s=state.step;
  drawCode();tile();trace();
 }
 function hideTip(){$('hardware-code-tip').hidden=true;}
 function tip(event){
  const target=event.target.closest?.('.node-current,.edge-current,.gate-current');if(!target||!codeInfo){hideTip();return;}
  const t=$('hardware-code-tip');t.replaceChildren();const name=document.createElement('strong');name.textContent=codeInfo.file.split('/').pop()+':'+codeInfo.line;const pre=document.createElement('pre');codeInfo.lines.forEach((text,i)=>{const row=document.createElement('span');row.style.display='block';const n=codeInfo.start+i;row.append(document.createTextNode(n+'  '));const code=document.createElement('span');if(codeInfo.syntax)code.innerHTML=codeInfo.syntax.html[n-1]||' ';else code.textContent=text;row.append(code);pre.append(row);});t.append(name,pre);t.hidden=false;
  t.style.left=Math.max(8,Math.min(innerWidth-Math.min(360,innerWidth-16)-8,event.clientX+14))+'px';t.style.top=Math.min(innerHeight-t.offsetHeight-10,Math.max(8,event.clientY+12))+'px';
 }
 const controls=$('hardware-controls'),figure=$('hardware-animation').closest('figure');
 const panel=document.createElement('aside');panel.id='hardware-context';panel.innerHTML='<div class="compact-unit"><h3>本步矩形 / tile</h3><div id="compact-tile"></div><p id="compact-tile-note"></p></div><div class="compact-unit"><h3>关键代码 <a id="compact-full-source" target="_blank">完整文件 ↗</a></h3><div id="compact-source"></div><div id="source-scroll-tools" hidden><span id="source-length"></span><button type="button" data-scroll="first">首行</button><button type="button" data-scroll="active">当前步骤</button><button type="button" data-scroll="last">末行</button></div><pre id="compact-code" tabindex="0" aria-label="完整源码，可滚动"></pre></div>';
 const main=document.createElement('div');main.id='hardware-main';figure.before(main);main.append(figure,panel);
 const codePane=$('compact-code');
 $('source-scroll-tools').addEventListener('click',event=>{
  const target=event.target.closest('button')?.dataset.scroll;
  if(!target||!codeInfo)return;
  const row=codePane.children[codeInfo.line-1];
  if(target==='first')codePane.scrollTop=0;
  if(target==='last')codePane.scrollTop=codePane.scrollHeight;
  if(target==='active')codePane.scrollTop=row.offsetTop-codePane.clientHeight/2+row.offsetHeight/2;
  codePane.focus({preventScroll:true});
 });
 codePane.addEventListener('keydown',event=>{
  if(['ArrowLeft','ArrowRight'].includes(event.key))event.stopPropagation();
 });
 const strip=document.createElement('div');strip.id='hardware-trace-strip';strip.innerHTML='<div class="compact-trace-header"><span id="compact-trace-label">加载真实PV trace…</span><a href="index.html#timeline" target="_blank">完整 trace / Perfetto ↗</a></div><canvas id="compact-trace" aria-label="卡 0 和卡 1 各自核组 0 的 AIC、AIV0 和 AIV1 六条 PV 轨道"></canvas>';
 main.after(strip);const tooltip=document.createElement('div');tooltip.id='hardware-code-tip';tooltip.hidden=true;tooltip.setAttribute('role','tooltip');document.body.append(tooltip);
 figure.addEventListener('pointermove',tip);figure.addEventListener('pointerleave',hideTip);
 window.addEventListener('hardware-teaching-step',event=>{state=event.detail;hideTip();update();});
 fetch('hardware-context.json').then(r=>{if(!r.ok)throw Error('上下文数据读取失败');return r.json();}).then(data=>{D=data;state=window.hardwareTeachingState||state;window.dispatchEvent(new CustomEvent('hardware-teaching-data',{detail:{tileConfig:D.tileConfig}}));update();new ResizeObserver(tile).observe(panel);new ResizeObserver(trace).observe($('compact-trace'));}).catch(e=>{$('compact-source').textContent=e.message;});
})();
