/* Educational spatial views; no reconstructed runtime addresses or flag values. */
function diagramElement(tag,attributes={},text=''){
 const e=document.createElementNS('http://www.w3.org/2000/svg',tag);
 for(const[k,v]of Object.entries(attributes))e.setAttribute(k,v);
 if(text)e.textContent=text;return e;
}
function renderProcessDiagram(){
 const root=$('process-diagram');if(!root)return;
 const v=routeVars(),s=D.steps[step],w=Math.max(320,root.clientWidth),narrow=w<700,h=narrow?950:650;
 const svg=diagramElement('svg',{viewBox:`0 0 ${w} ${h}`,width:'100%',height:h,role:'img','aria-label':'当前token路由的跨卡数据流与同步依赖'});
 const defs=diagramElement('defs');const marker=diagramElement('marker',{id:'diagram-arrow',viewBox:'0 0 10 10',refX:9,refY:5,markerWidth:6,markerHeight:6,orient:'auto-start-reverse'});marker.append(diagramElement('path',{d:'M 0 0 L 10 5 L 0 10 z',fill:'var(--muted)'}));defs.append(marker);svg.append(defs);
 const nodes={};
 function label(x,y,text,anchor='start',size=13){svg.append(diagramElement('text',{x,y,'text-anchor':anchor,fill:'var(--fg)','font-size':size},text));}
 function box(id,x,y,bw,title,detail,active){
  const g=diagramElement('g');g.append(diagramElement('rect',{x,y,width:bw,height:64,rx:3,fill:active?'color-mix(in srgb,var(--blue) 10%,var(--bg))':'var(--panel)',stroke:active?'var(--blue)':'var(--line)','stroke-width':active?2:1}));
  g.append(diagramElement('text',{x:x+12,y:y+25,fill:'var(--fg)','font-size':14,'font-weight':500},title));g.append(diagramElement('text',{x:x+12,y:y+47,fill:'var(--muted)','font-size':12},detail));svg.append(g);nodes[id]={x,y,w:bw,h:64};
 }
 function arrow(a,b,text,side=false,dashed=false){const A=nodes[a],B=nodes[b];let sx,sy,tx,ty,path;
  if(side){sx=A.x+A.w;sy=A.y+32;tx=B.x;ty=B.y+32;path=`M${sx} ${sy} L${tx} ${ty}`;}
  else{sx=A.x+A.w/2;sy=A.y+A.h;tx=B.x+B.w/2;ty=B.y;path=`M${sx} ${sy} L${tx} ${ty}`;}
  svg.append(diagramElement('path',{d:path,fill:'none',stroke:'var(--muted)','stroke-width':1.3,'stroke-dasharray':dashed?'5 4':'none','marker-end':'url(#diagram-arrow)'}));
  label((sx+tx)/2+4,(sy+ty)/2-5,text,side?'middle':'start',12);
 }
 const bw=narrow?w-36:(w-130)/2,left=18,right=narrow?18:w-bw-18;
 label(left,22,`来源 rank ${rank} · token ${token}`, 'start',15);
 if(!narrow)label(right,22,`目标 rank ${v.destRank} · 专家 E${v.dst}`, 'start',15);
 box('x',left,40,bw,'GM：x / expert_ids / expert_scales',`x[t] = [${rank+1}, 0, …, 0]；topK = 2`,s.active.includes('host'));
 box('send',left,160,bw,`源 rank ${rank}：发送 AIV`,'本核 UB：BF16 输入 → FP8 数据 + MX scale',s.active.includes('send'));
 if(narrow){
  box('comm',18,290,bw,`目标 rank ${v.destRank}：通信区 gmX1`,'数据、scale、flag 各在独立连续区域',s.active.includes('mem'));
  box('ready',18,420,bw,`目标 rank ${v.destRank}：接收 AIV`,'groupTokenNumStateTensor：当前专家就绪',s.group==='Recv');
  box('mm1',18,550,bw,`目标 rank ${v.destRank}：AIC GMM1`,'直接消费 gmX1；正常 GM→片上搬运仍有',s.group==='GMM1');
  box('swi',18,660,bw,`目标 rank ${v.destRank}：AIV SwiGLU / Quant`,'发送/接收角色 AIV 都参与后续 epilogue',s.group==='SwiGLU');
  box('mm2',18,770,bw,`目标 rank ${v.destRank}：AIC GMM2`,'阶段交接保证 gmX2 / scale 写完再读取',s.group==='阶段交接'||s.group==='GMM2/Combine');
  box('back',18,880,bw,`回到来源 rank ${rank}：Combine`,`两条专家结果按0.5 / 0.5合并，输出 ${v.out}`,s.active.includes('back'));
 }else{
  box('comm',right,160,bw,`目标 rank ${v.destRank}：GM 通信区`,'先写 token 与 scale，完成后才发布 flag',s.active.includes('mem'));
  box('ready',right,280,bw,`目标 rank ${v.destRank}：接收 AIV`,'上报“接收核完成”，并累计 token 数量',s.group==='Recv');
  box('mm1',right,400,bw,`目标 rank ${v.destRank}：AIC GMM1`,'等待 groupTokenNumStateTensor 达到 expected',s.group==='GMM1');
  box('swi',left,400,bw,`目标 rank ${v.destRank}：AIV SwiGLU / Quant`,'GMM1 tile 完成后消费，写本卡 Workspace',s.group==='SwiGLU');
  box('mm2',right,530,bw,`目标 rank ${v.destRank}：AIC GMM2`,'AIV 完成 x2 写入后，跨核通知 AIC',s.group==='阶段交接'||s.group==='GMM2/Combine');
  box('back',left,530,bw,`回源 rank ${rank}：Combine`,`按专家权重合并；本例 output[t] = ${v.out}`,s.active.includes('back'));
 }
 arrow('x','send','MTE2：读输入');
 if(narrow){arrow('send','comm',v.destRank===rank?'同卡通信区写入':'跨卡写入');arrow('comm','ready','检查 ready flags');arrow('ready','mm1','C/V：专家就绪',false,true);arrow('mm1','swi','GMM1 输出');arrow('swi','mm2','gmX2 / scale + 阶段交接',false,true);arrow('mm2','back','回传专家结果');}
 else{
  arrow('send','comm',v.destRank===rank?'同卡写':'跨卡写',true);
  arrow('comm','ready','检查 ready flags');arrow('ready','mm1','C/V：专家就绪',false,true);
  const A=nodes.mm1,B=nodes.swi;svg.append(diagramElement('path',{d:`M${A.x} ${A.y+32} L${B.x+B.w} ${B.y+32}`,fill:'none',stroke:'var(--muted)','stroke-width':1.3,'marker-end':'url(#diagram-arrow)'}));label(w/2,A.y+23,'完成 tile','middle',12);
  arrow('mm1','mm2','第二阶段');
  const C=nodes.swi,E=nodes.mm2;svg.append(diagramElement('path',{d:`M${C.x+C.w/2} ${C.y+64} L${C.x+C.w/2} 493 L${E.x+E.w/2} 493 L${E.x+E.w/2} ${E.y}`,fill:'none',stroke:'var(--orange)','stroke-width':1.3,'stroke-dasharray':'5 4','marker-end':'url(#diagram-arrow)'}));label(w/2,488,'gmX2 / scale 写完 → 阶段交接','middle',12);
  const F=nodes.mm2,G=nodes.back;svg.append(diagramElement('path',{d:`M${F.x} ${F.y+32} L${G.x+G.w} ${G.y+32}`,fill:'none',stroke:'var(--muted)','stroke-width':1.3,'marker-end':'url(#diagram-arrow)'}));label(w/2,F.y+23,'回传结果','middle',12);
 }
 root.replaceChildren(svg);
 $('process-caption').textContent=`图是当前路由的依赖关系，不是串行执行时序。${v.destRank===rank?'本条路由目标和来源相同，走同卡地址；另一条路由可能跨卡。':'本条路由跨卡；各卡都运行同一份内核，分别按 rank 和核号分工。'} 虚线表示就绪/阶段交接，不代表搬运特征数据。`;
}
function renderMemoryDiagram(){
 const v=routeVars(),s=D.steps[step];
 $('memory-tracking').textContent=`跟踪 rank ${rank} / t${token} → E${v.dst}（目标 rank ${v.destRank}）；选择不同 token、路由或步骤时此图同步更新。`;
 const body=$('input-matrix');body.replaceChildren();
 for(let t=0;t<4;t++){
  const row=document.createElement('div');row.className='matrix-row'+(t===token?' chosen':'');
  for(const text of [`t${t}`,String(rank+1),'0','0','…','0']){const cell=document.createElement('span');cell.textContent=text;row.append(cell);}body.append(row);
 }
 $('input-bytes').textContent=`BF16：每行512×2=1024B；本卡4行共4096B。首元素原始位型 ${rank===0?'0x3f80（1）':'0x4000（2）'}，其余为0。`;
 const rows=$('comm-rows');rows.replaceChildren();
 for(let local=0;local<2;local++)for(let src=0;src<2;src++){
  const expert=v.destRank*2+local,tokens=[];
  for(let t=0;t<4;t++){const a=(src*2+t)%4;if(a===expert||(a+2)%4===expert)tokens.push('t'+t);}
  const start=local*4+src*2;
  const row=document.createElement('div');row.className='comm-row'+(expert===v.dst&&src===rank?' chosen':'');
  for(const text of [`行 ${start}–${start+1}\nE${expert} / src${src}\n{${tokens.join(',')}}`, '2 × FP8[512]', '2 × E8M0[16]', '2 × 4B\n状态未采集']){
   const cell=document.createElement('span');cell.textContent=text;row.append(cell);
  }rows.append(row);
 }
 const candidate=v.slot*4+rank*2;
 $('comm-caption').textContent=`目标卡本例有效接收8行，每专家4行。所选 token 位于高亮的来源段，候选为行 ${candidate} 或 ${candidate+1}；段内原子分配结果未采集，不能指定实际是哪一行。这里对齐展示同一行号的三块区域，不表示它们逐行交错存放。`;
 $('comm-stage').textContent=s.name+'：'+s.memory.map(expand).join('；');
 $('ub-note').textContent='这是一个发送 AIV 自己的 UB，不是各核共用。index 在0/1之间复用，当前实际 index 未采集。名称 yInt8Tensor 沿用旧名，当前模板元素为 FP8。';
 $('workspace-note').textContent='gmX2 / gmX2Scale 在目标专家所在卡的 Workspace。前一阶段 AIV 写，后一阶段 AIC 读；与通信区 gmX1 是不同的地址区域。';
}
function renderDiagrams(){renderProcessDiagram();renderMemoryDiagram();}
