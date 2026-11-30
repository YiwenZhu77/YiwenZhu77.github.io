/* Source walkthrough for the two-card PV fixture. */
(()=>{
 const $=id=>document.getElementById(id);
 const host=document.createElement('div');
 host.id='multi-core-view';
 host.hidden=true;
 $('hardware-animation').after(host);

 const toggle=document.createElement('button');
 toggle.id='multi-core-toggle';
 document.querySelector('.hardware-buttons').append(toggle);
 const requested=new URLSearchParams(location.search).get('cores');
 let enabled=requested==='multi'||(document.documentElement.classList.contains('study-mode')&&requested!=='pipeline');
 let state=window.hardwareTeachingState,config={};

 const shape=(name,m,n)=>({name,m,n});
 const roles=(gm,aic,even,odd,exchange)=>({gm,aic,even,odd,exchange});
 const block=(place,...data)=>({place,data});
 const signal=(place,label)=>({place,label});
 function globalTensors(i,map){
  const input=shape(map.aName,map.m,map.k);
  const kBands=Array.from({length:map.k/map.k1},(_,j)=>[j*map.k1,(j+1)*map.k1]);
  const output={...shape(map.second?'GMM2 输出':'GMM1 输出 · gate | up',map.m,map.n),bands:map.output};
  const activated={...shape('gmX2',map.m,512),bands:map.activation};
  if(i===10||i===19)return block('完整输入、权重和输出分工',
   {...input,kBands,alongK:'cols'},
   {...shape(map.wName,map.k,map.n),bands:map.output,kBands,alongK:'rows'},output);
  if(i===17)return block('写回激活后的特征',activated);
  if(map.swi||i===13||i===22)return block('按照专家内的行、列存放',output);
  return block('输出分工',output);
 }
 function coreTensors(i,map,g){
  const task=map.groups[g];
  if(!task)return null;
  const range=window.tilingMap.slice;
  const first=task.cols[0];
  const width=first[1]-first[0];
  const sameColor=data=>({...data,color:task.color});
  if(map.swi)return null;
  const outputs=task.cols.map((cols,i)=>sameColor(shape((map.second?'输出':i===0?'gate':'up')+' 列 '+range(cols),map.m,width)));
  if([10,11,19,20].includes(i)){
   const kSize=map.kChunks[0][1];
   return block(map.level+' · 首个 K 段、首个权重块',
    shape('A[:, 0:'+kSize+']',map.m,kSize),
    sameColor(shape(map.wName+'[0:'+kSize+', '+range(first)+']',kSize,width)),
    ...outputs);
  }
  if([12,21].includes(i)){
   return block('L0C · 每次累加一块 '+map.m+'×'+width,
    ...outputs);
  }
  return block([13,22].includes(i)?'Fixpipe · 同一核分块写出':'输出分工',
   ...outputs);
 }
 function vectorTensors(i,map,g,lane){
  const task=map.groups[g];
  if(!task)return null;
  if(i===14)return signal('','等核组 '+g+' 的 GMM1 结果');
  if(lane)return signal('','本例只有 4 行，分给同组第 1 个 AIV');
  const [gate,up]=task.cols.map(window.tilingMap.slice);
  const width=task.left[1]-task.left[0];
  const marked=(label)=>({...shape(label,map.m,width),color:task.color});
  if(i===15)return block('UB · 两块一一对应',marked('gate 列 '+gate),marked('up 列 '+up));
  if(i===16)return block('SiLU(gate) × up',marked('gate 列 '+gate),marked('up 列 '+up),marked('FP8 x2 列 '+gate));
  return block('UB · 写回特征和比例',marked('FP8 x2 列 '+gate));
 }
 function model(i,rank){
  const routes=Array.from({length:4},(_,t)=>{
   const e=(rank*2+t)%4;
   return [e,(e+2)%4];
  });
  const ids={...shape('expert_ids',4,2),values:routes};
  const counts={...shape('各专家各收几个 · E0–E3',1,4),values:[[2,2,2,2]]};
  const countTable={...shape('汇总计数表',2,4),values:[[2,2,2,2],[2,2,2,2]],
   rowLabels:['来自卡 0','来自卡 1'],colLabels:['E0','E1','E2','E3']};
  const x=shape('输入 x',4,512),token=shape('一行 token',1,512),fp8=shape('FP8 token',1,512);
  const input=shape('gmX1 · 当前专家',4,512),g1=shape('GMM1 结果',4,1024);
  const x2=shape('gmX2 · 当前专家',4,512),result=shape('专家结果',4,512);
  switch(i){
   case 1:return roles(block('本卡的分配表和统计结果',ids,counts),null,
    block('UB · 整表副本',ids),block('UB · 整表副本',ids));
   case 2:return roles(block('计数已经写好',counts),null,signal('SyncAll','等本卡其他核数完'),signal('SyncAll','等本卡其他核数完'),'告诉对方数好了');
   case 3:return roles(block('每行是一张卡的统计结果',countTable),null,signal('','等对方数完再读'),signal('','等对方数完再读'),'读对方的数量');
   case 4:return roles(block('根据数量安排位置',countTable),null,block('UB · 前缀和',{...shape('各段结束的位置',1,4),values:[[2,4,6,8]]}),block('UB · 前缀和',{...shape('各段结束的位置',1,4),values:[[2,4,6,8]]}));
   case 5:return roles(block('准备发送的特征',x),null,null,block('刚读出的一个 token',token));
   case 6:return roles(null,null,null,block('把特征转成 FP8',token,fp8));
   case 7:return roles(block('存放收到的 token',input),null,null,block('这一行准备发出',fp8),'写 token 和 scale');
   case 8:return roles(signal('','token 就绪标志'),null,signal('','等 token 就绪'),signal('','写完数据再通知'),'告诉对方可以读');
   case 9:return roles(signal('','有几个接收核已报告'),signal('','等这个专家收齐'),signal('','确认收到了就报告'));
   case 18:return roles(block('第二次矩阵乘的输入',shape('gmX2 · 两个本地专家',8,512)),signal('','等 AIV 通知'),signal('','等本卡其他核写完'),signal('','等本卡其他核写完'));
   case 23:return roles(signal('','哪些结果已传回'),null,signal('','等专家结果传回'),signal('','等专家结果传回'),'报告已传回');
   case 24:return roles(block('找同一个 token 的结果',shape('两份专家结果',2,512)),null,block('读入这两份结果',shape('两份专家结果',2,512)),block('读入这两份结果',shape('两份专家结果',2,512)));
   case 25:return roles(null,null,block('按权重混合',shape('合并结果',1,512)),block('按权重混合',shape('合并结果',1,512)));
   case 26:return roles(block('按原行号存放结果',shape('output',4,512)),null,block('准备写回原行',shape('合并结果',1,512)),block('准备写回原行',shape('合并结果',1,512)));
   default:return roles(block('GM · 输入 → 专家工作区 → 输出',x,x2),block('AIC · 分块矩阵乘'),block('AIV · 接收 / 后处理'),block('AIV · 发送 / 合并'),'交换数据');
  }
 }
 function element(tag,className,text){
  const e=document.createElement(tag);
  e.className=className;
  if(text)e.textContent=text;
  return e;
 }
 function drawMatrix({name,m,n,values,focus,rowLabels,colLabels,bands,kBands,alongK,color},parent){
  const root=element('div','mc-matrix');
  root.dataset.matrix=name;
  const caption=element('div','mc-caption');
  caption.append(element('span','',name==='expert_ids'?'每个 token 选了谁':name),element('b','',m+'×'+n));
  root.append(caption);
  if(rowLabels&&colLabels){
   const table=element('table','mc-number-table');
   table.setAttribute('aria-label',name);
   const heading=table.createTHead().insertRow();
   heading.append(element('td',''));
   colLabels.forEach(label=>{
    const th=element('th','',label);
    th.scope='col';
    heading.append(th);
   });
   const body=table.createTBody();
   values.forEach((row,i)=>{
    const tr=body.insertRow();
    const th=element('th','',rowLabels[i]);
    th.scope='row';
    tr.append(th);
    row.forEach(value=>tr.insertCell().textContent=value);
   });
   root.append(table);
   parent.append(root);
   return;
  }
  if(bands||kBands){
   const grid=element('div','mc-tile-grid');
   const columns=bands??(alongK==='cols'?kBands.map(range=>({range})): [{range:[0,n]}]);
   const rows=alongK==='rows'?kBands:[[0,m]];
   grid.style.gridTemplateColumns=columns.map(({range:[a,b]})=>'minmax(0,'+(b-a)+'fr)').join(' ');
   rows.forEach(([lo,hi])=>columns.forEach(({range,owner,color})=>{
    const cell=element('span','mc-tile-band',owner===undefined?window.tilingMap.slice(range):'C'+owner);
    if(color)cell.style.backgroundColor=color;
    cell.title=(owner===undefined?'':'AIC '+owner+' · ')+
     (alongK==='rows'?'K '+lo+':'+hi+' · ':'')+'列 '+window.tilingMap.slice(range);
    grid.append(cell);
   }));
   root.append(grid);parent.append(root);
   return;
  }
  const cells=element('div','mc-cells'+(values?' mc-values':''));
  if(color)cells.style.setProperty('--tile-color',color);
  const cols=values?n:Math.min(n,6);
  cells.style.gridTemplateColumns='repeat('+cols+',minmax(0,1fr))';
  const entries=values?.flat()??Array(Math.min(m,3)*cols).fill('');
  entries.forEach((v,i)=>cells.append(element('span',i===focus?'mc-cell-focus':'',String(v))));
  cells.setAttribute('aria-hidden','true');
  root.append(cells);
  parent.append(root);
 }
 function hardware(id,title,info){
  const el=element('div','mc-hardware'+(info?' node-current':''));
  el.dataset.coreNode=id;
  el.append(element('b','mc-hardware-name',title));
  if(!info)return el;
  if(info.place)el.append(element('div','mc-place',info.place));
  if(info.label)el.append(element('div','mc-signal',info.label));
  if(info.data?.length){
   const payload=element('div','mc-payload');
   info.data.forEach(data=>drawMatrix(data,payload));
   el.append(payload);
  }
  return el;
 }
 // The test has 8 route entries and 64 AIVs. The first 8 each count one entry.
 function drawLayout(card,ids,rank){
  const flat=ids.values.flat();
  const tableBlock=hardware(`rank${rank}-gm`,'本卡 GM',block('本步只读专家编号，token 特征 x 留在 GM'));
  drawMatrix({...ids,rowLabels:ids.values.map((_,t)=>'token '+t),colLabels:['第 1 个专家','第 2 个专家']},tableBlock);
  card.append(tableBlock,element('div','mc-local-link','↓ 逐行展开，按位置分给 AIV'));
  const table=element('table','layout-assign node-current');
  table.setAttribute('aria-label','展开后的路由位置与 AIV 分工');
  const body=table.createTBody();
  const lanes=[];
  function row(label,values){
   const tr=body.insertRow();const header=element('th','',label);header.scope='row';tr.append(header);
   values.forEach((v,index)=>{const cell=tr.insertCell();cell.textContent=String(v);cell.dataset.pos=index;});
   return [...tr.cells].slice(1);
  }
  row('位置',flat.map((_,i)=>i));
  row('专家编号',flat.map(e=>'E'+e));
  lanes.push(...row('负责的核',flat.map((_,i)=>'V'+i)));
  card.append(table,element('div','mc-place','V0–V7 是 AIV 0–7。各核 UB 都有整张表，各自只数分到的格子。'));
  const result=element('div','layout-counts');
  const explanation=element('div','layout-example');
  const buttons=[];
  function select(expert){
   const positions=flat.map((e,i)=>e===expert?i:-1).filter(i=>i>=0);
   table.querySelectorAll('[data-pos]').forEach(cell=>cell.classList.toggle('layout-hit',positions.includes(Number(cell.dataset.pos))));
   tableBlock.querySelectorAll('tbody td').forEach((cell,i)=>cell.classList.toggle('layout-hit',positions.includes(i)));
   buttons.forEach((button,e)=>button.setAttribute('aria-pressed',String(e===expert)));
   explanation.textContent='给 E'+expert+' 计数：'+positions.map(i=>lanes[i].textContent+' 数位置 '+i).join('，')+'，合计 '+positions.length+' 个。';
  }
  card.append(element('div','mc-local-link','↓ 各核把自己的计数加回本卡 GM'),result,explanation);
  Array.from({length:4},(_,expert)=>{
   const b=element('button','',`E${expert} · ${flat.filter(e=>e===expert).length} 个`);
   b.type='button';b.onclick=()=>select(expert);buttons.push(b);result.append(b);
  });
  select(0);
 }
 function render(){
  const i=state?.index||0;
  const diagram=element('div','mc-diagram');
  diagram.setAttribute('aria-label','卡 0 和卡 1 的 GM、核组与本步数据');
  const map=window.tilingMap.describe(i,config);
  if(map)diagram.classList.add('mc-tiling');
  const exchange=map?null:model(i,0).exchange;
  for(let rank=0;rank<2;rank++){
   if(rank===1){
    const link=element('div','mc-exchange');
    link.dataset.exchange=exchange||'';
    if(exchange){
     link.append(element('span','mc-exchange-label',exchange),element('span','mc-cross-arrow','⟷'));
     if([2,8,23].includes(i))link.classList.add('mc-control');
    }
    diagram.append(link);
   }
   const card=element('section','mc-card');
   card.dataset.rank=rank;
   const title=element('header','mc-card-title');
   title.append(element('strong','',`卡 ${rank}`),element('span','',i===1?'本例有计数任务的 AIV 0–7':'画出 32 组中的 2 组'));
   card.append(title);
   const data=map?roles(globalTensors(i,map)):model(i,rank);
   if(i===1){drawLayout(card,data.gm.data[0],rank);diagram.append(card);continue;}
   card.append(hardware(`rank${rank}-gm`,'GM',data.gm));
   const links={1:'↓ 读专家编号　↑ 把各核的数量相加',2:'↑ 数完再通知',3:'↓ 读计数',4:'↑ 记下存放位置',5:'↓ 读一个 token',7:'↑ 写进专家的接收区',8:'┄ 等这一行写好',9:'┄ 向量核报告到齐，矩阵核开算',10:'↓ 取一块来算',13:'↑ 写回算好的块',14:'┄ 矩阵核算好后通知向量核',15:'↓ 读同一行的两部分',17:'↑ 写回处理好的特征',18:'┄ 向量核写完，矩阵核接手',19:'↓ 取一块来算',22:'↑ 写回算好的块',23:'┄ 等专家结果传回',24:'↓ 读取专家结果',26:'↑ 写结果'};
   if(links[i])card.append(element('div','mc-local-link',links[i]));
   const groups=element('div','mc-groups');
   for(let g=0;g<2;g++){
    const group=element('section','mc-group');
    group.append(element('div','mc-group-title',`核组 ${g} · 1 AIC + 2 AIV`));
    const aic=map?(i===14?signal('','本核写好后通知 AIV'):coreTensors(i,map,g)):data.aic;
    group.append(hardware(`rank${rank}-group${g}-aic`,`AIC ${g}`,aic));
    for(let lane=0;lane<2;lane++){
     const core=g*2+lane;
     let info=map?.swi?vectorTensors(i,map,g,lane):(lane?data.odd:data.even);
     if(g>0&&[2,3,4].includes(i)){
      if(i===2)info=signal('SyncAll','等本卡数完');
      if(i===3)info=null;
      if(i===4)info=block('UB · 读入汇总计数',data.gm.data[0]);
     }
     const node=hardware(`rank${rank}-group${g}-aiv${lane}`,`AIV ${core}`,info);
     group.append(node);
    }
    groups.append(group);
   }
   card.append(groups);
   diagram.append(card);
  }
  host.replaceChildren(diagram);
  if(i===1)host.append(element('p','mc-note','点一个专家，可看哪些 AIV 给它计数。AIC 在这一步没有计数任务。'));
  else if(i===4)host.append(element('p','mc-note','看卡 0 的 E0：两张卡各发 2 个。先留第 0、1 格，再留第 2、3 格，所以两批的结束位置是 2、4。'));
  else if(map){
   const note=map.swi?
    '每个核组接手同色的 gate 和 up 列块。对 gate 做 SiLU，再与 up 逐元素相乘，写入 x2 的对应列。':
    '每卡首专家示例。4 行都在同一行块。C0 / C1 分别由 AIC 0 / 1 算，各核沿 K 读完 512 个特征。'+([10,11,19,20].includes(i)?' '+map.level+' 分段：'+map.kChunks.map(window.tilingMap.slice).join(' → ')+'。':'');
   host.append(element('p','mc-note',note));
  }
 }

 function showView(){
  toggle.setAttribute('aria-pressed',String(enabled));
  toggle.textContent=enabled?'查看核内流水':'多卡多核';
  $('hardware-animation').hidden=enabled;
  host.hidden=!enabled;
  $('hardware').classList.toggle('multi-view-active',enabled);
  if(enabled)render();
 }
 toggle.onclick=()=>{
  enabled=!enabled;
  const url=new URL(location.href);
  url.searchParams.set('cores',enabled?'multi':'pipeline');
  history.replaceState(null,'',url);
  showView();
 };
 window.addEventListener('hardware-teaching-step',e=>{state=e.detail;if(enabled)showView();});
 window.addEventListener('hardware-teaching-data',e=>{config=e.detail.tileConfig;if(enabled)render();});
 if(enabled)showView();
 else toggle.textContent='多卡多核';
})();
