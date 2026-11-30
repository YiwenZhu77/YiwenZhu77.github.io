/* Step numbers follow the existing 26-step walkthrough. The bar shows dependencies,
   while the PV canvas below it shows sampled instructions on a time axis. */
(()=>{
 const stages=[
  ['Layout','排位置',1,4,[[2,'核间汇合'],[3,'跨卡计数']]],
  ['Dispatch','发 token',5,8,[[8,'跨卡就绪']]],
  ['GMM1','第一次矩阵乘',9,13,[[9,'V → C']]],
  ['SwiGLU','激活、量化',14,17,[[14,'C → V']]],
  ['GMM2','第二次矩阵乘',18,22,[[18,'核间汇合 → C'],[22,'C → V']]],
  ['Combine','收回、合并',23,26,[[23,'跨卡 → 核间']]]
 ];
 const localLoad=['矩阵核内','这一块搬进 L1 后，才能继续往里搬。'];
 const localOperands=['矩阵核内','输入块和权重块都装好，Cube 才能开始乘。'];
 const localMultiply=['矩阵核内','这块乘加结束后，才能写出结果。'];
 const details=[
  ['本卡各核分工','各向量核先分别计数，再原子累加到同一张表。'],
  ['本卡核间 → 跨卡','本卡向量核先等彼此数完，再向各卡发出计数就绪通知。'],
  ['跨卡 → 本卡核间','等来源卡数完才读它的计数。本卡各核读齐后，才能排位置。'],
  ['本卡核间','各核算完接收位置后汇合，再开始发送。'],
  ['向量核内','搬运单元读完这一行，向量单元才能用它。'],
  ['向量核内','量化完成，搬运单元才能发送特征和比例。'],
  ['发送中','发送核正在写目标地址，写完后的通知在下一步。'],
  ['核内 → 跨卡','发送核等这一行写完再发标志。接收核看到标志后才把它算作已到。'],
  ['本卡核间 · V → C','接收向量核上报当前专家的数据已到。矩阵核等需要的上报都齐了才开算。'],
  localLoad,localOperands,localMultiply,
  ['本卡核间 · C → V','矩阵核写完结果块，更新进度，让向量核知道哪块可读。'],
  ['本卡核间 · C → V','向量核等自己要用的那块写好，便可开始激活。'],
  ['向量核内','左右两部分都搬进来，向量单元才能一起用。'],
  ['向量核内','先算门值并相乘，再量化这一块。'],
  ['向量核内','把这一块写回去，接下来各向量核要汇合。'],
  ['本卡核间 · V → V，再 V → C','先等参与的向量核都写完，再通知矩阵核开始第二次矩阵乘。'],
  localLoad,localOperands,localMultiply,
  ['本卡核间 · C → V','矩阵核写好一个结果块，向量核等到对应进度再处理这一块。'],
  ['跨卡 → 本卡核间','源卡各核先等自己负责的发送方回传就绪，再在本卡汇合，开始合并。'],
  ['向量核内','先把这个 token 的专家结果读进来，再加权。'],
  ['向量核内','两份结果都可用，才能按权重相加。'],
  ['向量核内','合并完成后，搬运单元才能把这一行写回输出。']
 ];
 const strip=document.getElementById('hardware-trace-strip');
 const bar=document.createElement('section');
 bar.id='flow-overview';
 bar.setAttribute('aria-label','计算全景和主要同步点');
 const heading=document.createElement('div');
 heading.className='flow-heading';
 heading.innerHTML='<strong>计算全景</strong><small>C = 矩阵核　V = 向量核</small>';
 const row=document.createElement('div');
 row.className='flow-stages';
 const status=document.createElement('div');
 status.className='flow-status';
 status.setAttribute('aria-live','polite');
 const scope=document.createElement('b'),note=document.createElement('span');
 status.append(scope,note);
 function shortcut(step,label){
  const b=document.createElement('button');
  b.type='button';b.textContent=label;
  b.title='跳到第 '+step+' 步';b.setAttribute('aria-label',label+'，第 '+step+' 步');
  b.onclick=()=>{
   const select=document.getElementById('hardware-step-select');
   select.value=String(step);
   select.dispatchEvent(new Event('change'));
  };
  return b;
 }
 const cells=stages.map(([name,action,first,last,points])=>{
  const cell=document.createElement('div');cell.className='flow-stage';
  const tab=shortcut(first,name+' · '+action);
  tab.className='flow-tab';
  cell.append(tab);
  const marks=document.createElement('div');marks.className='flow-points';
  const buttons=points.map(([step,label])=>{
   const button=shortcut(step,label);marks.append(button);
   return [step,button];
  });
  cell.append(marks);row.append(cell);
  return {first,last,cell,tab,buttons};
 });
 function paint(state){
  const index=state?.index??0;
  for(const {first,last,cell,tab,buttons} of cells){
   const active=index>=first&&index<=last;
   cell.classList.toggle('flow-current',active);
   if(active)tab.setAttribute('aria-current','step');else tab.removeAttribute('aria-current');
   for(const [step,button] of buttons)button.classList.toggle('point-current',step===index);
  }
  const [label,text]=details[index-1]||['全流程','点击阶段看计算，点击下面的同步点看谁等谁。不同核上的工作可以重叠。'];
  scope.textContent=label;note.textContent=text;
 }
 bar.append(heading,row,status);strip.before(bar);
 window.addEventListener('hardware-teaching-step',e=>paint(e.detail));
 paint(window.hardwareTeachingState);
})();
