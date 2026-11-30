/* In step mode every hardware box describes only its current role. */
(()=>{
 const saved=new WeakMap();
 const base={x:'GM：源输入',x1:'GM：通信接收区',w:'GM：专家权重',c1:'GM：GMM1结果',x2:'GM：Workspace x2',out:'GM：结果区',l1:'L1 Buffer',a:'L0A Buffer',b:'L0B Buffer',cube:'Cube',c:'L0C Buffer',fix:'Fixpipe',ub:'UB',reg:'SIMD Register File',vec:'Vector',scalarC:'AIC Scalar',scalarV:'AIV Scalar'};
 window.hardwareStepLabels=(svg,step,N,nodes)=>{
  const second=step?.group==='GMM2',gmm=second?'GMM2':'GMM1';
  for(const[key,id]of Object.entries(N)){
   const node=nodes.get(id);if(!node)continue;
   const texts=[...node.querySelectorAll('text')];
   if(!saved.has(node))saved.set(node,texts.map(t=>t.textContent));
   if(!step){texts.forEach((t,i)=>{t.textContent=saved.get(node)[i];t.style.display='';});continue;}
   const active=step.nodes.includes(key);let label=[base[key]||key];
   if(active){
    const sw=step.group==='SwiGLU',dispatch=step.group==='Dispatch',combine=step.group==='Combine',layout=step.group==='Layout';
    if(key==='x')label=layout?['GM：expert_ids','这张表写着每个 token 去哪']:['GM：原始 x','提供一行 BF16 x[t,:]'];
    if(key==='x1')label=step.gate==='S2'?['通信区：token / scale / flag','写入特征，写好再通知']:layout?['通信区：接收位置','排好每批存放的位置']:['通信区：gmX1 / scale','GMM1 的输入数据'];
    if(key==='w')label=[`GM：${second?'W2':'W1'} + scale`,'提供这个专家的权重'];
    if(key==='c1')label=['GM：GMM1 结果','当前 gate / up 结果块'];
    if(key==='x2')label=['GM：gmX2 / scale',step.gate==='S5'?'等待第一阶段写完':'GMM2 的输入数据'];
    if(key==='out')label=combine?(step.title.includes('最终')?['GM：output','接收本次合并后的结果']:['GM：回传结果','提供当前 token 的专家结果']):['GM：专家结果','接收 GMM2 的结果块'];
    if(key==='l1')label=['L1 Buffer',`暂存这次要相乘的两块`,'和对应的换算比例'];
    if(key==='a')label=['L0A Buffer',`暂存一块输入特征`];
    if(key==='b')label=['L0B Buffer',`暂存一块专家权重`];
    if(key==='cube')label=[`Cube：${gmm}`,'两块相乘，算出部分结果'];
    if(key==='c')label=['L0C Buffer',`存着这一块已经算出的和`];
    if(key==='fix')label=['Fixpipe',`把算好的块写回内存`];
    if(key==='ub'){
     if(layout)label=['UB','读入表，只数自己负责的项'];
     else if(dispatch)label=step.title.includes('搬入')?['UB','接收一整行 x[t,:]','BF16：1 × 512']:step.title.includes('量化')?['UB','把这一行特征转成 FP8','FP8 token + MX scale']:['UB','提供已量化 token / scale','发给专家所在的卡'];
     else if(sw)label=step.title.includes('搬入')?['UB','接收 GMM1 的 gate / up 块','本例各 4 × 256']:step.title.includes('写到')?['UB','提供已量化 x2 / scale','交给 MTE3 写 Workspace']:['UB','暂存这次激活要用的数据'];
     else if(combine)label=step.title.includes('读取')?['UB','接收当前 token 的专家结果']:step.title.includes('最终')?['UB','提供合并后的输出向量']:['UB','暂存两位专家的结果'];
    }
    if(key==='reg')label=dispatch?['SIMD Register File','本步存放 MX 量化中间值']:sw?['SIMD Register File','本步存放 gate / up / 激活值']:['SIMD Register File','本步存放加权合并中间值'];
    if(key==='vec')label=dispatch?['Vector：MX 量化','BF16 → FP8 + scale']:sw?['Vector：SwiGLU / Quant','SiLU(gate) × up → 量化']:['Vector：加权相加','按 expert_scales 合并'];
    if(key==='scalarV')label=layout?['AIV Scalar：Layout',step.title.includes('前缀')?'排好存放位置':step.title.includes('等待')||step.title.includes('各卡等')?'等另一张卡数完':'统计每个专家要收几个']:step.gate==='S2'?['AIV Scalar','本步等搬出完成，再发 ready']:step.gate==='S5'?['AIV Scalar','本步汇合后通知 AIC']:step.gate==='S6'?['AIV Scalar','本步等所需回传状态']:['AIV Scalar','等输入到齐，再报告'];
    if(key==='scalarC')label=step.gate==='S3'?['AIC Scalar','本步等当前专家输入就绪']:step.gate==='S4'?['AIC Scalar','告诉向量核哪块写好了']:['AIC Scalar','本步等第一阶段输出完成'];
   }
   if((key==='scalarC'||key==='scalarV')&&label.length>1)label=[label[0]+' · '+label[1].replace('本步','')];
   texts.forEach((t,i)=>{t.textContent=label[i]||'';t.style.display=i<label.length?'':'none';});
  }
 };
})();
