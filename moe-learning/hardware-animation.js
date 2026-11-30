/* Teaching sequence from the checked source snapshot, not a recorded schedule. */
(()=>{
 const $=id=>document.getElementById(id);
 const N={x:'52-150',x1:'52-250',w:'52-350',c1:'52-450',x2:'52-550',out:'52-650',l1:'530-169',a:'790-157',b:'790-244',cube:'985-176',c:'1168-180',fix:'1168-292',ub:'530-560',reg:'812-573',vec:'1080-560',scalarC:'1010-130',scalarV:'1010-502'};
 const E={readX:'M303 185 H365 V535 H513 V598 H530',u2r:'M707 599 H812',r2u:'M812 649 H707',r2v:'M992 600 H1080',v2r:'M1080 652 H992',send:'M530 665 H450 V770',dispatch:'M450 770 V285 H303',x1l1:'M303 285 H385 V215 H530',wl1:'M303 385 H414 V259 H530',a:'M690 204 H790',b:'M690 254 H740 V277 H790',ac:'M922 190 H956 V209 H985',bc:'M922 277 H956 V260 H985',cc:'M1110 229 H1168',fix:'M1257 260 V292',fixCommon:'M1257 360 V420 H333',c1:'M333 420 V485 H303',out:'M333 420 V685 H303',readC1:'M303 485 H405 V625 H530',writeX2:'M618 690 V742 H435 V605 H303',x2l1:'M303 585 H352 V370 H444 V280 H530',control:'M1346 522 H1366 V150 H1346',readOut:'M303 685 H385 V650 H530',writeOut:'M450 770 H331 V685 H303'};
 const V=['u2r','r2v','v2r','r2u'];
 const steps=[];
 function add(group,title,nodes,edges,from,to,work,scope,sync,organization,gate='',source=''){
  steps.push({group,title,nodes,edges,from,to,work,scope,sync,organization,gate,source});
 }
 const K='dispatch_mx_gmm1_swiglu.h';
 add('Layout','各 rank 的 AIV 分别统计路由',['x','ub','scalarV'],[],
  '本卡 expert_ids[bs,topK]','本卡每专家发送计数',
  '不同AIV扫描不同路由段；先形成局部计数，再原子累加到本卡统计区。','本 rank 的统计参与核',
  '计数正在产生，尚不能发布“本卡统计完成”。','分布式：各卡、各核各算一部分，没有固定中心rank。','S1',K+':1535–1566');
 add('Layout','S1：本卡统计核先汇合，再发布计数',['x','scalarV'],[],
  '本卡多个AIV的局部计数','本卡完整计数 / Layout ready',
  'LocalRankLayout 后先 SyncAll，再 SetLayoutStatus，避免其他卡读到只统计一半的计数。','本卡全部相关AIV；随后向EP各rank发布',
  '先等本卡参与核完成；发布的ready表示计数可读。','需要本卡汇合，不是把统计集中给CPU或某一张卡。','S1',K+':1776–1779');
 add('Layout','S1：各卡等所需的跨rank计数都可用',['x','scalarV'],[],
  '各rank已发布的计数和ready','每卡的 allRankSendCount',
  'WaitLayoutStatusAndFetchCounts 分核等待、读取其他rank计数；本卡再次汇合，保证后面可使用完整表。','EP组所需rank的元数据 + 本卡AIV',
  '依赖所有相关rank计数就绪；不是要求所有token特征已经发送完成。','分布式交换后，各卡都获得统计信息；“全员就绪”不等于中心化。','S1',K+':1604–1655,1779–1780');
 add('Layout','计算前缀和，确定互不重叠的接收段',['x','x1','scalarV'],[],
  '各来源rank→各专家的计数','各目标卡内的接收段起止',
  'ExpertTokenCountCumsum 把长度变成段结尾；本例是[2,4,6,8]，算完再做本卡汇合。','本卡参与计算的AIV',
  '位置安排完成后才能Dispatch；还不要求GMM或所有通信完成。','分核计算位置，本卡就绪汇合；没有单一集中调度者。','S1',K+':1658–1721,1781–1782');
 add('Dispatch','源卡：GM 中的一行 x 搬入发送核 UB',['x','ub'],['readX'],
  '源卡 GM：BF16 x[t,:]','发送AIV的 UB：xInTensor[index]',
  'MTE2搬入一行特征。每路由条目用tokenIndex/topK找回源token行。','同一个发送AIV内的搬运/计算流水',
  'MTE2→Vector交接：读入完成后，Vector才可计算。','每个发送核处理自己的条目，可与其他核并行。','',K+':1037–1047');
 add('Dispatch','源卡：Vector 做输入 MX 量化',['ub','reg','vec'],V,
  'UB / 寄存器里的 BF16输入','UB 中 FP8 token + E8M0 scale',
  '按32元素一组生成MX scale并转换FP8；寄存器内可保留中间结果。','本核流水',
  '量化输出完成后才交给MTE3搬出；UB槽再次覆盖前也要等旧使用者。','本核分块计算，不需要整EP组一起做完。','',K+':758–777,843–855');
 add('Dispatch','源卡：先写专家卡的 token 和 scale',['ub','x1'],['send','dispatch'],
  '发送AIV UB：量化token / scale','专家卡通信区：gmX1 / gmX1Scale',
  'MTE3向目标地址写入有效数据。这条路由可以跨卡，也可以目标就在本卡。','当前路由条目的搬出流水',
  '这一步数据尚不能仅凭“已发起写入”就被消费者使用。','各发送核并行推送，图中省略跨卡互联拓扑。','S2',K+':1050–1054');
 add('Dispatch','S2：搬出完成后，才发布 token ready',['ub','x1','scalarV'],[],
  '已提交的数据 / scale 写入','目标通信区的 token 就绪标志',
  '先 PipeBarrier<PIPE_MTE3>，再写对应token flag；否则接收者可能提前读旧数据。','当前token路由；本核流水→跨rank状态',
  '数据先完成、通知后发布。flag本身也通过目标地址写入。','逐条就绪通知，不等所有专家的数据都到齐。','S2',K+':1053–1056');
 add('GMM1','S3：当前专家输入到齐，AIC 才推进',['x1','scalarV','scalarC'],['control'],
  '当前专家的token flags / 接收核上报','AIC看到当前专家就绪与currentM',
  '接收AIV等自己的行、原子上报；AIC等expected个接收核报告，再开始当前专家的GMM1。','本卡当前专家 / 当前轮的接收参与核',
  '等当前专家，不是所有专家。无token任务的接收核也按协议参与报告。','专家级汇合；后续专家仍可通信，因此存在通算重叠窗口。','S3',K+':1249–1273,1453–1469,483–500');
 add('GMM1','专家卡：收到的输入、W1 和 scale 进入 L1',['x1','w','l1'],['x1l1','wl1'],
  '专家卡 GM：gmX1 + W1 + MX scale','AIC 的 L1：输入tile、权重tile、scale',
  'MTE2按tile搬入；ZB省掉额外接收中转，正常GM→L1搬运仍存在。','本AIC内的tile流水',
  'MTE2完成该块加载，MTE1才能消费这块L1；复用L1也要等旧读完成。','各AIC负责不同tile，不是一个AIC算完整层。','', 'block_mmad_mx_tla_with_callback.h:350–438');
 add('GMM1','L1 中的 tile 搬入 L0A / L0B',['l1','a','b'],['a','b'],
  'L1 中左/右矩阵tile及scale','L0A：左矩阵；L0B：右矩阵',
  'MTE1准备Cube本次要消费的数据。','本AIC的MTE2/MTE1/Cube流水',
  '等L1加载好、等旧L0使用完成；MTE1装载后再通知Cube。','本核tile依赖，不是跨卡屏障。','', 'block_mmad_mx_tla_with_callback.h:590–651');
 add('GMM1','Cube 执行第一轮矩阵乘',['a','b','cube','c'],['ac','bc','cc'],
  'L0A / L0B：输入tile × W1 tile','L0C：矩阵乘累加结果',
  '逻辑上[Mₑ,512]×[512,1024]→[Mₑ,1024]，实际分tile累加。','本AIC内Cube与搬运流水',
  '等当前操作数可用；完成该结果块后，Fixpipe才搬出。','多AIC分块计算；一个Cube单元不跨卡读取别人的寄存器。','', 'block_mmad_mx_tla_with_callback.h:651–672');
 add('GMM1','Fixpipe 将 GMM1 结果块写回 GM',['c','fix','c1'],['fix','fixCommon','c1'],
  'L0C 中的GMM1结果块','专家卡 GM：GMM1输出 / 交换区',
  '此FP8实现把结果交给GM，再由AIV读取做后处理。','本AIC的Cube→Fixpipe写出流水',
  '写出对应结果块后，再通过callback状态推进AIV的消费。','结果块逐步产生，不表示整层已经算完。','S4','block_mmad_mx_tla_with_callback.h:691–700; '+K+':563');
 add('SwiGLU','S4：AIV 等对应 GMM1 tile 可读',['c1','scalarV','scalarC'],['control'],
  'AIC的callback / 软件同步计数','AIV可消费的GMM1结果tile',
  'RunRoutedExpertEpilogueAiv 按组头及tile进度 CheckSyncFlag，不只看函数调用先后。','配对核组 / 对应tile进度',
  '等当前需要的tile，不是等待所有卡所有GMM1结果。','细粒度生产者→消费者交接。','S4',K+':2216–2253');
 add('SwiGLU','AIV 把 GMM1 结果搬入 UB',['c1','ub'],['readC1'],
  'GM：GMM1输出的gate / up部分','AIV UB：左右两部分局部数据',
  'MTE2读取对应结果块，供Vector后处理。','本AIV的MTE2→Vector流水',
  '这次GM→UB读完成后，Vector才能读取局部输入。','只搬当前任务需要的块。','',K+':2120–2150');
 add('SwiGLU','Vector 做 SwiGLU，再量化',['ub','reg','vec'],V,
  'GMM1 gate / up 的UB与寄存器数据','量化后的 x2 + MX scale',
  'SiLU(gate)×up，把1024维拆成两半后合为512维，再量化给GMM2。','本AIV内的向量指令依赖',
  '寄存器/UB的相关计算按流水依赖推进；此处没有整EP屏障。','FP8路径下多个AIV分工后处理。','',K+':2145–2172');
 add('SwiGLU','AIV 把 x2 和 scale 写到 Workspace',['ub','x2'],['writeX2'],
  'AIV UB：量化后的x2 / scale','专家卡 GM Workspace：gmX2 / gmX2Scale',
  'MTE3写下一阶段输入，GMM2还不能抢先读未写完的区域。','本AIV搬出流水',
  '完成相关写入后才能参加阶段完成通知。','各核写各自负责的块。','S5',K+':2171–2187');
 add('GMM2','S5：第一阶段 AIV 汇合并通知 AIC',['x2','scalarV','scalarC'],['control'],
  '全部相关AIV的第一阶段输出','第二阶段AIC读取许可',
  'AIV先CrossCoreBarrier，再SetFlag；AIC WaitFlag，确保x2与scale就绪。','本卡相关AIV / AIC，阶段边界',
  '这是阶段级核间汇合，不是整个EP组的跨卡硬件barrier。','需要本卡参与核就绪，但没有中心rank负责代算。','S5','fused_deep_moe.h:817–827');
 add('GMM2','gmX2、W2 和 scale 搬入 L1',['x2','w','l1'],['x2l1','wl1'],
  '专家卡 GM：gmX2 + W2 + MX scale','AIC L1：第二次矩阵乘的tiles',
  '复用同一类矩阵乘数据通路，换了输入与权重。','本AIC tile流水',
  '先等阶段输入就绪，再遵守本核MTE2→MTE1的块依赖。','各AIC分块，无固定中心计算核。','', 'mx_gmm2_cast_combine.h:186–282');
 add('GMM2','第二轮：L1 → L0A / L0B',['l1','a','b'],['a','b'],
  'GMM2 的L1 tiles','GMM2 的L0A / L0B操作数',
  'MTE1加载本块操作数；缓存槽在旧读结束后才能复用。','本核流水 / 缓冲复用',
  '等装载完成，再启动Cube；不需要整卡所有tile同步到同一位置。','tile独立推进。','', 'block_mmad_mx_tla_with_callback.h:590–651');
 add('GMM2','Cube 执行第二次矩阵乘',['a','b','cube','c'],['ac','bc','cc'],
  'L0A：x2；L0B：W2','L0C：专家输出结果',
  '逻辑上[Mₑ,512]×[512,512]→[Mₑ,512]，恢复hidden宽度。','本AIC矩阵流水',
  '等当前操作数；每个结果块产生后可推进其后处理。','分块生产结果。','', 'mx_gmm2_cast_combine.h:186–282');
 add('GMM2','Fixpipe 搬出 GMM2 结果',['c','fix','out'],['fix','fixCommon','out'],
  'L0C 中的GMM2结果块','GM 中的专家结果区',
  '结果块搬出，随后由AIV按进度消费并执行回传组织。','本AIC写出流水→AIV消费依赖',
  'AIV通过Gmm2Combine的软件同步状态等待对应块，不能提前读。','块级进度，不要求全部专家结束才通知。','S6','mx_gmm2_cast_combine.h:280,500–509');
 add('Combine','S6：相关回传状态就绪后再合并',['out','scalarV'],['control'],
  '各相关发送方的结果与回传状态','源卡Combine所需的结果集合',
  '当前分支的WaitDispatch轮询分配给本核的一组发送rank状态，随后核间交接，再LocalShmemCopy。','相关回传发送者 + 源卡参与核',
  '等本分支要求的发送状态；不把其他分支的DataAsFlag逐槽位优化套到这里。','分布式回传，源卡收集自己token的结果；不是全模型集中到一张卡。','S6','cam_moe_distribute_combine.h:563–597,822–829');
 add('Combine','源卡 AIV 读取需要合并的专家结果',['out','ub'],['readOut'],
  '源卡可访问的回传结果GM区域','源卡AIV的UB',
  '按照原token/路由对应关系取结果，数据是回传到各自源rank。','本核搬运→Vector计算',
  '输入结果就绪、搬入完成，才能执行加权。','每个源rank各合并自己的token。','', 'cam_moe_distribute_combine.h:703–795');
 add('Combine','Vector 按 expert_scales 加权相加',['ub','reg','vec'],V,
  '同一token的两份专家结果','合并后的一个token向量',
  '本例0.5×专家A结果+0.5×专家B结果，输出宽度仍是512。','本核向量指令依赖',
  '不能缺一份必要结果就当作完整输出；具体等候由前面的协议保证。','按源token分工，不是一个全局中心做所有reduce。','', 'cam_moe_distribute_combine.h:703–795');
 add('Combine','源卡 AIV 把最终输出写回 GM',['ub','out'],['send','writeOut'],
  '源卡AIV的UB：合并向量','源卡 output[bs,h]',
  '本次两卡各返回4×512，共4096个BF16输出已逐值匹配。','本核写出；Host读结果前需等待任务完成',
  'Host不能仅因异步下发返回就认为NPU结果已完成。','每rank保留自己的输出，没有把全部输出集中到一个rank。','', 'cam_moe_distribute_combine.h:703–795');

 // One sentence per step. The menu identifies the step; this line teaches it.
 const headlines=[
  '每张卡数一数，自己要给每个专家发几个 token。',
  '这张卡上的核都数完了，就告诉其他卡可以来读了。',
  '每张卡把大家数好的结果收齐，就知道每个专家会从哪里收到多少个 token。',
  '按刚才的数量给 token 排好存放位置，这样两张卡发来的数据就能各放各的。',
  '准备发送一个 token：先把它的 512 个特征读出来。',
  '把这行特征转成更省空间的 FP8，并记下换算比例。',
  '把这行特征和换算比例一起发到专家所在的卡。',
  '等这一行真的写完，再告诉接收方可以读了。',
  '当前专家的 token 到齐，就开始算它，后面的专家还可以继续收数据。',
  '各 AIC 取相同的输入特征，配上各自负责的权重列，准备第一次矩阵乘。',
  '把这两块数据送到矩阵计算单元的两个输入位置。',
  '做第一次矩阵乘：每次算一部分，再把它加到这块结果上。',
  '把刚算好的结果块写回内存，留给下一步做激活。',
  '向量核等自己要用的那块结果写好，才开始读取。',
  '从第一次矩阵乘的结果中，取出同一批 token 对应的两块数据。',
  '用第一块算出门值，逐个乘到第二块上，再转成 FP8 供下一次矩阵乘使用。',
  '把处理好的特征和换算比例写回内存。',
  '等本卡的向量核都写完，矩阵核就能开始第二次矩阵乘。',
  '各 AIC 读取激活后的特征，再取各自负责的 W2 权重列。',
  '把这次的特征块和权重块送进矩阵计算单元。',
  '做第二次矩阵乘，算出专家要返回给每个 token 的特征。',
  '把专家算好的结果块写回内存，准备送回 token 原来的卡。',
  '原来的卡等需要的专家结果传回来，才能开始合并。',
  '按 token 找回它的两份专家结果，把它们配成一对。',
  '按权重混合两份结果。本例两个权重都是 0.5，所以取平均。',
  '把合好的结果放回这个 token 原来的行，后面的层就能按原顺序读取。'
 ];
 const stageNames={Layout:'数数量、排位置',Dispatch:'发给专家',GMM1:'第一次矩阵乘',SwiGLU:'门控激活',GMM2:'第二次矩阵乘',Combine:'合并结果'};
 let svg,edges,nodes,current=0,timer=null;
 const gates={S1:[350,132],S2:[337,290],S3:[506,191],S4:[383,468],S5:[457,363],S6:[337,724]};
 function participants(s){
  const parent=$('sync-participants');parent.replaceChildren();
  const local=s.group==='Layout';
  const lines=local?[
    ['rank 0','AIV分段统计 → 本卡汇合 → 发布计数 → 等各rank计数 → 算位置'],
    ['rank 1','AIV分段统计 → 本卡汇合 → 发布计数 → 等各rank计数 → 算位置']
   ]:[['生产者 / 前置数据',s.from],['消费者 / 后续操作',s.to]];
  for(const[a,b]of lines){const row=document.createElement('div');row.className='participant-row';const name=document.createElement('strong');name.textContent=a;const detail=document.createElement('span');detail.textContent=b;row.append(name,detail);parent.append(row);}
 }
 function show(i){
  current=i;const all=i===0,s=all?null:steps[i-1];
  $('hardware-step-select').value=i;$('hardware-previous').disabled=i<=1;$('hardware-next').disabled=i===steps.length;
  $('hardware-step-title').textContent=all?'把 token 发给选中的专家，再把专家算出的结果送回来，合成每个 token 的输出。':headlines[i-1];
  $('hardware-step-work').textContent=all?'实线是矩阵/特征数据路径；S1–S6标记同步依赖。选择一步后，只高亮本步涉及的数据路径与资源。':s.work;
  $('hardware-scope').textContent=all?'不同粒度的同步，不能混成一个全局屏障。':s.scope;
  $('hardware-sync').textContent=all?'S1：Layout统计就绪；S2：token就绪；S3：当前专家就绪；S4：GMM1 tile；S5：阶段交接；S6：GMM2/回传。':s.sync;
  $('hardware-organization').textContent=all?'本实现没有把Layout集中给CPU或固定rank；各处“等待全员”的参与范围不同。':s.organization;
  $('hardware-source').textContent=all?'依据当前Wang分支控制流，非实际采集的函数起止时序。':s.source;
  for(const[id,n]of nodes){const active=all||s.nodes.some(key=>N[key]===id);n.classList.toggle('inactive',!active);n.classList.toggle('node-current',!all&&active);}
  for(const[d,e]of edges){const active=all||s.edges.some(key=>E[key]===d);e.classList.toggle('inactive',!active);e.classList.toggle('edge-current',!all&&active);}
  svg.querySelectorAll('[data-gate]').forEach(n=>{const active=all||n.dataset.gate===s.gate;n.classList.toggle('inactive',!active);n.classList.toggle('gate-current',!all&&active);});
  if(window.hardwareStepLabels)window.hardwareStepLabels(svg,s,N,nodes);
  window.hardwareTeachingState={index:i,count:steps.length,step:s};window.dispatchEvent(new CustomEvent('hardware-teaching-step',{detail:window.hardwareTeachingState}));
  participants(s||{group:'Layout'});
  if(all)$('hardware-scope-kind').textContent='全图：先看有哪些依赖';else $('hardware-scope-kind').textContent=s.gate?`${s.gate} 同步点`:'数据/计算步骤（仍有本核流水依赖）';
  $('hardware-loading').textContent='教学顺序，不是实际多核时序；真实trace仍在源码走读页。';
 }
 function stop(){if(timer)clearInterval(timer);timer=null;$('hardware-play').textContent='自动播放';$('hardware-play').setAttribute('aria-pressed','false');}
 function select(i){stop();show(i);}
 async function init(){
  const response=await fetch('overview-assets/a5-hardware-dataflow.svg');if(!response.ok)throw Error('架构SVG读取失败');
  const xml=new DOMParser().parseFromString(await response.text(),'image/svg+xml');if(xml.querySelector('parsererror'))throw Error('SVG解析失败');
  svg=document.importNode(xml.documentElement,true);svg.id='hardware-canvas';svg.removeAttribute('width');svg.removeAttribute('height');if(document.documentElement.classList.contains('study-mode'))svg.setAttribute('viewBox','20 80 1390 720');
  nodes=new Map([...svg.querySelectorAll('g[data-node]')].map(n=>[n.dataset.node,n]));edges=new Map([...svg.querySelectorAll('path[data-edge]')].map(e=>[e.dataset.edge,e]));
  for(const s of steps){for(const k of s.nodes)if(!nodes.has(N[k]))throw Error('未知硬件节点 '+k);for(const k of s.edges)if(!edges.has(E[k]))throw Error('未知路径 '+k);}
  const ns='http://www.w3.org/2000/svg';
  for(const[id,[x,y]]of Object.entries(gates)){const g=document.createElementNS(ns,'g');g.dataset.gate=id;g.setAttribute('role','button');g.setAttribute('tabindex','0');g.setAttribute('aria-label',id+'同步范围');const jump=()=>{const j=steps.findIndex(s=>s.gate===id&&s.title.startsWith(id+'：'));select(j>=0?j+1:steps.findIndex(s=>s.gate===id)+1);};g.addEventListener('click',jump);g.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();jump();}});const c=document.createElementNS(ns,'circle');c.setAttribute('cx',x);c.setAttribute('cy',y);c.setAttribute('r',16);c.setAttribute('fill','#fff4df');c.setAttribute('stroke','#ad6417');c.setAttribute('stroke-width','1.5');const t=document.createElementNS(ns,'text');t.setAttribute('x',x);t.setAttribute('y',y+5);t.setAttribute('text-anchor','middle');t.setAttribute('font-size','13');t.setAttribute('font-family','Arial');t.setAttribute('fill','#87500f');t.textContent=id;g.append(c,t);svg.append(g);}
  for(const label of svg.querySelectorAll(':scope > text')){const y=+label.getAttribute('y');if(y>128&&y<800)label.classList.add('quiet-label');}
  edges.get(E.control).classList.add('control-edge');
  $('hardware-animation').append(svg);$('hardware-animation').hidden=false;$('hardware-overview').hidden=true;
  const option=document.createElement('option');option.value=0;option.textContent='全部路径 / 同步总览';$('hardware-step-select').append(option);
  steps.forEach((s,i)=>{const o=document.createElement('option');o.value=i+1;o.textContent=`${i+1} / ${steps.length} · ${s.group}（${stageNames[s.group]}）`;o.title=headlines[i];$('hardware-step-select').append(o);});
  $('hardware-step-select').onchange=()=>select(+$('hardware-step-select').value);
  $('hardware-previous').onclick=()=>select(Math.max(1,current-1));$('hardware-next').onclick=()=>select(Math.min(steps.length,current+1));$('hardware-all').onclick=()=>select(0);
  $('hardware-play').onclick=()=>{if(timer){stop();return;}if(current===0||current===steps.length)show(1);$('hardware-play').textContent='暂停';$('hardware-play').setAttribute('aria-pressed','true');timer=setInterval(()=>{if(current>=steps.length){stop();return;}show(current+1);},3400);};
  document.addEventListener('keydown',e=>{if(['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName))return;const rect=$('hardware').getBoundingClientRect();if(rect.bottom<0||rect.top>innerHeight)return;if(e.key==='ArrowRight'){e.preventDefault();select(Math.min(steps.length,current+1));}if(e.key==='ArrowLeft'){e.preventDefault();select(Math.max(1,current-1));}});
  const initialStep=Number(new URLSearchParams(location.search).get('step') ?? 1);
  $('hardware-controls').hidden=false;show(Number.isInteger(initialStep)&&initialStep>=0&&initialStep<=steps.length?initialStep:1);
 }
 init().catch(e=>{$('hardware-loading').textContent=e.message+'；静态图仍保留。请通过本机查看服务打开。';$('hardware-loading').setAttribute('role','alert');});
})();
