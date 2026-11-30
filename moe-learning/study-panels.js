(()=>{
 const byId=id=>document.getElementById(id);
 const hardware=byId('hardware');
 function colorIndependentArrow(){
  const svg=byId('hardware-canvas');
  if(!svg||svg.querySelector('#study-arrow'))return;
  const ns='http://www.w3.org/2000/svg';
  const marker=document.createElementNS(ns,'marker');
  for(const [key,value] of Object.entries({id:'study-arrow',viewBox:'0 0 10 10',refX:9,refY:5,markerWidth:5,markerHeight:5,orient:'auto'}))marker.setAttribute(key,value);
  const path=document.createElementNS(ns,'path');path.setAttribute('d','M0 0L10 5L0 10Z');path.setAttribute('fill','#344754');
  marker.append(path);svg.querySelector('defs').append(marker);
 }
 window.addEventListener('hardware-teaching-step',colorIndependentArrow);
 colorIndependentArrow();
 if(!document.documentElement.classList.contains('study-mode'))return;
 const panel=byId('hardware-context'),code=byId('compact-code'),main=byId('hardware-main');
 const title=code.parentElement.querySelector('h3'),tools=document.createElement('span');
 tools.id='panel-tools';title.append(tools);
 function button(parent,label,hint,action){
  const b=document.createElement('button');b.type='button';b.textContent=label;b.title=hint;b.setAttribute('aria-label',hint);b.onclick=action;parent.append(b);return b;
 }
 let font=12;
 function setFont(value){
  font=Math.max(10,Math.min(value,24));code.style.fontSize=font+'px';
  const row=code.querySelector('.focus-code');if(row)code.scrollTop=row.offsetTop-code.clientHeight/2+row.offsetHeight/2;
 }
 button(tools,'A−','缩小代码字号',()=>setFont(font-2));
 button(tools,'A+','放大代码字号',()=>setFont(font+2));
 const desktop=matchMedia('(min-width:1000px) and (min-height:700px)');
 function reset(){
  hardware.style.removeProperty('--detail-width');hardware.style.removeProperty('--trace-height');
  hardware.classList.remove('detail-left');code.style.removeProperty('height');setFont(12);
 }
 button(document.querySelector('.hardware-buttons'),'恢复布局','恢复面板位置、大小和字号',reset);
 function splitter(parent,id,hint,axis,adjust,keyboard){
  const bar=document.createElement('div');bar.className='study-split';bar.id=id;bar.tabIndex=0;bar.title=hint;
  bar.setAttribute('role','separator');bar.setAttribute('aria-label',hint);bar.setAttribute('aria-orientation',axis);
  parent.append(bar);
  bar.onpointerdown=e=>{if(e.button!==0)return;e.preventDefault();bar.setPointerCapture(e.pointerId);};
  bar.onpointermove=e=>{if(bar.hasPointerCapture(e.pointerId))adjust(e.clientX,e.clientY);};
  bar.onpointerup=e=>{if(bar.hasPointerCapture(e.pointerId))bar.releasePointerCapture(e.pointerId);};
  bar.onkeydown=e=>{if(keyboard(e.key)){e.preventDefault();e.stopPropagation();}};
 }
 const fit=(v,min,max)=>Math.min(max,Math.max(min,v));
 function detailWidth(x){
  const rect=main.getBoundingClientRect(),left=hardware.classList.contains('detail-left');
  hardware.style.setProperty('--detail-width',fit(left?x-rect.left:rect.right-x,280,rect.width*.63)+'px');
 }
 function traceHeight(y){const rect=hardware.getBoundingClientRect();hardware.style.setProperty('--trace-height',fit(rect.bottom-y,108,rect.height*.4)+'px');}
 splitter(main,'split-column','左右拖动调整图和代码的宽度','vertical',detailWidth,key=>{
  if(!['ArrowLeft','ArrowRight'].includes(key))return false;
  detailWidth(byId('split-column').getBoundingClientRect().left+(key==='ArrowLeft'?-24:24));return true;
 });
 const strip=byId('hardware-trace-strip');
 splitter(strip,'split-row','上下拖动调整 trace 高度','horizontal',(_,y)=>traceHeight(y),key=>{
  if(!['ArrowUp','ArrowDown'].includes(key))return false;
  traceHeight(strip.getBoundingClientRect().top+(key==='ArrowUp'?-24:24));return true;
 });
 title.draggable=true;title.title='拖动标题到图的左侧或右侧，停靠代码与 tile 面板';
 let moving=false;
 title.ondragstart=e=>{if(!desktop.matches||e.target.closest('button,a')){e.preventDefault();return;}moving=true;e.dataTransfer.setData('text/plain','study-panel');e.dataTransfer.effectAllowed='move';};
 title.ondragend=()=>{moving=false;};
 main.ondragover=e=>{if(moving)e.preventDefault();};
 main.ondrop=e=>{if(!moving)return;e.preventDefault();const r=main.getBoundingClientRect();hardware.classList.toggle('detail-left',e.clientX<r.left+r.width/2);moving=false;};
})();
