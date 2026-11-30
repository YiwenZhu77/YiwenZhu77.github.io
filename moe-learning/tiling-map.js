/* Logical coordinates for the first routed expert on each rank of this FP8 fixture.
   Coordinates are relative to the expert, rather than offsets in the packed GM buffer. */
(()=>{
 const colors=['#b4dbea','#f1cf9c'];
 const span=(start,end)=>[start,end];
 const slice=([start,end])=>start+':'+end;
 const divide=(length,block)=>Array.from({length:Math.ceil(length/block)},(_,i)=>span(i*block,Math.min((i+1)*block,length)));
 function describe(step,config){
  if(!((step>=10&&step<=17)||(step>=19&&step<=22)))return null;
  const second=step>=19,swi=step>=14&&step<=17,phase=second?'GMM2':'GMM1';
  const m=4,k=512,halfN=512,n=second?halfN:2*halfN;
  const nk=config[phase+'_L1N']??256,k1=config[phase+'_L1K']??256,k0=config[phase+'_L0K']??128;
  const columns=divide(halfN,nk);
  const groups=columns.map((left,core)=>({
   core,left,
   cols:second?[left]:[left,left.map(x=>x+halfN)],
   color:colors[core]
  }));
  const output=Array.from({length:n/halfN},(_,half)=>groups.map(g=>({
   range:g.cols[half],owner:g.core,color:g.color
  }))).flat();
  const activation=groups.map(g=>({range:g.left,owner:g.core,color:g.color}));
  return {m,k,n,k1,k0,groups,output,activation,swi,second,
   aName:second?'gmX2':'gmX1',wName:second?'W2':'W1',
   level:[11,12,20,21].includes(step)?'L0':'L1',
   kChunks:divide(k,[11,12,20,21].includes(step)?k0:k1)};
 }
 window.tilingMap={describe,slice};
})();
