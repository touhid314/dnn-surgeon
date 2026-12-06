// All neuron indices are represented. Inspect incident edges with exact checkpoint values.
function drawCompleteNeuronNetwork(entry,layers,links,graph){
 const biasLabel=attrs=>attrs?(attrs.bias===true?'bias':attrs.bias===false?'no bias':'bias unknown'):'';
 const gated=layers.length===5,spacing=24;
 const height=(gated?4:layers.length)*200+80;
 const width=Math.max(1100,...layers.map(l=>l[1]*spacing+180),gated?(layers[1][1]+layers[2][1])*spacing+260:0);
 graph.setAttribute('viewBox',`0 0 ${width} ${height}`);
 const points=layers.map(([name,count],k)=>Array.from({length:count},(_,i)=>({x:90+i*spacing,y:200+k*200,index:i})));
 // Gate and up projections are parallel, independently parameterized branches.
 if(gated){points[2].forEach(p=>{p.x+=layers[1][1]*spacing+80;p.y=400;});points[3].forEach(p=>p.y=600);points[4].forEach(p=>p.y=800);}
 const edges=svg('g',{'data-neuron-edges':true});graph.append(edges);
 const controls=document.createElement('div');controls.id='neuronControls';controls.className='zoom-toolbar';
 const select=document.createElement('select');select.setAttribute('aria-label','Neuron layer');
 layers.forEach(([name,count,attrs],k)=>{const option=document.createElement('option');option.value=k;option.textContent=`${name} (${count})${attrs?' / '+biasLabel(attrs):''}`;select.append(option);});
 select.value=layers.length-1;
 const index=document.createElement('input');index.type='number';index.min=0;index.value=0;index.style.width='90px';index.setAttribute('aria-label','Neuron index');
 const inspect=document.createElement('button');inspect.textContent='Inspect neuron';inspect.type='button';
 const status=document.createElement('span');status.setAttribute('role','status');
 controls.append(select,index,inspect,status);$('popupPanel').prepend(controls);
 const details=document.createElement('div');details.id='connectionDetails';details.setAttribute('role','status');details.hidden=true;details.style.whiteSpace='pre-wrap';details.style.flexBasis='100%';controls.append(details);
 let selectedEdge;
 function selectEdge(edge){
  if(selectedEdge)selectedEdge.setAttribute('stroke-width','.7');
  selectedEdge=edge;edge.setAttribute('stroke-width','2');details.hidden=false;
  details.textContent=edge.dataset.weightPath?`${edge.dataset.weightPath}\nW[${edge.dataset.weightRow}, ${edge.dataset.weightCol}] = ${edge.dataset.weightValue??'Loading…'}${edge.dataset.weightHex?'\nRaw bytes: '+edge.dataset.weightHex:''}`:edge.getAttribute('aria-label');
 }
 const circles=[];
 points.forEach((list,k)=>{
  graph.append(svg('text',{x:list[0].x-65,y:list[0].y-40,fill:'#ddd','font-size':14},`${layers[k][0]} (${list.length})`));
  if(layers[k][2])graph.append(svg('text',{x:list[0].x-65,y:list[0].y-20,fill:'#dbb18b','font-size':12,'data-layer-bias':k},biasLabel(layers[k][2])));
  const group=svg('g',{'data-neuron-layer':k});graph.append(group);
  for(const p of list){
   const neuron=svg('g',{role:'button',tabindex:0,'aria-label':`${layers[k][0]} neuron ${p.index}`,'data-neuron-index':p.index});
   const circle=svg('circle',{cx:p.x,cy:p.y,r:9,fill:k===0?'#30483d':k===layers.length-1?'#524131':'#303947',stroke:'#b2bac6'});
   neuron.append(circle,svg('text',{x:p.x,y:p.y+3,'text-anchor':'middle',fill:'#ddd','font-size':8,'pointer-events':'none'},String(p.index)));
   neuron.onclick=()=>choose(k,p.index);neuron.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();choose(k,p.index);}};
   group.append(neuron);circles.push(circle);
  }
 });
 let request=0,selectedCircle;
 function weightPath(from,to){
  return links.find(link=>link[0]===from&&link[1]===to)?.[3];
 }
 const weightOffsets=(from,to)=>links.find(link=>link[0]===from&&link[1]===to)?.[4]||{};
 async function choose(k,neuronIndex){
  if(!Number.isSafeInteger(neuronIndex)||neuronIndex<0||neuronIndex>=layers[k][1]){status.textContent='Enter an index within this layer.';return;}
  const ticket=++request;select.value=k;index.value=neuronIndex;index.max=layers[k][1]-1;
  if(selectedCircle)selectedCircle.setAttribute('stroke','#b2bac6');
  selectedCircle=graph.querySelector(`[data-neuron-layer="${k}"] [data-neuron-index="${neuronIndex}"] circle`);selectedCircle.setAttribute('stroke','#fff');
  edges.replaceChildren();selectedEdge=null;details.hidden=true;details.textContent='';const weights=[];
  for(const[from,to,mode]of links){
   if(from!==k&&to!==k)continue;
   const others=points[from===k?to:from];
   for(const other of others){
    if(mode==='element'&&other.index!==neuronIndex)continue;
    const a=from===k?points[k][neuronIndex]:other,b=to===k?points[k][neuronIndex]:other;
    const offsets=weightOffsets(from,to),weightRow=b.index+(offsets.rowOffset||0),weightCol=a.index+(offsets.colOffset||0);
    const edge=svg('path',{d:`M${a.x},${a.y+9} L${b.x},${b.y-9}`,stroke:mode?'#dbb18b':'#8493ab','stroke-width':.7,opacity:.65,fill:'none','data-weight-row':weightRow,'data-weight-col':weightCol});
    edge.setAttribute('role','button');edge.setAttribute('tabindex','0');edge.setAttribute('aria-label',mode?`Element-wise product at index ${a.index}`:`Inspect weight W[${b.index}, ${a.index}]`);edge.style.cursor='pointer';
    if(!mode)edge.dataset.weightPath=weightPath(from,to);
    edge.onclick=()=>selectEdge(edge);edge.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();selectEdge(edge);}};
    edges.append(edge);
    if(!mode)weights.push({path:weightPath(from,to),row:weightRow,col:weightCol,edge});
   }
  }
  status.textContent=`${edges.children.length.toLocaleString()} connections; loading exact weights…`;
  const jobs=[];
  for(const[from,to,mode]of links){
   if(mode||from!==k&&to!==k)continue;
   const path=weightPath(from,to),tensor=data.tensors.find(t=>t.name===path);
   if(!tensor)continue;
   const outputSelected=to===k,count=layers[outputSelected?from:to][1];
   for(let start=0;start<count;start+=128)jobs.push(async()=>{
    const offsets=weightOffsets(from,to);
    const params=new URLSearchParams({file:tensor.file||selectedFile,name:path,row:(outputSelected?neuronIndex:start)+(offsets.rowOffset||0),col:(outputSelected?start:neuronIndex)+(offsets.colOffset||0),rows:outputSelected?1:Math.min(128,count-start),cols:outputSelected?Math.min(128,count-start):1,flatten:true});
    const response=await fetch('/api/safetensors/matrix?'+params);const result=await response.json();if(!response.ok)throw Error(result.detail);
    if(ticket!==request||!graph.isConnected)return;
    for(const row of result.cells)for(const cell of row){const w=weights.find(w=>w.path===path&&w.row===cell.coordinates.at(-2)&&w.col===cell.coordinates.at(-1));if(!w)continue;
     w.edge.dataset.weightValue=cell.value;w.edge.dataset.weightHex=cell.hex;w.edge.setAttribute('stroke',Number(cell.value)<0?'#dbb18b':'#9ed5b6');if(selectedEdge===w.edge)selectEdge(w.edge);
    }
   });
  }
  for(const[from,to,mode]of links){
   if(mode||to!==k)continue;
   const biasPath=weightPath(from,to).replace(/\.weight$/,'.bias'),bias=data.tensors.find(t=>t.name===biasPath);
   if(layers[k][2]?.bias===false)continue;
   if(!bias)continue;
   jobs.push(async()=>{
    const response=await fetch('/api/safetensors/matrix?'+new URLSearchParams({file:bias.file||selectedFile,name:biasPath,row:0,col:neuronIndex+(weightOffsets(from,to).rowOffset||0),rows:1,cols:1}));
    const result=await response.json();if(!response.ok)throw Error(result.detail);if(ticket!==request)return;
    const node=selectedCircle.parentNode;let title=node.querySelector('title');if(!title){title=svg('title');node.append(title);}
    title.textContent=`${layers[k][0]} neuron ${neuronIndex}\nBias = ${result.cells[0][0].value}`;
   });
  }
  try{let next=0;await Promise.all(Array.from({length:Math.min(4,jobs.length)},async()=>{while(next<jobs.length){if(ticket!==request)return;await jobs[next++]();}}));if(ticket===request)status.textContent=`${edges.children.length.toLocaleString()} connections · exact weights loaded (click a line)`;}catch(error){if(ticket===request)status.textContent=error.message;}
 }
 select.onchange=()=>{index.max=layers[Number(select.value)][1]-1;index.value=0;};
 inspect.onclick=()=>{const k=Number(select.value),n=Number(index.value);choose(k,n);const point=points[k][n];if(point){const box=graph.getBoundingClientRect();popupPanel.viewport.scrollTop=point.y/height*box.height-150;popupPanel.viewport.scrollLeft=point.x/width*box.width-150;}};
 index.onkeydown=e=>{if(e.key==='Enter')inspect.click();};
 $('popupNote').textContent=`All ${points.reduce((sum,p)=>sum+p.length,0).toLocaleString()} neurons are shown, including every hidden branch. Layers flow top to bottom; each layer is a horizontal neuron row. Shift + wheel scrolls across neurons, or jump to any neuron. Select a neuron to show every incoming and outgoing connection; click a line for its exact saved weight. Dense layers are fully connected; element-wise branches connect matching indices.`;
 choose(layers.length-1,0);
}
