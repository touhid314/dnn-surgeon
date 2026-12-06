const popupPanel=new ArchitecturePanel($('popupPanel'),{graphId:'popupGraph',label:'Component architecture',controlPrefix:'popup'});

const popupHistory=[];
function nativeModule(path){return data.implementation.modules?.find(m=>m.name===path);}
function blueprint(path,options={}){
 const graph=activeArchview?.graphs['module:'+path];
 const recipe=options.residual?graph?.residualRecipe:graph?.variants?.[options.inputShape]||graph?.recipe;
 if(!recipe)throw Error('This Archview has no saved diagram for '+path);
 return structuredClone(recipe);
}
function drawPopup(spec){
 const graph=$('popupGraph');graph.replaceChildren();
 graph.layoutDefinition={nodes:spec.nodes.map(n=>({id:n.id,column:n.x,inputShape:n.shapes?.input,outputShape:n.shapes?.output})),edges:spec.edges,layout:spec.layout};
 // Swap the flow axes while keeping every block and its labels upright.
 const minX=Math.min(...spec.nodes.map(n=>n.x));
 const columns=[...new Set(spec.nodes.map(n=>n.y))].sort((a,b)=>a-b),positions=new Map();let columnX=30;
 for(const column of columns){positions.set(column,columnX);columnX+=Math.max(...spec.nodes.filter(n=>n.y===column).map(n=>n.w))+150;}
 spec.nodes=spec.nodes.map(n=>({...n,x:positions.get(n.y),y:30+(n.x-minX)*.65}));
 spec.width=Math.max(...spec.nodes.map(n=>n.x+n.w))+30;spec.height=Math.max(...spec.nodes.map(n=>n.y+n.h))+30;
 graph.setAttribute('viewBox',`0 0 ${spec.width} ${spec.height}`);
 const defs=svg('defs'),marker=svg('marker',{id:'popupArrow',markerWidth:8,markerHeight:8,viewBox:'0 0 8 8',refX:8,refY:4,orient:'auto'});marker.append(svg('path',{d:'M0,0 L8,4 L0,8 Z',fill:'#8796bd'}));defs.append(marker);graph.append(defs);
 for(const e of spec.edges){const a=spec.nodes.find(n=>n.id===e.from),b=spec.nodes.find(n=>n.id===e.to);const ax=a.x+a.w,ay=a.y+a.h/2,bx=b.x,by=b.y+b.h/2;const p=svg('path',{d:architectureConnectionPath(ax,ay,bx,by),class:'architecture-edge','marker-end':'url(#popupArrow)','data-from':e.from,'data-to':e.to});graph.append(p);const shape=e.shape||a.shapes.output;appendConnectionShape(graph,p,shape);if(e.label)graph.append(svg('text',{x:(ax+bx)/2+10,y:(ay+by)/2,class:'edge-label'},e.label));}
 for(const n of spec.nodes){const fundamental=fundamentalKind(n),clickable=(n.path && nativeModule(n.path))||fundamental;const g=architectureBlock({x:n.x,y:n.y,w:n.w,h:n.h,title:n.label,subtitle:n.sub,formula:n.formula,io:n.io,titleY:27,subtitleY:48,classes:'popup-node'+(clickable?' clickable':''),attributes:{'data-node':n.id,'data-layout-column':n.x,...(clickable?{role:'button',tabindex:0,'aria-label':'Expand '+n.label}:{})}});appendShapeLabels(g,n.x,n.y+68,n.w,n.shapes,7);if(clickable){g.onclick=()=>{const parent=popupHistory.at(-1);openComponent(n.label,n.path||parent.path,n.parameterNames||(n.path?[n.path]:[]),{inputShape:n.shapes.input,outputShape:n.shapes.output,operationLabel:n.label,operationDescription:n.sub,...(fundamental?{fundamental,formula:n.formula,vision:spec.vision===true}:{}) ,...n.detailOptions},true);};g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();g.onclick();}};}graph.append(g);}
}
function openComponent(title,path,prefixes=[path],options={},nested=false){
 $('layerPicker').hidden=true;$('blockFlow').replaceChildren();$('detailTitle').textContent=title;
 const selectedModule=nativeModule(path),selectedType=selectedModule&&data.implementation.classes[selectedModule.class]?.name;
 $('detailInfo').textContent=options.residual?'Identity shortcut with element-wise addition.':`${selectedType || 'Component'} - ${path}`;
 showTensors(data.tensors.filter(t=>prefixes.some(p=>t.name===p||t.name.startsWith(p+'.'))));showSource(path);
 document.querySelectorAll('.component-atom').forEach(node=>node.classList.toggle('selected',node.dataset.component===path));
 if(!nested)popupHistory.length=0;popupHistory.push({title,path,prefixes,options});renderComponentPopup();
 const dialog=$('componentDialog');if(!dialog.open){dialog.showModal();if(!options.html)finishComponentLayout();}popupPanel.reset();
}
function finishComponentLayout(){
 const graph=$('popupGraph');
 compactArchitectureBlocks(graph);
 if(graph.layoutDefinition)layoutArchitectureGraph(graph.layoutDefinition,popupPanel);
}
function renderComponentPopup(){
 const entry=popupHistory.at(-1),spec=blueprint(entry.path,entry.options);
 $('popupTitle').textContent=entry.title;$('popupSubtitle').textContent=entry.path;$('popupNote').textContent=spec.note;
 $('popupSourceLocation').textContent=spec.source?`${spec.source.file}:${spec.source.line}`:'';$('popupSource').textContent=spec.source?.code || 'This is a functional addition, not a separately parameterized module.';
 $('popupBack').hidden=popupHistory.length<2;
 $('neuronControls')?.remove();$('fundamentalToggle')?.remove();
 document.getElementById('archviewHtml')?.remove();$('popupPanel').hidden=false;
 $('popupGraph').layoutDefinition=null;popupPanel.setFlowDirection('vertical');
 const isLinear=spec.source?.name==='Linear',isMLP=!!spec.neurons && !isLinear;
 if(entry.options.html){showArchviewHtml(entry.options.html,entry.title);}
 else if(entry.options.fundamental||isLinear||['Conv1d','Conv2d','Conv3d','Embedding'].includes(spec.source?.name))drawFundamental(entry,spec);else drawPopup(spec);
 if(isMLP&&!entry.options.fundamental){
  const button=document.createElement('button');button.id='fundamentalToggle';button.className='secondary';button.textContent='Inspect individual neurons';
  button.onclick=()=>openComponent(entry.title+' neurons',entry.path,entry.prefixes,{...entry.options,fundamental:'neurons'},true);$('popupPanel').prepend(button);
 }
 $('popupWeights').replaceChildren();
 const ts=data.tensors.filter(t=>entry.prefixes.some(p=>t.name===p||t.name.startsWith(p+'.')));
 const heading=document.createElement('h3');heading.textContent=`Weights (${ts.length})`;$('popupWeights').append(heading);
 for(const t of ts){const row=document.createElement('div');row.className='tensor';const code=document.createElement('code');code.textContent=t.name;const meta=document.createElement('p');meta.textContent=`[${t.shape.join(' x ')}] ${t.dtype}`;row.append(code,meta);for(const[label,page]of[['Matrix','safetensors.html'],['3D terrain','terrain.html']]){const a=document.createElement('a');a.textContent=label;a.href=link(page,t.name,t.file);row.append(a);}$('popupWeights').append(row);}
 if($('componentDialog').open&&!entry.options.html)finishComponentLayout();
 $('componentDialog').scrollTop=0;const content=$('componentDialog').querySelector('.window-content');if(content)content.scrollTop=0;popupPanel.reset();
}
$('popupClose').onclick=()=>$('componentDialog').close();
$('popupBack').onclick=()=>{popupHistory.pop();renderComponentPopup();};
$('componentDialog').addEventListener('click',e=>{if(e.target!==$('componentDialog'))return;const r=e.target.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.target.close();});

if(typeof data!=='undefined' && data)resetArchitectureZoom();
