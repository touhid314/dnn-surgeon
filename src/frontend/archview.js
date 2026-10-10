// Generic Archview reader: no model class names are needed to render a package.
let activeArchview=null,archviewKey=null;
const archviewHistory=[];
function drawArchviewGraph(graph,panel){
 const canvas=panel.graph;canvas.replaceChildren();
 const nodes=graph.nodes.map((n,i)=>({...n,x:n.x??i*260+16,y:n.y??16,w:n.width??220,h:n.height??90}));
 canvas.setAttribute('viewBox',`0 0 ${Math.max(...nodes.map(n=>n.x+n.w))+16} ${Math.max(...nodes.map(n=>n.y+n.h))+16}`);
 const markerId=canvas.id+'PortableArrow',defs=svg('defs'),marker=svg('marker',{id:markerId,markerWidth:8,markerHeight:8,viewBox:'0 0 8 8',refX:8,refY:4,orient:'auto'});marker.append(svg('path',{d:'M0,0 L8,4 L0,8 Z',fill:'#9ba6b9'}));defs.append(marker);canvas.append(defs);
 for(const e of graph.edges||[]){const a=nodes.find(n=>n.id===e.from),b=nodes.find(n=>n.id===e.to),path=svg('path',{d:architectureConnectionPath(a.x+a.w,a.y+a.h/2,b.x,b.y+b.h/2),class:'architecture-edge','marker-end':`url(#${markerId})`,'data-from':a.id,'data-to':b.id});canvas.append(path);appendConnectionShape(canvas,path,e.shape||a.outputShape);}
 for(const n of nodes){
  const group=architectureBlock({x:n.x,y:n.y,w:n.w,h:n.h,title:n.title||n.id,subtitle:n.description,formula:n.formula,io:n.role,classes:'popup-node clickable',attributes:{'data-node':n.id,'data-layout-column':n.x,role:'button',tabindex:0,'aria-label':n.title||n.id}});
  group.onclick=()=>openArchviewNode(n);group.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();group.onclick();}};canvas.append(group);
 }
 if(canvas.closest('dialog')?.open||panel===overviewPanel)compactArchitectureBlocks(canvas);
 for(const e of graph.edges||[])if(e.label){
  const path=[...canvas.querySelectorAll('path.architecture-edge')].find(p=>p.dataset.from===e.from&&p.dataset.to===e.to);
  if(!path)continue;const a=path.getPointAtLength(0),b=path.getPointAtLength(path.getTotalLength()),y=Math.min(a.y,b.y)-70;
  path.setAttribute('d',`M${a.x},${a.y} H${a.x+8} V${y} H${b.x-8} V${b.y} H${b.x}`);
  canvas.append(svg('text',{x:(a.x+b.x)/2,y:y+14,'text-anchor':'middle',class:'edge-label'},e.label));
 }
 arrangeConnectionLabels(canvas);
 panel.reset();
}
function archviewWeights(node,host){
 host.replaceChildren();const weights=node.weights||[];
 const heading=document.createElement('h3');heading.textContent=`Weights (${weights.length})`;host.append(heading);
 for(const t of weights){const row=document.createElement('div');row.className='tensor';const code=document.createElement('code');code.textContent=t.name;row.append(code);
  const info=document.createElement('p');info.textContent=`[${(t.shape||[]).join(' x ')}] ${t.dtype||''}`;row.append(info);
  if(t.file)for(const[label,page]of[['Matrix','safetensors.html'],['Plot','terrain.html']]){const a=document.createElement('a');a.textContent=label;a.href=link(page,t.name,t.file);row.append(a);}
  host.append(row);
 }
}
function openArchviewNode(node){
 $('detailTitle').textContent=node.title||node.id;$('detailInfo').textContent=node.description||'';$('layerPicker').hidden=true;$('blockFlow').replaceChildren();$('sourceDetails').hidden=true;archviewWeights(node,$('detailTensors'));
 archviewHistory.push(node);renderArchviewDetail();
}
function renderArchviewDetail(){
 const node=archviewHistory.at(-1),detail=node.detail||{},dialog=$('componentDialog');
 $('popupTitle').textContent=node.title||node.id;$('popupSubtitle').textContent=activeArchview.title||'';$('popupNote').textContent=detail.note||node.description||'';
 $('popupBack').hidden=archviewHistory.length<2;$('popupSource').textContent=node.source||'No native implementation source included.';$('popupSourceLocation').textContent='';
 $('neuronControls')?.remove();$('fundamentalToggle')?.remove();archviewWeights(node,$('popupWeights'));
 document.getElementById('archviewHtml')?.remove();$('popupPanel').hidden=!!detail.html;
 if(detail.html){
  const frame=document.createElement('iframe');frame.id='archviewHtml';frame.title=node.title||node.id;frame.setAttribute('sandbox','allow-scripts');frame.style.cssText='width:100%;height:65vh;border:0;background:#1e1e1e';
  frame.src=`/api/archviews/${encodeURIComponent(archviewKey)}/assets/${detail.html.split('/').map(encodeURIComponent).join('/')}`;$('popupPanel').after(frame);
 }
 if(!dialog.open)dialog.showModal();
 if(!detail.html){const graph=detail.graph?activeArchview.graphs[detail.graph]:{nodes:[{...node,id:'detail',detail:undefined}],edges:[]};drawArchviewGraph(graph,popupPanel);}
}
async function loadArchview(key){
 const response=await fetch(`/api/archviews/${encodeURIComponent(key)}/manifest`),doc=await response.json();if(!response.ok)throw Error(doc.detail);
 ++loadRequest;activeArchview=doc;archviewKey=key;archviewHistory.length=0;
 $('modelTitle').textContent=doc.title||key;$('config').textContent=JSON.stringify(doc,null,2);$('facts').replaceChildren();$('architectureCaption').textContent='Archview v1';$('genericModules').hidden=true;$('weightsLink').hidden=true;$('sourceDetails').hidden=true;
 drawArchviewGraph(doc.graphs[doc.root],overviewPanel);history.replaceState(null,'','architecture.html?'+new URLSearchParams({archview:key}));
 $('detailTitle').textContent='Select a block';$('detailInfo').textContent=doc.description||'';$('detailTensors').replaceChildren();
}
function exportNativeArchview(){
 const graphs={},moduleGraph=new Map();
 for(const m of data.implementation.modules||[]){
  const spec=blueprint(m.name),key='module:'+m.name;moduleGraph.set(m.name,key);
  graphs[key]={nodes:spec.nodes.map(n=>({id:n.id,title:n.label,description:n.sub,formula:n.formula,role:n.io,x:n.y,y:n.x,width:n.w,height:n.h,inputShape:n.shapes.input,outputShape:n.shapes.output,source:spec.source?.code,weights:data.tensors.filter(t=>n.parameterNames?n.parameterNames.includes(t.name):n.path&&(t.name===n.path||t.name.startsWith(n.path+'.'))),detail:{...(n.path?{graph:'module:'+n.path}:{}),note:spec.note}})),edges:spec.edges.map(e=>({...e,shape:spec.nodes.find(n=>n.id===e.from)?.shapes.output}))};
 }
 for(const g of Object.values(graphs))for(const n of g.nodes)if(n.detail.graph&&!graphs[n.detail.graph])delete n.detail.graph;
 for(const stage of $('architectureGraph').querySelectorAll('.decoder-layer')){
  const id=stage.dataset.block,path=id.startsWith('vision-')?'model.visual.blocks.'+id.slice(7):(data.config.model_type==='qwen3_5'?'model.language_model':'model')+'.layers.'+id.slice(8),parts=[...stage.querySelectorAll('.component-atom')];
  const nodes=parts.map((part,i)=>{const name=part.dataset.component,m=nativeModule(name),source=m&&data.implementation.classes[m.class];return {id:'part'+i,title:part.querySelector('text').textContent,description:source?.name,outputShape:part.dataset.outputShape,detail:{graph:moduleGraph.get(name)},weights:data.tensors.filter(t=>t.name.startsWith(name+'.')),x:80+i*240,y:100};});
  nodes.unshift({id:'input',title:'Input',role:'input',x:0,y:100,width:65,outputShape:stage.dataset.inputShape});nodes.push({id:'output',title:'Output',role:'output',x:1300,y:100,width:80});
  nodes.splice(3,0,{id:'add1',title:'Add',formula:String.raw`u=x+F(x)`,x:620,y:100,width:100});nodes.splice(6,0,{id:'add2',title:'Add',formula:String.raw`y=u+G(u)`,x:1200,y:100,width:100});
  nodes.forEach((n,i)=>n.x=i*260+16);
  const edges=nodes.slice(1).map((n,i)=>({from:nodes[i].id,to:n.id,shape:stage.dataset.outputShape}));edges.push({from:'input',to:'add1',label:'Identity skip',shape:stage.dataset.inputShape},{from:'add1',to:'add2',label:'Identity skip',shape:stage.dataset.outputShape});
  graphs[moduleGraph.get(path)]={nodes,edges};
 }
 const root=$('architectureGraph'),nodes=[];
 for(const stage of root.querySelectorAll(':scope>.architecture-stage')){
  const r=stage.querySelector('rect').getBBox(),matrix=root.getCTM().inverse().multiply(stage.getCTM()),p=new DOMPoint(r.x,r.y).matrixTransform(matrix),id=stage.dataset.block;
  let path;if(id.startsWith('decoder-'))path=(data.config.model_type==='qwen3_5'?'model.language_model':'model')+'.layers.'+id.slice(8);else if(id.startsWith('vision-'))path='model.visual.blocks.'+id.slice(7);else path=({embedding:(data.config.model_type==='qwen3_5'?'model.language_model':'model')+'.embed_tokens',patches:'model.visual.patch_embed',merger:'model.visual.merger',norm:(data.config.model_type==='qwen3_5'?'model.language_model':'model')+'.norm',head:'lm_head'})[id];
  // Decoder/vision containers get a reusable graph of their real immediate children.
  if(path&&!moduleGraph.has(path))continue;
  const module=path&&nativeModule(path),source=module&&data.implementation.classes[module.class];
  nodes.push({id,title:stage.querySelector('.stage-title').textContent,description:stage.querySelector('.stage-subtitle')?.textContent,role:stage.dataset.blockRole,x:p.x,y:p.y,width:r.width,height:r.height,inputShape:stage.dataset.inputShape,outputShape:stage.dataset.outputShape,weights:path?data.tensors.filter(t=>t.name.startsWith(path+'.')):[],source:source?.code,detail:path?{graph:moduleGraph.get(path)}:{}});
 }
 const edges=[];for(const lane of ['vision','text']){const row=nodes.filter(n=>(['pixels','patches','merger'].includes(n.id)||n.id.startsWith('vision-'))===(lane==='vision')).sort((a,b)=>a.x-b.x);for(let i=1;i<row.length;i++)edges.push({from:row[i-1].id,to:row[i].id,shape:row[i-1].outputShape});}
 if(nodes.some(n=>n.id==='merger'))edges.push({from:'merger',to:'merge',shape:nodes.find(n=>n.id==='merger').outputShape});
 graphs.overview={nodes,edges};return {format:'archview',version:1,title:data.model_name,root:'overview',graphs};
}
const directory=document.createElement('input');directory.type='file';directory.webkitdirectory=true;directory.multiple=true;directory.hidden=true;document.body.append(directory);
directory.onchange=async()=>{try{const form=new FormData();for(const file of directory.files)form.append('files',file,file.webkitRelativePath);const response=await fetch('/api/archviews/import',{method:'POST',body:form}),result=await response.json();if(!response.ok)throw Error(result.detail);await loadArchview(result.id);await addArchviewOptions();$('fileSelect').value='archview:'+result.id;}catch(e){$('error').hidden=false;$('error').textContent=e.message;}finally{directory.value='';}};
async function addArchviewOptions(){if(!$('fileSelect').options.length){const native=await(await fetch('/api/safetensors/files')).json();for(const item of native.files||[]){const option=document.createElement('option');option.value=item.path;option.textContent=item.path;$('fileSelect').append(option);}}const response=await fetch('/api/archviews'),result=await response.json();for(const item of result.archviews){if([...$('fileSelect').options].some(o=>o.value==='archview:'+item.id))continue;const option=document.createElement('option');option.value='archview:'+item.id;option.textContent=item.title+' (Archview)';$('fileSelect').append(option);}}
document.getElementById('openArchview').onclick=()=>directory.click();
document.getElementById('exportArchview').onclick=async()=>{try{
 const response=activeArchview?await fetch(`/api/archviews/${encodeURIComponent(archviewKey)}/download`):await fetch('/api/archviews/export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({document:exportNativeArchview()})});if(!response.ok)throw Error((await response.json()).detail);
 const url=URL.createObjectURL(await response.blob()),a=document.createElement('a');a.href=url;a.download='architecture.archview.zip';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}catch(e){$('error').hidden=false;$('error').textContent=e.message;}};
const originalLoad=load;load=async file=>{if(file.startsWith('archview:'))return loadArchview(file.slice(9));activeArchview=null;document.getElementById('archviewHtml')?.remove();$('weightsLink').hidden=false;$('popupPanel').hidden=false;return originalLoad(file);};
const originalBack=$('popupBack').onclick;$('popupBack').onclick=()=>{if(activeArchview){archviewHistory.pop();renderArchviewDetail();}else originalBack();};
const initialArchview=new URLSearchParams(location.search).get('archview');
addArchviewOptions().then(async()=>{if(initialArchview){await loadArchview(initialArchview);$('fileSelect').value='archview:'+initialArchview;}}).catch(e=>{$('error').hidden=false;$('error').textContent=e.message;});
