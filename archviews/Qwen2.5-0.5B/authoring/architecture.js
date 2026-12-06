const $=id=>document.getElementById(id);
const SVG='http://www.w3.org/2000/svg';
let data,selectedFile,loadRequest=0;
let suppressComponentPopup=false;
const fmt=n=>Number(n).toLocaleString();
function link(page,tensor,file=selectedFile){return page+'?'+new URLSearchParams({file,...(tensor?{tensor}:{})});}
function svg(tag,attrs={},text){const n=document.createElementNS(SVG,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n;}
const overviewPanel=new ArchitecturePanel($('overviewPanel'),{graphId:'architectureGraph',label:'Overall model architecture'});
function resetArchitectureZoom(){overviewPanel.reset();}
function connect(x1,y1,x2,y2,label){const path=svg('path',{d:architectureConnectionPath(x1,y1,x2,y2),class:'architecture-edge','marker-end':'url(#architectureArrow)'});$('architectureGraph').append(path);const source=[...$('architectureGraph').querySelectorAll('.architecture-stage')].find(g=>{const r=g.querySelector('rect');return Math.abs(Number(r.getAttribute('x'))+Number(r.getAttribute('width'))-x1)<1&&y1>=+r.getAttribute('y')&&y1<=+r.getAttribute('y')+(+r.getAttribute('height'));});appendConnectionShape($('architectureGraph'),path,source?.dataset.outputShape);if(label)$('architectureGraph').append(svg('text',{x:(x1+x2)/2+12,y:(y1+y2)/2-8,class:'edge-label'},label));}
function stage(id,x,y,w,h,title,subtitle,action,kind=''){
 const g=architectureBlock({x,y,w,h,title,subtitle,classes:'architecture-stage '+kind,io:['input','pixels'].includes(id)?'input':id==='logits'?'output':undefined,attributes:{'data-block':id,role:'button',tabindex:0,'aria-label':title}});
 if(action){g.onclick=()=>{document.querySelectorAll('.architecture-stage').forEach(n=>n.classList.remove('selected'));g.classList.add('selected');action();};g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();g.onclick();}};}
 g.dataset.layoutColumn=x;g.dataset.layoutLane=['pixels','patches','merger'].includes(id)||id.startsWith('vision-')?'vision':'text';$('architectureGraph').append(g);appendShapeLabels(g,x,y+55,w,overviewShapes(id));return g;
}
function showSource(prefix){
 const modules=data.implementation.modules || [];
 const m=modules.find(m=>m.name===prefix);
 const source=m&&data.implementation.classes[m.class];
 $('sourceDetails').hidden=!source;$('sourceLocation').textContent=source?`${source.file}:${source.line}`:'';$('forwardSource').textContent=source?.code || '';
}
function showTensors(tensors){
 $('detailTensors').replaceChildren();
 const heading=document.createElement('h3');heading.textContent=`Saved weights (${tensors.length})`;$('detailTensors').append(heading);
 if(!tensors.length){const p=document.createElement('p');p.className='muted';p.textContent='This component has no separately saved weights.';$('detailTensors').append(p);}
 for(const t of tensors){const row=document.createElement('div');row.className='tensor';const name=document.createElement('code');name.textContent=t.name;const meta=document.createElement('p');meta.textContent=`[${t.shape.join(' x ')}] ${t.dtype}`;row.append(name,meta);for(const[label,page]of[['Matrix','safetensors.html'],['3D terrain','terrain.html']]){const a=document.createElement('a');a.textContent=label;a.href=link(page,t.name,t.file);row.append(a);}$('detailTensors').append(row);}
}
function inspectBlock(title,description,prefixes=[],sourcePrefix=prefixes[0]){
 $('layerPicker').hidden=true;$('blockFlow').replaceChildren();$('detailTitle').textContent=title;$('detailInfo').textContent=description;
 showTensors(data.tensors.filter(t=>prefixes.some(p=>t.name===p||t.name.startsWith(p+'.'))));showSource(sourcePrefix);
 if(!suppressComponentPopup && data.implementation.modules?.some(m=>m.name===sourcePrefix))openComponent(title,sourcePrefix,prefixes);
}
function inspectLayer(component){
 $('detailTitle').textContent=component.name.split('.').slice(-2).join(' ');$('detailInfo').textContent=component.kind+' - two pre-norm identity residuals, added element-wise. No residual projection or learned skip scale.';
 showTensors(component.tensors);showSource(component.name);$('blockFlow').replaceChildren();
 const text=data.config.text_config || data.config;
 const parts=component.name.includes('.visual.')?['u = x + Attention(LayerNorm(x))',`y = u + MLP(LayerNorm(u)) - ${activation(data.config.vision_config?.hidden_act)}`]:[`u = x + ${component.kind.includes('Linear')?'GatedDeltaNet':'Attention'}(RMSNorm(x))`,`y = u + MLP(RMSNorm(u)) - ${activation(text.hidden_act)}`];
 for(const label of parts){const span=document.createElement('span');span.textContent=label;$('blockFlow').append(span);}
}
function inspectStack(title,components){
 $('layerPicker').hidden=false;$('layerSelect').replaceChildren();
 for(const c of components){const o=document.createElement('option');o.value=c.name;o.textContent=c.name.split('.').slice(-2).join(' ')+' - '+c.kind;$('layerSelect').append(o);}
 $('layerSelect').onchange=()=>inspectLayer(components.find(c=>c.name===$('layerSelect').value));
 if(components.length)inspectLayer(components[0]);else inspectBlock(title,'No saved layer tensors.');
}
function activation(name){return name?.includes('gelu')?'GELU':name==='silu'?'SiLU':name || 'activation';}
function residualBlock(id,x,y,w,h,title,mixer,norm,act,component,vision){
 const group=stage(id,x,y,w,h,title,mixer,()=>{if(component){$('layerPicker').hidden=true;inspectLayer(component);}},vision?'vision-stack decoder-layer':'stack decoder-layer');
 group.dataset.residualType='pre-norm-identity-add';
 const rowY=y+115;
 function path(d,skip=false){const p=svg('path',{d,class:skip?'residual-skip':'block-main-path','marker-end':skip?'url(#residualArrow)':'url(#architectureArrow)'});group.append(p);appendConnectionShape(group,p,overviewShapes(id).output,5.5);return p;}
 function atom(px,width,label,modulePath){
  const node=svg('g',{class:'component-atom',role:'button',tabindex:0,'aria-label':title+' '+label,'data-component':modulePath});
  node.append(svg('rect',{x:px,y:rowY-23,width,height:46,rx:5,class:'inner-stage'}));
  node.append(svg('text',{x:px+width/2,y:rowY-7,'text-anchor':'middle',class:'residual-op-label'},label));
  node.onclick=e=>{e.stopPropagation();openComponent(label,modulePath,[modulePath]);};
  node.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();e.stopPropagation();node.onclick(e);}};
  group.append(node);appendShapeLabels(node,px,rowY+5,width,moduleShapes(modulePath),5.5);
 }
 let prior=x;
 for(const [i,index] of ['attention','mlp'].entries()){
  const branch=x+16+i*290,normX=branch+18,opX=normX+80,sumX=branch+265;
  path(`M${prior},${rowY} H${normX-4}`);
  atom(normX,68,norm,component.name+'.'+(vision?(i?'norm2':'norm1'):(i?'post_attention_layernorm':'input_layernorm')));
  path(`M${normX+68},${rowY} H${opX-4}`);
  atom(opX,140,i?`MLP (${act})`:mixer==='Gated DeltaNet'?'DeltaNet':mixer,component.name+'.'+(i?'mlp':vision?'attn':component.kind.includes('Linear')?'linear_attn':'self_attn'));
  path(`M${opX+140},${rowY} H${sumX-10}`);
  group.append(svg('circle',{cx:branch,cy:rowY,r:2.7,class:'branch-dot'}));
  const skipY=i?rowY+40:rowY-40;
  const skip=path(`M${branch},${rowY} V${skipY} H${sumX} V${rowY+(i?10:-10)}`,true);skip.dataset.residual=index;skip.append(svg('title',{},'Identity skip: unchanged hidden state; element-wise addition.'));
  group.append(svg('text',{x:(branch+sumX)/2,y:skipY+14,'text-anchor':'middle',class:'skip-label'},'identity skip'));
  const sum=svg('g',{role:'button',tabindex:0,class:'residual-addition','aria-label':title+' '+index+' residual addition'});
  sum.append(svg('circle',{cx:sumX,cy:rowY,r:10,class:'sum-node','data-sum':index}));sum.append(svg('text',{x:sumX,y:rowY+4,'text-anchor':'middle',class:'sum-label'},'+'));
  sum.onclick=e=>{e.stopPropagation();openComponent('Identity residual addition',component.name,[],{residual:true});};sum.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();sum.onclick(e);}};
  group.append(sum);appendShapeLabels(sum,sumX-10,rowY+3,20,overviewShapes(id),3);prior=sumX+10;
 }
 path(`M${prior},${rowY} H${x+w}`);
}
function renderArchitecture(){
 const graph=$('architectureGraph');graph.replaceChildren();$('genericModules').replaceChildren();$('genericModules').hidden=true;
 const config=data.config,c=config.text_config || config;
 const native=data.implementation.available;
 const supported=native&&['qwen2','qwen3','qwen3_5'].includes(config.model_type);
 $('architectureCaption').textContent=native?`${data.implementation.class} - ${data.implementation.version} - Shapes: B = batch, T = text tokens, N = packed vision tokens`:'Saved model components';
 if(!supported){graph.hidden=true;$('genericModules').hidden=false;for(const component of data.components){const b=document.createElement('button');b.className='component';const title=document.createElement('strong');title.textContent=component.name;const meta=document.createElement('span');meta.textContent=component.kind;b.append(title,meta);const shapes=moduleShapes(component.name),shapeText=document.createElement('small');shapeText.className='component-shapes';for(const key of ['input','output']){const label=document.createElement('span');label.className='shape-'+key;label.textContent=`${key==='input'?'in':'out'}: ${shapes[key]}`;shapeText.append(label);}b.append(shapeText);b.onclick=()=>inspectBlock(component.name,component.kind,[component.name]);$('genericModules').append(b);}if(data.components.length){suppressComponentPopup=true;inspectBlock(data.components[0].name,data.components[0].kind,[data.components[0].name]);suppressComponentPopup=false;}return;}
 graph.hidden=false;const vision=!!config.vision_config,ty=vision?350:45,cy=ty+115,blockW=600,blockH=190,gap=40,firstX=900;
 const endX=firstX+c.num_hidden_layers*(blockW+gap)-gap;
 graph.setAttribute('viewBox',`0 0 ${endX+1000} ${vision?570:265}`);
 const defs=svg('defs');for(const [id,color] of [['architectureArrow','#8d98bf'],['residualArrow','#586bd2']]){const marker=svg('marker',{id,markerWidth:8,markerHeight:8,viewBox:'0 0 8 8',refX:8,refY:4,orient:'auto'});marker.append(svg('path',{d:'M0,0 L8,4 L0,8 Z',fill:color}));defs.append(marker);}graph.append(defs);
 const prefix=config.model_type==='qwen3_5'?'model.language_model':'model',types=c.layer_types || Array(c.num_hidden_layers).fill('full_attention');
 const layerComponents=data.components.filter(t=>t.name.startsWith(prefix+'.layers.'));
 graph.append(svg('text',{x:30,y:ty-12,class:'lane-label'},'TEXT'));
 stage('input',30,cy-40,180,80,'Token IDs','Text input',()=>inspectBlock('Token IDs','Input sequence; converted to embeddings.'));
 connect(210,cy,250,cy);
 const embedding=stage('embedding',250,cy-40,300,80,'Token embedding',`${fmt(c.vocab_size)} vocabulary x ${fmt(c.hidden_size)} hidden`,()=>inspectBlock('Token embedding','Maps each token to a hidden vector.',[prefix+'.embed_tokens']));
 connect(550,cy,590,cy);
 stage('merge',590,cy-40,270,80,vision?'Text + visual embeddings':'Hidden states',`${fmt(c.hidden_size)} channels`,()=>inspectBlock('Input embeddings',vision?'Visual embeddings replace image/video placeholder positions in the token sequence.':'Embedding vectors enter the decoder stack.'),'junction');
 connect(860,cy,firstX,cy);
 for(let i=0;i<c.num_hidden_layers;i++){
  const x=firstX+i*(blockW+gap),component=layerComponents.find(t=>t.name===`${prefix}.layers.${i}`);
  if(i)connect(x-gap,cy,x,cy);
  residualBlock('decoder-'+i,x,ty,blockW,blockH,`Decoder ${i}`,types[i]==='linear_attention'?'Gated DeltaNet':'Self-attention','RMSNorm',activation(c.hidden_act),component,false);
 }
 connect(endX,cy,endX+40,cy);
 stage('norm',endX+40,cy-40,240,80,'Final RMSNorm',`${fmt(c.hidden_size)} channels`,()=>inspectBlock('Final RMSNorm','Normalizes decoder output.',[prefix+'.norm']));
 connect(endX+280,cy,endX+320,cy);
 const tied=c.tie_word_embeddings || config.tie_word_embeddings;
 stage('head',endX+320,cy-40,340,80,'Output projection',tied?'Shares token embedding weights':`${fmt(c.hidden_size)} hidden to ${fmt(c.vocab_size)} logits`,()=>inspectBlock('Output projection',tied?'The vocabulary projection shares the token embedding weights.':'Projects hidden states to vocabulary scores.',tied?[prefix+'.embed_tokens']:['lm_head'],'lm_head'));
 connect(endX+660,cy,endX+700,cy);
 stage('logits',endX+700,cy-40,240,80,'Logits','Model output',()=>inspectBlock('Logits','Output tensor of vocabulary scores.'));
 if(vision){
  const v=config.vision_config,vy=40,vcy=vy+115,vfirst=590,vend=vfirst+v.depth*(blockW+gap)-gap;
  graph.append(svg('text',{x:30,y:24,class:'lane-label'},'VISION'));
  stage('pixels',30,vcy-40,230,80,'Images / video','Pixel patches',()=>inspectBlock('Vision inputs','Optional image and video inputs.'));
  connect(260,vcy,300,vcy);
  stage('patches',300,vcy-40,250,80,'Patch embedding',`${v.patch_size} x ${v.patch_size} patches / ${v.hidden_size} channels`,()=>inspectBlock('Patch embedding','Projects pixel patches into vision tokens.',['model.visual.patch_embed','model.visual.pos_embed'],'model.visual.patch_embed'));
  connect(550,vcy,vfirst,vcy);
  for(let i=0;i<v.depth;i++){
   const x=vfirst+i*(blockW+gap),component=data.components.find(t=>t.name===`model.visual.blocks.${i}`);
   if(i)connect(x-gap,vcy,x,vcy);
   residualBlock('vision-'+i,x,vy,blockW,blockH,`Vision ${i}`,'Self-attention','LayerNorm',activation(v.hidden_act),component,true);
  }
  connect(vend,vcy,vend+40,vcy);
  stage('merger',vend+40,vcy-40,270,80,'Patch merger',`Vision tokens to ${v.out_hidden_size} channels`,()=>inspectBlock('Patch merger','Merges spatial vision tokens into the decoder hidden dimension.',['model.visual.merger']));
  const visualMerge=svg('path',{d:`M${vend+310},${vcy} H${vend+335} V280 H725 V${cy-40}`,class:'architecture-edge','marker-end':'url(#architectureArrow)'});visualMerge.dataset.visionBridge=true;graph.append(visualMerge);appendConnectionShape(graph,visualMerge,overviewShapes('merger').output);
 }
 compactArchitectureBlocks(graph);suppressComponentPopup=true;embedding.onclick();suppressComponentPopup=false;if(typeof resetArchitectureZoom==='function')resetArchitectureZoom();
}
async function load(file){const request=++loadRequest;selectedFile=file;$('error').hidden=true;history.replaceState(null,'',link('architecture.html'));$('weightsLink').href=link('safetensors.html');try{const r=await fetch('/api/safetensors/architecture?'+new URLSearchParams({file}));const d=await r.json();if(request!==loadRequest)return;if(!r.ok)throw Error(d.detail);data=d;$('modelTitle').textContent=d.model_name;$('facts').replaceChildren();const c=d.config.text_config || d.config;for(const[label,value]of[['Saved values',fmt(d.elements)],['Tensors',fmt(d.tensors.length)],['Decoder blocks',c.num_hidden_layers || '-'],['Hidden size',c.hidden_size || '-']]){const div=document.createElement('div'),strong=document.createElement('strong'),span=document.createElement('span');strong.textContent=value;span.textContent=label;div.append(strong,span);$('facts').append(div);}$('config').textContent=JSON.stringify(d.config,null,2);renderArchitecture();}catch(e){$('error').textContent=e.message;$('error').hidden=false;}}
$('fileSelect').onchange=()=>load($('fileSelect').value);
(async()=>{if(new URLSearchParams(location.search).has('archview'))return;try{const r=await fetch('/api/safetensors/files');const d=await r.json();if(!d.files.length)throw Error('No Safetensors models available.');for(const f of d.files){const o=document.createElement('option');o.value=f.path;o.textContent=f.path;$('fileSelect').append(o);}const preferred=new URLSearchParams(location.search).get('file');if(d.files.some(f=>f.path===preferred))$('fileSelect').value=preferred;await load($('fileSelect').value);}catch(e){$('error').textContent=e.message;$('error').hidden=false;}})();
