const $=id=>document.getElementById(id);
const SVG='http://www.w3.org/2000/svg';
let data,selectedFile,loadRequest=0;
let suppressComponentPopup=false;
const fmt=n=>Number(n).toLocaleString();
function link(page,tensor,file=selectedFile){return page+'?'+new URLSearchParams({file,...(tensor?{tensor}:{})});}
function svg(tag,attrs={},text){const n=document.createElementNS(SVG,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n;}
function connect(x1,y1,x2,y2,label){const path=svg('path',{d:x1===x2?`M${x1},${y1} L${x2},${y2}`:`M${x1},${y1} C${(x1+x2)/2},${y1} ${(x1+x2)/2},${y2} ${x2},${y2}`,class:'architecture-edge','marker-end':'url(#architectureArrow)'});$('architectureGraph').append(path);if(label)$('architectureGraph').append(svg('text',{x:(x1+x2)/2+12,y:(y1+y2)/2-8,class:'edge-label'},label));}
function stage(id,x,y,w,h,title,subtitle,action,kind=''){
 const g=svg('g',{class:'architecture-stage '+kind,'data-block':id,role:'button',tabindex:0,'aria-label':title});
 g.append(svg('rect',{x,y,width:w,height:h,rx:14}));
 g.append(svg('text',{x:x+w/2,y:y+32,'text-anchor':'middle',class:'stage-title'},title));
 if(subtitle)g.append(svg('text',{x:x+w/2,y:y+55,'text-anchor':'middle',class:'stage-subtitle'},subtitle));
 if(action){g.onclick=()=>{document.querySelectorAll('.architecture-stage').forEach(n=>n.classList.remove('selected'));g.classList.add('selected');action();};g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();g.onclick();}};}
 $('architectureGraph').append(g);return g;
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
 const left=x+17,sumX=x+w-22,startX=x+43;
 const normW=vision?70:80,opX=startX+normW+12,opW=sumX-opX-24;
 function path(d,skip=false){const p=svg('path',{d,class:skip?'residual-skip':'block-main-path','marker-end':skip?'url(#residualArrow)':'url(#architectureArrow)'});group.append(p);return p;}
 function atom(px,width,label,modulePath,rowY){
  const node=svg('g',{class:'component-atom',role:'button',tabindex:0,'aria-label':title+' '+label,'data-component':modulePath});
  node.append(svg('rect',{x:px,y:rowY-14,width,height:28,rx:5,class:'inner-stage'}));
  node.append(svg('text',{x:px+width/2,y:rowY+4,'text-anchor':'middle',class:'residual-op-label'},label));
  node.onclick=e=>{e.stopPropagation();openComponent(label,modulePath,[modulePath]);};
  node.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();e.stopPropagation();openComponent(label,modulePath,[modulePath]);}};
  group.append(node);
 }
 function row(rowY,index,operation){
  group.append(svg('circle',{cx:left,cy:rowY,r:2.7,class:'branch-dot'}));
  path(`M${left},${rowY} H${startX-4}`);
  const normPath=component.name+'.'+(vision?(index==='attention'?'norm1':'norm2'):(index==='attention'?'input_layernorm':'post_attention_layernorm'));
  atom(startX,normW,norm,normPath,rowY);
  path(`M${startX+normW},${rowY} H${opX-4}`);
  const operationPath=component.name+'.'+(index==='mlp'?'mlp':vision?'attn':component.kind.includes('Linear')?'linear_attn':'self_attn');
  atom(opX,opW,operation,operationPath,rowY);
  path(`M${opX+opW},${rowY} H${sumX-12}`);
  const skip=path(`M${left},${rowY} V${rowY-31} H${sumX} V${rowY-11}`,true);
  skip.dataset.residual=index;skip.append(svg('title',{},'Identity skip: unchanged hidden state; element-wise sum. No projection, gating, or learned scaling on this skip.'));
  group.append(svg('text',{x:x+w/2,y:rowY-35,'text-anchor':'middle',class:'skip-label'},'identity skip'));
  const sum=svg('g',{role:'button',tabindex:0,class:'residual-addition','aria-label':title+' '+index+' residual addition'});sum.append(svg('circle',{cx:sumX,cy:rowY,r:10,class:'sum-node','data-sum':index}));sum.onclick=e=>{e.stopPropagation();openComponent('Identity residual addition',component.name,[],{residual:true});};sum.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();e.stopPropagation();sum.onclick(e);}};group.append(sum);
  sum.append(svg('text',{x:sumX,y:rowY+4,'text-anchor':'middle',class:'sum-label'},'+'));
 }
 const r1=y+111,r2=y+201;
 path(`M${x+w/2},${y} V${y+9} H${left} V${r1}`);
 row(r1,'attention',mixer==='Gated DeltaNet'?'DeltaNet':mixer);
 path(`M${sumX},${r1+10} V${r1+29} H${left} V${r2}`);
 row(r2,'mlp',`MLP (${act})`);
 path(`M${sumX},${r2+10} V${y+h-9} H${x+w/2} V${y+h}`);
}
function renderArchitecture(){
 const graph=$('architectureGraph');graph.replaceChildren();$('genericModules').replaceChildren();$('genericModules').hidden=true;
 const config=data.config,c=config.text_config || config;
 const native=data.implementation.available;
 const supported=native&&['qwen2','qwen3','qwen3_5'].includes(config.model_type);
 $('architectureCaption').textContent=native?`${data.implementation.class} - ${data.implementation.version}`:'Saved model components';
 if(!supported){graph.hidden=true;$('genericModules').hidden=false;for(const component of data.components){const b=document.createElement('button');b.className='component';const title=document.createElement('strong');title.textContent=component.name;const meta=document.createElement('span');meta.textContent=component.kind;b.append(title,meta);b.onclick=()=>inspectBlock(component.name,component.kind,[component.name]);$('genericModules').append(b);}if(data.components.length){suppressComponentPopup=true;inspectBlock(data.components[0].name,data.components[0].kind,[data.components[0].name]);suppressComponentPopup=false;}return;}
 graph.hidden=false;const vision=!!config.vision_config;const x=vision?420:250,w=340,cx=x+w/2;graph.setAttribute('viewBox',vision?'0 0 820 1080':'180 0 480 1080');
 const defs=svg('defs');const marker=svg('marker',{id:'architectureArrow',markerWidth:8,markerHeight:8,refX:7,refY:4,orient:'auto'});marker.append(svg('path',{d:'M0,0 L8,4 L0,8 Z',fill:'#8d98bf'}));defs.append(marker);const skipMarker=svg('marker',{id:'residualArrow',markerWidth:8,markerHeight:8,refX:7,refY:4,orient:'auto'});skipMarker.append(svg('path',{d:'M0,0 L8,4 L0,8 Z',fill:'#586bd2'}));defs.append(skipMarker);graph.append(defs);
 const prefix=config.model_type==='qwen3_5'?'model.language_model':'model';
 const layerComponents=data.components.filter(c=>c.name.startsWith(prefix+'.layers.'));
 graph.append(svg('text',{x:cx,y:24,class:'lane-label','text-anchor':'middle'},'TEXT'));
 connect(cx,112,cx,147);connect(cx,227,cx,267);connect(cx,337,cx,377);
 stage('input',x,42,w,70,'Token IDs','Text input',()=>inspectBlock('Token IDs','Input sequence; converted to embeddings.'));
 const embedding=stage('embedding',x,147,w,80,'Token embedding',`${fmt(c.vocab_size)} vocabulary x ${fmt(c.hidden_size)} hidden`,()=>inspectBlock('Token embedding','Maps each token to a hidden vector.',[prefix+'.embed_tokens']));
 stage('merge',x,267,w,70,vision?'Text + visual embeddings':'Hidden states',`${fmt(c.hidden_size)} channels`,()=>inspectBlock('Input embeddings',vision?'Visual embeddings replace image/video placeholder positions in the token sequence.':'Embedding vectors enter the decoder stack.'), 'junction');
 const types=c.layer_types || Array(c.num_hidden_layers).fill('full_attention');
 const blockH=244,gap=30,firstY=377;
 const endY=firstY+c.num_hidden_layers*(blockH+gap)-gap;
 graph.setAttribute('viewBox',vision?`0 0 850 ${endY+340}`:`180 0 480 ${endY+340}`);
 graph.setAttribute('height',endY+340);
 for(let i=0;i<c.num_hidden_layers;i++){
  const y=firstY+i*(blockH+gap),component=layerComponents.find(t=>t.name===`${prefix}.layers.${i}`);
  if(i)connect(cx,y-gap,cx,y);
  residualBlock('decoder-'+i,x,y,w,blockH,`Decoder ${i}`,types[i]==='linear_attention'?'Gated DeltaNet':'Self-attention','RMSNorm',activation(c.hidden_act),component,false);
 }
 connect(cx,endY,cx,endY+40);
 stage('norm',x,endY+40,w,80,'Final RMSNorm',`${fmt(c.hidden_size)} channels`,()=>inspectBlock('Final RMSNorm','Normalizes decoder output.',[prefix+'.norm']));
 connect(cx,endY+120,cx,endY+160);connect(cx,endY+240,cx,endY+275);
 const tied=c.tie_word_embeddings || config.tie_word_embeddings;
 stage('head',x,endY+160,w,80,'Output projection',tied?'Shares token embedding weights':`${fmt(c.hidden_size)} hidden to ${fmt(c.vocab_size)} logits`,()=>inspectBlock('Output projection',tied?'The vocabulary projection shares the token embedding weights.':'Projects hidden states to vocabulary scores.',tied?[prefix+'.embed_tokens']:['lm_head'],'lm_head'));
 graph.append(svg('text',{x:cx,y:endY+303,class:'output-label','text-anchor':'middle'},'Vocabulary logits'));
 if(vision){
  const v=config.vision_config,vx=30,vw=290,vc=vx+vw/2;graph.append(svg('text',{x:vc,y:24,class:'lane-label','text-anchor':'middle'},'VISION'));
  connect(vc,112,vc,147);connect(vc,227,vc,267);
  stage('pixels',vx,42,vw,70,'Images / video','Pixel patches',()=>inspectBlock('Vision inputs','Optional image and video inputs.'));
  stage('patches',vx,147,vw,80,'Patch embedding',`${v.patch_size} x ${v.patch_size} patches / ${v.hidden_size} channels`,()=>inspectBlock('Patch embedding','Projects pixel patches into vision tokens.',['model.visual.patch_embed','model.visual.pos_embed'],'model.visual.patch_embed'));
  const visionComponents=data.components.filter(c=>/^model\.visual\.blocks\.\d+$/.test(c.name));
  const visionEnd=267+v.depth*(blockH+gap)-gap;
  for(let i=0;i<v.depth;i++){
   const y=267+i*(blockH+gap),component=visionComponents.find(c=>c.name===`model.visual.blocks.${i}`);
   if(i)connect(vc,y-gap,vc,y);
   residualBlock('vision-'+i,vx,y,vw,blockH,`Vision ${i}`,'Self-attention','LayerNorm',activation(v.hidden_act),component,true);
  }
  connect(vc,visionEnd,vc,visionEnd+40);
  stage('merger',vx,visionEnd+40,vw,80,'Patch merger',`Vision tokens to ${v.out_hidden_size} channels`,()=>inspectBlock('Patch merger','Merges spatial vision tokens into the decoder hidden dimension.',['model.visual.merger']));
  graph.append(svg('path',{d:`M${vx+vw},${visionEnd+80} H${x-30} V302 H${x}`,class:'architecture-edge','marker-end':'url(#architectureArrow)'}));

 }
 suppressComponentPopup=true;embedding.onclick();suppressComponentPopup=false;if(typeof resetArchitectureZoom==='function')resetArchitectureZoom();
}
async function load(file){const request=++loadRequest;selectedFile=file;$('error').hidden=true;history.replaceState(null,'',link('architecture.html'));$('matrixLink').href=link('safetensors.html');$('terrainLink').href=link('terrain.html');try{const r=await fetch('/api/safetensors/architecture?'+new URLSearchParams({file}));const d=await r.json();if(request!==loadRequest)return;if(!r.ok)throw Error(d.detail);data=d;$('modelTitle').textContent=d.model_name;$('facts').replaceChildren();const c=d.config.text_config || d.config;for(const[label,value]of[['Saved values',fmt(d.elements)],['Tensors',fmt(d.tensors.length)],['Decoder blocks',c.num_hidden_layers || '-'],['Hidden size',c.hidden_size || '-']]){const div=document.createElement('div'),strong=document.createElement('strong'),span=document.createElement('span');strong.textContent=value;span.textContent=label;div.append(strong,span);$('facts').append(div);}$('config').textContent=JSON.stringify(d.config,null,2);renderArchitecture();}catch(e){$('error').textContent=e.message;$('error').hidden=false;}}
$('fileSelect').onchange=()=>load($('fileSelect').value);
(async()=>{try{const r=await fetch('/api/safetensors/files');const d=await r.json();if(!d.files.length)throw Error('No Safetensors models available.');for(const f of d.files){const o=document.createElement('option');o.value=f.path;o.textContent=f.path;$('fileSelect').append(o);}const preferred=new URLSearchParams(location.search).get('file');if(d.files.some(f=>f.path===preferred))$('fileSelect').value=preferred;await load($('fileSelect').value);}catch(e){$('error').textContent=e.message;$('error').hidden=false;}})();
