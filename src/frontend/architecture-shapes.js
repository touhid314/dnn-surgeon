// Symbolic activation shapes, inferred from the native module/configuration.
// B=batch, T=text tokens, Tk=KV tokens including cache, N=packed vision tokens.
const tensorShape=(...dims)=>'['+dims.join(', ')+']';
const shapePair=(input,output=input)=>({input,output});
function moduleShapes(path,input){
 const m=data.implementation.modules?.find(m=>m.name===path),a=m?.attributes || {};
 const type=m&&data.implementation.classes[m.class]?.name || '';
 const c=data.config.text_config || data.config,v=data.config.vision_config || {};
 const vision=path?.includes('.visual.'),base=vision?tensorShape('N',v.hidden_size):tensorShape('B','T',c.hidden_size);
 input=input || base;
 if(type==='Linear'){
  const dims=input.startsWith('[')?input.slice(1,-1).split(',').map(s=>s.trim()).slice(0,-1):['...'];
  return shapePair(tensorShape(...dims,a.in_features),tensorShape(...dims,a.out_features));
 }
 if(type==='Embedding')return shapePair(tensorShape('B','T'),tensorShape('B','T',a.embedding_dim));
 if(type==='Qwen3_5VisionPatchEmbed')return shapePair(tensorShape('N',v.in_channels*v.temporal_patch_size*v.patch_size**2),tensorShape('N',v.hidden_size));
 if(type==='Qwen3_5VisionPatchMerger')return shapePair(base,tensorShape(`N/${v.spatial_merge_size**2}`,v.out_hidden_size));
 if(type==='Conv1d'){
  const extra=2*a.padding?.[0]-(a.dilation?.[0] || 1)*(a.kernel_size?.[0]-1);
  const length=a.stride?.[0]===1?(extra?`T${extra>0?'+':''}${extra}`:'T'):'Tout';
  return shapePair(tensorShape('B',a.in_channels,'T'),tensorShape('B',a.out_channels,length));
 }
 if(type==='Conv3d')return shapePair(tensorShape('N',a.in_channels,...a.kernel_size),tensorShape('N',a.out_channels,1,1,1));
 if(type.includes('RMSNorm') || type==='LayerNorm' || type.includes('MLP') || type.includes('Attention') || type.includes('DeltaNet') || ['SiLU','SiLUActivation','GELU','GELUTanh','PytorchGELUTanh','GELUActivation','NewGELUActivation'].includes(type))return shapePair(input);
 return shapePair('unknown');
}
function overviewShapes(id){
 const c=data.config.text_config || data.config,v=data.config.vision_config || {};
 const text=tensorShape('B','T',c.hidden_size),vision=tensorShape('N',v.hidden_size);
 if(id==='input')return shapePair(tensorShape('B','T'));
 if(id==='embedding')return shapePair(tensorShape('B','T'),text);
 if(id==='merge')return shapePair(v.hidden_size?text+' + '+tensorShape(`N/${v.spatial_merge_size**2}`,v.out_hidden_size):text,text);
 if(id==='head')return shapePair(text,tensorShape('B','T',c.vocab_size));
 if(id==='logits')return shapePair(tensorShape('B','T',c.vocab_size));
 if(id==='pixels')return shapePair(tensorShape('N',v.in_channels*v.temporal_patch_size*v.patch_size**2));
 if(id==='patches')return shapePair(tensorShape('N',v.in_channels*v.temporal_patch_size*v.patch_size**2),vision);
 if(id==='merger')return shapePair(vision,tensorShape(`N/${v.spatial_merge_size**2}`,v.out_hidden_size));
 return shapePair(id.startsWith('vision-')?vision:text);
}
function appendShapeLabels(group,x,y,w,shapes,fontSize=8){
 // Retain shape metadata for interaction; labels belong to connections.
 group.dataset.inputShape=shapes.input;group.dataset.outputShape=shapes.output;
}
const connectionShapeLabels=new WeakMap();
function appendConnectionShape(group,path,shape,fontSize=8){
 if(!shape||shape==='unknown')return;
 const point=path.getPointAtLength(path.getTotalLength()/2);
 const label=svg('text',{x:point.x,y:point.y-10,'text-anchor':'middle',class:'connection-shape-label','font-size':fontSize,fill:'#b5c7df',stroke:'#1e1e1e','stroke-width':3,'paint-order':'stroke','stroke-linejoin':'round','pointer-events':'none'},shape);
 label.append(svg('title',{},'Tensor shape: '+shape));group.append(label);connectionShapeLabels.set(path,label);label.connectionPath=path;return label;
}
function arrangeConnectionLabels(graph){
 const bounds=n=>{const b=n.getBBox(),matrix=graph.getCTM().inverse().multiply(n.getCTM()),a=new DOMPoint(b.x,b.y).matrixTransform(matrix),z=new DOMPoint(b.x+b.width,b.y+b.height).matrixTransform(matrix);return {x:a.x,y:a.y,width:z.x-a.x,height:z.y-a.y};};
 const obstacles=[...graph.querySelectorAll('text:not(.connection-shape-label),.architecture-block:not(.decoder-layer)>rect,.component-atom>rect,foreignObject')].map(bounds).filter(b=>b.width&&b.height);
 const overlaps=(a,b)=>a.x<b.x+b.width+3&&a.x+a.width>b.x-3&&a.y<b.y+b.height+3&&a.y+a.height>b.y-3;
 const placedLabels=[];
 for(const label of graph.querySelectorAll('.connection-shape-label')){
  const path=label.connectionPath;if(!path)continue;
  const length=path.getTotalLength(),runs=[];let prior=path.getPointAtLength(0),start=prior;
  for(let i=1;i<=80;i++){
   const point=path.getPointAtLength(length*i/80);
   if(Math.abs(point.y-prior.y)>.1){if(Math.abs(prior.x-start.x)>1)runs.push({x:(start.x+prior.x)/2,y:prior.y,width:Math.abs(prior.x-start.x)});start=point;}
   prior=point;
  }
  if(Math.abs(prior.x-start.x)>1)runs.push({x:(start.x+prior.x)/2,y:prior.y,width:Math.abs(prior.x-start.x)});
  runs.sort((a,b)=>b.width-a.width);
  if(!runs.length){const p=path.getPointAtLength(length/2);runs.push(p);}
  let placed=false;
  for(const point of runs){
   label.setAttribute('x',point.x);label.setAttribute('y',point.y-5);
   const box=bounds(label);if(!obstacles.some(other=>overlaps(box,other))){obstacles.push(box);placed=true;break;}
  }
  if(!placed){const point=runs[0];label.setAttribute('x',point.x);label.setAttribute('y',point.y-5);obstacles.push(bounds(label));}
  const box=bounds(label),same=placedLabels.find(other=>other.text===label.firstChild?.textContent&&overlaps(other.box,box));
  if(same)label.style.display='none';else placedLabels.push({text:label.firstChild?.textContent,box});
 }
 // Labels moved above a branch must remain inside the SVG bounds.
 const view=graph.viewBox.baseVal,labels=[...graph.querySelectorAll('.connection-shape-label')].map(bounds);
 if(labels.length){const top=Math.min(view.y,...labels.map(b=>b.y-8)),left=Math.min(view.x,...labels.map(b=>b.x-8));const right=Math.max(view.x+view.width,...labels.map(b=>b.x+b.width+8)),bottom=Math.max(view.y+view.height,...labels.map(b=>b.y+b.height+8));graph.setAttribute('viewBox',`${left} ${top} ${right-left} ${bottom-top}`);}
}
function annotatePopupShapes(spec,path,options){
 const m=spec.module,a=m?.attributes || {},type=spec.source?.name || '';
 const c=data.config.text_config || data.config,v=data.config.vision_config || {};
 const overall=moduleShapes(path,options.inputShape),text=tensorShape('B','T',c.hidden_size),vision=tensorShape('N',v.hidden_size);
 const shapes=new Map(),set=(id,input,output=input)=>shapes.set(id,shapePair(input,output));
 const linear=(id,name,input)=>{const pair=moduleShapes(path+'.'+name,input);shapes.set(id,pair);return pair.output;};
 if(options.residual){const s=path.includes('.visual.')?vision:text;for(const n of spec.nodes)set(n.id,n.id==='sum'?s+' + '+s:s,s);}
 else if(type.endsWith('MLP')&&!type.includes('Vision')){
  set('in',text);const mid=linear('gate','gate_proj',text);linear('up','up_proj',text);set('act',mid);set('mul',mid+' + '+mid,mid);linear('down','down_proj',mid);set('out',text);
 }
 else if(['Qwen3_5Attention','Qwen3_5VisionAttention','Qwen2Attention','Qwen3Attention'].includes(type)){
  const vis=type.includes('Vision'),h=vis?v.num_heads:c.num_attention_heads,kv=vis?h:c.num_key_value_heads,d=a.head_dim || c.head_dim || (vis?v.hidden_size:c.hidden_size)/h;
  const input=vis?vision:text,flat=vis?tensorShape('N',h*d):tensorShape('B','T',h*d);
  const q=vis?tensorShape(1,h,'N',d):tensorShape('B',h,'T',d),k=vis?q:tensorShape('B',kv,'Tk',d),kCurrent=tensorShape('B',kv,'T',d);
  set('in',input);
  if(vis)set('qkv',input,`Q/K/V ${tensorShape('N',h,d)}`);else {linear('qproj','q_proj',input);linear('kproj','k_proj',input);linear('vproj','v_proj',input);}
  set('q',vis?tensorShape('N',h,d):tensorShape('B','T',h*d),q);
  set('k',vis?tensorShape('N',h,d):tensorShape('B','T',kv*d),vis?q:kCurrent);
  set('val',vis?tensorShape('N',h,d):tensorShape('B','T',kv*d),k);
  set('qn',q);set('kn',vis?q:kCurrent);set('qr',q);set('kr',vis?q:kCurrent,k);
  set('attn',`Q ${q}; K/V ${k}`,flat);
  set('gate',flat);set('mul',flat+' + '+flat,flat);linear('outproj',vis?'proj':'o_proj',flat);set('out',input);
 }
 else if(type==='Qwen3_5GatedDeltaNet'){
  set('in',text);const mixed=linear('qkv','in_proj_qkv',text);linear('z','in_proj_z',text);const b=linear('b','in_proj_b',text);linear('a','in_proj_a',text);
  const channels=2*a.key_dim+a.value_dim,conv=tensorShape('B',channels,'T');set('conv',conv);set('act',conv,mixed);
  const q=tensorShape('B','T',a.num_v_heads,a.head_k_dim),val=tensorShape('B','T',a.num_v_heads,a.head_v_dim);
  set('split',mixed,`Q/K ${tensorShape('B','T',a.num_k_heads,a.head_k_dim)}; V ${val}`);
  set('beta',b);set('decay',b);const state=tensorShape('B',a.num_v_heads,a.head_k_dim,a.head_v_dim);set('state',state);
  set('rule',`Q/K ${q}; V ${val}; g/beta ${b}`,val);
  const norm=tensorShape(`B*T*${a.num_v_heads}`,a.head_v_dim);set('norm',norm+' + '+norm,norm);linear('proj','out_proj',tensorShape('B','T',a.value_dim));set('out',text);
 }
 else if(type==='Qwen3_5VisionPatchEmbed'){
  const patches=tensorShape('N',v.in_channels,v.temporal_patch_size,v.patch_size,v.patch_size),projected=tensorShape('N',v.hidden_size,1,1,1);
  set('step0',overall.input);set('step1',overall.input,patches);set('step2',patches,projected);set('step3',projected,overall.output);
 }
 else {
  let current=overall.input;
  for(const n of spec.nodes){let next=current;
   if(n.label==='Spatial grouping')next=tensorShape(`N/${v.spatial_merge_size**2}`,a.hidden_size);
   else if(n.path && data.implementation.classes[nativeModule(n.path)?.class]?.name==='Linear')next=moduleShapes(n.path,current).output;
   else if(type==='Linear'&&n.id==='step1')next=overall.output;
   else if(type==='Embedding'&&n.id==='step1')next=overall.output;
   else if(type.startsWith('Conv')&&n.id==='step1')next=overall.output;
   set(n.id,current,next);current=next;
  }
 }
 for(const n of spec.nodes)n.shapes=shapes.get(n.id)||shapePair('unknown');
 spec.note+=(spec.note?' ':'')+'Shapes are symbolic: B = batch, T = text tokens, Tk = KV tokens including cache, N = packed vision tokens. Dimensions come from the native modules and configuration; no inference run is performed.';
}
