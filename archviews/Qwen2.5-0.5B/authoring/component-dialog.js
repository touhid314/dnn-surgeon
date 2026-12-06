const popupPanel=new ArchitecturePanel($('popupPanel'),{graphId:'popupGraph',label:'Component architecture',controlPrefix:'popup'});

const popupHistory=[];
function nativeModule(path){return data.implementation.modules?.find(m=>m.name===path);}
function blueprint(path,options={}){
 const module=nativeModule(path),source=module&&data.implementation.classes[module.class];
 const type=source?.name || '',a=module?.attributes || {},c=data.config.text_config || data.config,v=data.config.vision_config || {};
 const nodes=[],edges=[];let width=1000,height=650,note='';
 const node=(id,label,x,y,sub='',child='',w=190)=>{nodes.push({id,label,x,y,sub,path:child,w,h:94,io:['in','x','f'].includes(id)?'input':id==='out'?'output':undefined});return id;};
 const edge=(from,to,label='')=>edges.push({from,to,label});
 const child=name=>path+'.'+name;
 const linear=name=>{const p=nativeModule(child(name))?.attributes;return p?`${p.in_features} -> ${p.out_features}${p.bias?' / bias':''}`:'';};
 function chain(labels){let prior;labels.forEach(([label,sub,childPath],i)=>{const id=node('step'+i,label,405,20+i*108,sub,childPath);if(i===0)nodes[nodes.length-1].io='input';else if(i===labels.length-1&&/^Output/.test(label))nodes[nodes.length-1].io='output';if(prior)edge(prior,id);prior=id;});height=labels.length*108+30;}
 if(options.residual){node('x','Unchanged input x',80,70);node('f','Branch output F(x)',700,70);node('sum','Element-wise addition',405,230,'y = x + F(x)');edge('x','sum','identity');edge('f','sum');node('out','Output y',405,360);edge('sum','out');note='Identity shortcut: no projection, concatenation, learned scaling, or skip gate. Both tensors have the same shape.';height=470;}
 else if(type==='Linear')chain([['Input',`${a.in_features} features`],['Linear projection',`y = x W^T${a.bias?' + b':''}; W [${a.out_features}, ${a.in_features}]`],['Output',`${a.out_features} features`]]);
 else if(type==='Embedding')chain([['Token indices','Integer IDs'],['Embedding lookup',`W [${a.num_embeddings}, ${a.embedding_dim}]`],['Output',`${a.embedding_dim} features per token`]]);
 else if(type.includes('RMSNorm')){
  const offset=type==='Qwen3_5RMSNorm',gated=type.includes('Gated');
  chain([['Input x','Preserve input dtype'],['Float32 normalization',`x / sqrt(mean(x^2) + ${a.eps ?? a.variance_epsilon ?? c.rms_norm_eps})`],['Learned affine scale',offset?'Multiply by (1 + weight)':'Multiply by weight'],...(gated?[['SiLU gate','Multiply by SiLU(gate)']]:[]),['Output','Cast to input dtype']]);
 }
 else if(type==='LayerNorm')chain([['Input x',`Normalized shape [${a.normalized_shape}]`],['Mean + variance',`Across normalized dimensions; eps ${a.eps}`],['Normalize','(x - mean) / sqrt(var + eps)'],['Affine transform','weight * normalized + bias'],['Output','Same shape as input']]);
 else if(['SiLU','SiLUActivation','GELU','GELUTanh','NewGELUActivation','GELUActivation','PytorchGELUTanh'].includes(type)){
  const silu=type==='SiLU'||type==='SiLUActivation',tanh=type.includes('Tanh')||type==='NewGELUActivation'||a.approximate==='tanh';
  chain([['Input x','Element-wise activation'],[silu?'SiLU':tanh?'GELU (tanh)':'GELU',silu?'x * sigmoid(x)':tanh?'0.5 x [1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))]':'0.5 x [1 + erf(x / sqrt(2))]'],['Output','Same shape as input']]);note='The activation stays one functional block.';
 }
 else if(type.endsWith('MLP') && !type.includes('Vision')){
  node('in','Input x',405,20,`${c.hidden_size} hidden`);node('gate','gate_proj',180,155,linear('gate_proj'),child('gate_proj'));node('up','up_proj',635,155,linear('up_proj'),child('up_proj'));node('act',activation(c.hidden_act),180,290,'Element-wise activation',child('act_fn'));node('mul','Element-wise product',405,425,'activation(gate_proj(x)) * up_proj(x)');node('down','down_proj',405,560,linear('down_proj'),child('down_proj'));node('out','Output',405,695,`${c.hidden_size} hidden`);edge('in','gate');edge('in','up');edge('gate','act');edge('act','mul');edge('up','mul');edge('mul','down');edge('down','out');height=810;
 }
 else if(type==='Qwen3_5VisionMLP')chain([['Input',`${v.hidden_size} hidden`],['linear_fc1',linear('linear_fc1'),child('linear_fc1')],[activation(v.hidden_act),'Element-wise activation',child('act_fn')],['linear_fc2',linear('linear_fc2'),child('linear_fc2')],['Output',`${v.hidden_size} hidden`]]);
 else if(type==='Qwen3_5VisionPatchEmbed')chain([['Pixel patches',`Channels ${v.in_channels}; temporal ${v.temporal_patch_size}`],['Reshape',`[-1, ${v.in_channels}, ${v.temporal_patch_size}, ${v.patch_size}, ${v.patch_size}]`],['Conv3d projection',`Kernel / stride [${v.temporal_patch_size}, ${v.patch_size}, ${v.patch_size}]`,child('proj')],['Flatten patch tokens',`[-1, ${v.hidden_size}]`]]);
 else if(type==='Qwen3_5VisionPatchMerger'){
  const grouping=['Spatial grouping',`${v.spatial_merge_size} x ${v.spatial_merge_size} tokens -> ${a.hidden_size} channels`],norm=['LayerNorm',a.use_postshuffle_norm?'Grouped channels':'Per-token channels',child('norm')];
  chain([['Vision tokens',`${v.hidden_size} channels`],...(a.use_postshuffle_norm?[grouping,norm]:[norm,grouping]),['linear_fc1',linear('linear_fc1'),child('linear_fc1')],['GELU','Exact GELU (erf)',child('act_fn')],['linear_fc2',linear('linear_fc2'),child('linear_fc2')],['Output',`${v.out_hidden_size} decoder channels`]]);
 }
 else if(type==='Qwen3_5Attention' || type==='Qwen3_5VisionAttention' || type==='Qwen2Attention' || type==='Qwen3Attention'){
  const vision=type==='Qwen3_5VisionAttention',gated=type==='Qwen3_5Attention';height=gated?1080:900;
  node('in','Input hidden states',405,20);
  if(vision){node('qkv','qkv projection + split',405,130,linear('qkv'),child('qkv'));edge('in','qkv');}
  else {node('qproj',gated?'q_proj + Q/gate split':'q_proj',60,140,linear('q_proj'),child('q_proj'));node('kproj','k_proj',310,140,linear('k_proj'),child('k_proj'));node('vproj','v_proj',560,140,linear('v_proj'),child('v_proj'));for(const id of ['qproj','kproj','vproj'])edge('in',id);}
  const hasNorm=!!nativeModule(child('q_norm'));
  node('q','Q heads',60,270,vision?`${v.num_heads} heads`:`${c.num_attention_heads} heads`);node('k','K heads',310,270,vision?`${v.num_heads} heads`:`${c.num_key_value_heads} KV heads`);node('val','V heads',560,270,'Reshape / transpose');
  edge(vision?'qkv':'qproj','q');edge(vision?'qkv':'kproj','k');edge(vision?'qkv':'vproj','val');
  if(hasNorm){node('qn','Q RMSNorm',60,380,'Per-head normalization',child('q_norm'));node('kn','K RMSNorm',310,380,'Per-head normalization',child('k_norm'));edge('q','qn');edge('k','kn');}
  node('qr','RoPE (Q)',60,hasNorm?490:380,vision?'Vision rotary positions':'Rotary positions');node('kr','RoPE (K)',310,hasNorm?490:380);edge(hasNorm?'qn':'q','qr');edge(hasNorm?'kn':'k','kr');
  const attnY=hasNorm?610:500;node('attn','Scaled dot-product attention',405,attnY,vision?'Non-causal; per image/video sequence':'Grouped-query; causal mask', '',260);edge('qr','attn');edge('kr','attn');edge('val','attn');
  let tail='attn',outY=attnY+135;
  if(gated){node('gate','Sigmoid output gate',795,270,'Gate half of q_proj');edge('qproj','gate');node('mul','Output * sigmoid(gate)',405,outY);edge('attn','mul');edge('gate','mul');tail='mul';outY+=135;}
  node('outproj',vision?'proj':'o_proj',405,outY,linear(vision?'proj':'o_proj'),child(vision?'proj':'o_proj'));edge(tail,'outproj');node('out','Output hidden states',405,outY+125);edge('outproj','out');height=outY+240;
  note=vision?'Q and K use vision RoPE. Attention is non-causal. The implementation processes packed sequences with Flash Attention or splits them by cu_seqlens for other backends.':'Q/K/V head transforms and KV-head repetition feed softmax((Q K^T) / sqrt(head_dim) + mask) V. A provided cache updates K/V before attention. Dropout is disabled during inference.';
 }
 else if(type==='Qwen3_5GatedDeltaNet'){
  width=1180;height=1250;node('in','Hidden states + padding mask',450,20,'Padding-state mask applied', '',270);
  node('qkv','in_proj_qkv',30,160,linear('in_proj_qkv'),child('in_proj_qkv'));node('z','in_proj_z',330,160,linear('in_proj_z'),child('in_proj_z'));node('b','in_proj_b',630,160,linear('in_proj_b'),child('in_proj_b'));node('a','in_proj_a',930,160,linear('in_proj_a'),child('in_proj_a'));for(const id of ['qkv','z','b','a'])edge('in',id);
  node('conv','Causal depthwise Conv1d',30,295,`Kernel ${a.conv_kernel_size}; cached or sequence mode`,child('conv1d'),230);edge('qkv','conv');node('act','SiLU',30,420);edge('conv','act');node('split','Split + reshape Q / K / V',30,535,`Key dim ${a.key_dim}; value dim ${a.value_dim}`, '',260);edge('act','split');
  node('beta','beta = sigmoid(b)',630,320);edge('b','beta');node('decay','Decay g',930,450,'-exp(A_log) * softplus(a + dt_bias)');edge('a','decay');
  node('rule','Gated delta rule',450,720,'L2-normalized Q/K; chunk or recurrent update', '',300);edge('split','rule');edge('beta','rule');edge('decay','rule');node('state','Optional recurrent state',930,610,'Read / update cache');edge('state','rule');
  node('norm','Gated RMSNorm',450,885,'RMSNorm(output) * SiLU(z)',child('norm'),270);edge('rule','norm');edge('z','norm');node('proj','out_proj',450,1030,linear('out_proj'),child('out_proj'));edge('norm','proj');node('out','Output hidden states',450,1150);edge('proj','out');
  note='Sequence/prefill uses the chunk delta rule; a cached single-token step uses the recurrent delta rule and convolution state. Q/K heads are repeated when value heads outnumber key heads. These branches follow the native forward implementation.';
 }
 else if(type==='Conv3d' || type==='Conv1d')chain([['Input',`${a.in_channels} channels`],[type,`Kernel [${a.kernel_size}]; stride [${a.stride}]; groups ${a.groups}`],['Output',`${a.out_channels} channels`]]);
 else {chain([['Input','See the implementation below'],[type || 'Component','Native forward implementation'],['Output','See exact source for its transformations']]);note='A detailed functional diagram is not defined for this component type. Its exact forward source and saved weights are shown below.';}
 const spec={nodes,edges,width,height,note,module,source};annotatePopupShapes(spec,path,options);annotateBlockMath(spec,options);
 for(const n of nodes){
  if(type==='Qwen3_5GatedDeltaNet'&&n.id==='decay')n.parameterNames=[path+'.A_log',path+'.dt_bias'];
  if((type==='LayerNorm'&&n.id==='step3')||(type.includes('RMSNorm')&&n.id==='step2')){
   n.parameterNames=data.tensors.filter(t=>t.name===path+'.weight'||t.name===path+'.bias').map(t=>t.name);
  }
 }
 return spec;
}
function drawPopup(spec){
 const graph=$('popupGraph');graph.replaceChildren();
 // Swap the flow axes while keeping every block and its labels upright.
 const minX=Math.min(...spec.nodes.map(n=>n.x));
 const columns=[...new Set(spec.nodes.map(n=>n.y))].sort((a,b)=>a-b),positions=new Map();let columnX=30;
 for(const column of columns){positions.set(column,columnX);columnX+=Math.max(...spec.nodes.filter(n=>n.y===column).map(n=>n.w))+150;}
 spec.nodes=spec.nodes.map(n=>({...n,x:positions.get(n.y),y:30+(n.x-minX)*.65}));
 spec.width=Math.max(...spec.nodes.map(n=>n.x+n.w))+30;spec.height=Math.max(...spec.nodes.map(n=>n.y+n.h))+30;
 graph.setAttribute('viewBox',`0 0 ${spec.width} ${spec.height}`);
 const defs=svg('defs'),marker=svg('marker',{id:'popupArrow',markerWidth:8,markerHeight:8,viewBox:'0 0 8 8',refX:8,refY:4,orient:'auto'});marker.append(svg('path',{d:'M0,0 L8,4 L0,8 Z',fill:'#8796bd'}));defs.append(marker);graph.append(defs);
 for(const e of spec.edges){const a=spec.nodes.find(n=>n.id===e.from),b=spec.nodes.find(n=>n.id===e.to);const ax=a.x+a.w,ay=a.y+a.h/2,bx=b.x,by=b.y+b.h/2;const p=svg('path',{d:architectureConnectionPath(ax,ay,bx,by),class:'architecture-edge','marker-end':'url(#popupArrow)','data-from':e.from,'data-to':e.to});graph.append(p);const shape=e.from==='qproj'&&e.to==='gate'?b.shapes.input:(['q','k','val'].includes(e.to)?b.shapes.input:a.shapes.output);appendConnectionShape(graph,p,shape);if(e.label)graph.append(svg('text',{x:(ax+bx)/2+10,y:(ay+by)/2,class:'edge-label'},e.label));}
 for(const n of spec.nodes){const fundamental=fundamentalKind(n),clickable=(n.path && nativeModule(n.path))||fundamental;const g=architectureBlock({x:n.x,y:n.y,w:n.w,h:n.h,title:n.label,subtitle:n.sub,formula:n.formula,io:n.io,titleY:27,subtitleY:48,classes:'popup-node'+(clickable?' clickable':''),attributes:{'data-node':n.id,'data-layout-column':n.x,...(clickable?{role:'button',tabindex:0,'aria-label':'Expand '+n.label}:{})}});appendShapeLabels(g,n.x,n.y+68,n.w,n.shapes,7);if(clickable){g.onclick=()=>{const parent=popupHistory.at(-1);openComponent(n.label,n.path||parent.path,n.parameterNames||(n.path?[n.path]:[]),{inputShape:n.shapes.input,outputShape:n.shapes.output,operationLabel:n.label,operationDescription:n.sub,...(fundamental?{fundamental,formula:n.formula,vision:spec.source?.name.includes('Vision')}:{})},true);};g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();g.onclick();}};}graph.append(g);}
}
function openComponent(title,path,prefixes=[path],options={},nested=false){
 $('layerPicker').hidden=true;$('blockFlow').replaceChildren();$('detailTitle').textContent=title;
 const selectedModule=nativeModule(path),selectedType=selectedModule&&data.implementation.classes[selectedModule.class]?.name;
 $('detailInfo').textContent=options.residual?'Identity shortcut with element-wise addition.':`${selectedType || 'Component'} - ${path}`;
 showTensors(data.tensors.filter(t=>prefixes.some(p=>t.name===p||t.name.startsWith(p+'.'))));showSource(path);
 document.querySelectorAll('.component-atom').forEach(node=>node.classList.toggle('selected',node.dataset.component===path));
 if(!nested)popupHistory.length=0;popupHistory.push({title,path,prefixes,options});renderComponentPopup();
 const dialog=$('componentDialog');if(!dialog.open){dialog.showModal();compactArchitectureBlocks($('popupGraph'));}popupPanel.reset();
}
function renderComponentPopup(){
 const entry=popupHistory.at(-1),spec=blueprint(entry.path,entry.options);
 $('popupTitle').textContent=entry.title;$('popupSubtitle').textContent=entry.path;$('popupNote').textContent=spec.note;
 $('popupSourceLocation').textContent=spec.source?`${spec.source.file}:${spec.source.line}`:'';$('popupSource').textContent=spec.source?.code || 'This is a functional addition, not a separately parameterized module.';
 $('popupBack').hidden=popupHistory.length<2;
 $('neuronControls')?.remove();$('fundamentalToggle')?.remove();
 const isLinear=spec.source?.name==='Linear',isMLP=spec.source?.name.endsWith('MLP');
 if(entry.options.fundamental||isLinear||['Conv1d','Conv2d','Conv3d','Embedding'].includes(spec.source?.name))drawFundamental(entry,spec);else drawPopup(spec);
 if(isMLP&&!entry.options.fundamental){
  const button=document.createElement('button');button.id='fundamentalToggle';button.className='secondary';button.textContent='Inspect individual neurons';
  button.onclick=()=>openComponent(entry.title+' neurons',entry.path,entry.prefixes,{...entry.options,fundamental:'neurons'},true);$('popupPanel').prepend(button);
 }
 $('popupWeights').replaceChildren();
 const ts=data.tensors.filter(t=>entry.prefixes.some(p=>t.name===p||t.name.startsWith(p+'.')));
 const heading=document.createElement('h3');heading.textContent=`Weights (${ts.length})`;$('popupWeights').append(heading);
 for(const t of ts){const row=document.createElement('div');row.className='tensor';const code=document.createElement('code');code.textContent=t.name;const meta=document.createElement('p');meta.textContent=`[${t.shape.join(' x ')}] ${t.dtype}`;row.append(code,meta);for(const[label,page]of[['Matrix','safetensors.html'],['3D terrain','terrain.html']]){const a=document.createElement('a');a.textContent=label;a.href=link(page,t.name,t.file);row.append(a);}$('popupWeights').append(row);}
 if($('componentDialog').open)compactArchitectureBlocks($('popupGraph'));
 $('componentDialog').scrollTop=0;const content=$('componentDialog').querySelector('.window-content');if(content)content.scrollTop=0;popupPanel.reset();
}
$('popupClose').onclick=()=>$('componentDialog').close();
$('popupBack').onclick=()=>{popupHistory.pop();renderComponentPopup();};
$('componentDialog').addEventListener('click',e=>{if(e.target!==$('componentDialog'))return;const r=e.target.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.target.close();});

if(typeof data!=='undefined' && data)resetArchitectureZoom();
