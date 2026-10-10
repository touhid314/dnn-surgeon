// Details for primitive operations, including operations without an nn.Module.
function drawOperationDetails(entry,spec,graph){
 const a=spec.module?.attributes||{},name=entry.options.operationLabel||spec.source?.name||entry.title;
 const description=entry.options.operationDescription||'';
 const steps=[],formulas=[];let note='';
 const type=spec.source?.name;
 if(/^Conv[123]d$/.test(type)){
  const rank=Number(type[4]),attrs=['in_channels','out_channels','kernel_size','stride','padding','dilation','groups'];
  const missing=attrs.filter(key=>a[key]===undefined);
  if(!missing.length&&typeof a.bias==='boolean'){
   formulas.push(rank===1?String.raw`y_{b,o,t}=\sum_{c\in G(o)}\sum_{j=0}^{K-1}W_{o,c-c_0(o),j}\,x_{b,c,\,ts-p+jd}`+(a.bias?String.raw`+b_o`:''):String.raw`y_{b,o,\mathbf t}=\sum_{c\in G(o)}\sum_{\mathbf j<\mathbf K}W_{o,c-c_0(o),\mathbf j}\,x_{b,c,\,\mathbf t\odot\mathbf s-\mathbf p+\mathbf j\odot\mathbf d}`+(a.bias?String.raw`+b_o`:''));
   formulas.push(String.raw`L_{\rm out}=\left\lfloor\frac{L_{\rm in}+2p-d(K-1)-1}{s}+1\right\rfloor`);
  }
  steps.push(['Input',`${a.in_channels??'unknown'} channels`],['Sliding kernel',`Kernel [${a.kernel_size??'unknown'}]; stride [${a.stride??'unknown'}]`],['Weighted sum',`Groups ${a.groups??'unknown'}; dilation [${a.dilation??'unknown'}]`],['Output',`${a.out_channels??'unknown'} channels; ${a.bias===true?'learned bias':a.bias===false?'no bias':'bias unknown'}`]);
  note=`Padding [${a.padding??'unknown'}]. G(o) contains the output channel's input group; c0(o) is that group's first channel. ${/causal/i.test(name)?'The parent causal operation keeps only the original sequence length after padding; cached steps use convolution state.':''} ${a.groups===a.in_channels?'This layer is depthwise: input channels are processed independently.':''} The diagram illustrates a sliding window, not averaged weights. ${missing.length?'Missing metadata: '+missing.join(', ')+'. No exact convolution formula inferred.':''}`;
  // A spatial window with one highlighted receptive field.
  const windowSize=Math.min(9,a.kernel_size?.[0]||1);
  for(let row=0;row<3;row++)for(let col=0;col<12;col++)graph.append(svg('rect',{x:60+col*34,y:330+row*34,width:30,height:30,rx:3,fill:col>=3&&col<3+windowSize?'#9ed5b6':'#394451',stroke:'#78818c'}));
  graph.append(svg('rect',{x:158,y:324,width:windowSize*34+4,height:110,fill:'none',stroke:'#dbb18b','stroke-width':2}));
  graph.append(svg('text',{x:60,y:475,fill:'#ddd','font-size':15},'Highlighted receptive field moves by the configured stride.'));
 }else if(type==='Embedding'||/Embedding lookup/.test(name)){
  formulas.push(String.raw`y_{b,t,:}=W_{\operatorname{tokenID}_{b,t},:}`);
  steps.push(['Token ID','Integer row index'],['Lookup table',`W [${a.num_embeddings??'unknown'}, ${a.embedding_dim??'unknown'}]`],['Selected row','Copy the saved embedding vector']);
  note='Embedding lookup selects a row; it does not multiply an input vector by all weights.';
 }else if(/Gated delta rule/i.test(name)){
  formulas.push(String.raw`\widetilde S_t=e^{g_t}S_{t-1},\quad\delta_t=\beta_t(v_t-k_t^{\mathsf T}\widetilde S_t)`);
  formulas.push(String.raw`S_t=\widetilde S_t+k_t\delta_t^{\mathsf T},\qquad o_t=q_t^{\mathsf T}S_t`);
  steps.push(['Prior state','Key x value memory'],['Decay','Multiply state by exp(g)'],['Delta update','Correct predicted value with beta'],['Readout','Query reads updated state']);
  note='Qwen3.5 recurrent update, verified against the installed implementation. Q/K are L2-normalized; Q is scaled by 1/sqrt(head_k_dim). Prefill uses the equivalent chunk computation. Cached decoding carries the state forward.';
 }else if(/recurrent state/i.test(name)){
  steps.push(['Cache input','Previous key x value state'],['Recurrent update','Read by the delta-rule operation'],['Cache output','Store the updated state']);
  note='The cache is runtime state, not a separately saved learned weight. A new sequence initializes state; cached decoding reuses its prior state.';
 }else if(/heads|reshape|split|flatten|grouping/i.test(name)){
  steps.push(['Input layout',entry.options.inputShape||'See parent tensor shape'],[name,description||'Reindex or group elements'],['Output layout',entry.options.outputShape||'See parent tensor shape']);
  note=/Spatial grouping/i.test(name)?'Group spatially adjacent tokens into a larger channel vector using the native merger layout. Values are rearranged, not averaged.':/heads/i.test(name)?'Split the projected feature axis into head count and head width, then transpose axes for attention. KV-head repetition and cache updates are handled in the parent attention implementation.':'Split, reshape, flatten, and transpose rearrange tensor elements; they do not introduce learned parameters. Exact ordering is shown in the parent forward source.';
 }else{
  steps.push(['Input',entry.options.inputShape||'Native input'],[name,description||'Native operation'],['Output',entry.options.outputShape||'Native output']);
  note='This operation is shown with its available tensor shapes, description, parameters, and native forward source. An unverified mathematical definition is not inferred.';
 }
 graph.setAttribute('viewBox','0 0 1100 580');
 formulas.forEach((formula,i)=>appendBlockFormula(graph,{x:20,y:20+i*65,w:1060,formula,height:60,fontSize:18}));
 const y=190,w=220,gap=(1040-steps.length*w)/Math.max(1,steps.length-1);
 steps.forEach(([title,subtitle],i)=>{
  const x=30+i*(w+gap);graph.append(architectureBlock({x,y,w,h:90,title,subtitle,titleY:28,subtitleY:54,classes:'popup-node',attributes:{'data-layout-column':x}}));
  if(i){const path=svg('path',{d:`M${x-gap},${y+45} H${x}`,class:'architecture-edge',stroke:'#9ba6b9',fill:'none','stroke-width':1.5});graph.append(path);appendConnectionShape(graph,path,i===1?entry.options.inputShape:i===steps.length-1?entry.options.outputShape:null);}
 });
 const attrs=Object.entries(a).map(([key,value])=>`${key}: ${JSON.stringify(value)}`).join(' | ');
 const metadata=svg('foreignObject',{x:30,y:500,width:1040,height:70});const div=document.createElementNS('http://www.w3.org/1999/xhtml','div');div.style.cssText='font:13px monospace;color:#bbb;overflow-wrap:anywhere';div.textContent=attrs;metadata.append(div);graph.append(metadata);
 $('popupNote').textContent=note;
}
