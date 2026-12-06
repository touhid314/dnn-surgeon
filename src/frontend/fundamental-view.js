// Functional operations can be inspected even when they are not nn.Modules.
function fundamentalKind(n){
 if(/Scaled dot-product attention/i.test(n.label))return 'attention';
 if(/RoPE/i.test(n.label))return 'rope';
 if(n.formula)return 'formula';
 if(n.io||n.path&&nativeModule(n.path))return null;
 return 'operation';
}
function drawFundamental(entry,spec){
 const graph=$('popupGraph');graph.replaceChildren();graph.setAttribute('viewBox','0 0 1100 560');
 const kind=entry.options.fundamental || (spec.source?.name==='Linear'?'linear':null);
 if(kind==='operation'||['Conv1d','Conv2d','Conv3d','Embedding'].includes(spec.source?.name)){
  drawOperationDetails(entry,spec,graph);return;
 }
 const text=(x,y,value,size=16)=>graph.append(svg('text',{x,y,fill:'#dedede','font-size':size},value));
 const formula=(value,y=50)=>appendBlockFormula(graph,{x:30,y,w:1040,formula:value,height:90,fontSize:22});
 const line=(x,y,xx,yy,color='#8796bd')=>graph.append(svg('path',{d:`M${x},${y} L${xx},${yy}`,fill:'none',stroke:color,'stroke-width':1}));
 const matrix=(x,y,label,rows,cols,color)=>{
  text(x,y-18,label);for(let r=0;r<rows;r++)for(let c=0;c<cols;c++)graph.append(svg('rect',{x:x+c*25,y:y+r*25,width:23,height:23,rx:2,fill:color,opacity:.35+(r+c)%3*.18}));
 };
 const arrow=(x,y,xx,yy,label)=>{line(x,y,xx,yy);line(xx-9,yy-5,xx,yy);line(xx-9,yy+5,xx,yy);if(label)text(x+10,y-15,label,14);};
 if(kind==='attention'){
  formula(String.raw`A=\operatorname{softmax}\!\left(\frac{QK^{\mathsf T}}{\sqrt{d_k}}+M\right),\qquad O=AV`);
  matrix(45,190,'Q: query tokens × head width',4,3,'#9ed5b6');matrix(335,190,'Kᵀ: head width × key tokens',3,5,'#dbb18b');
  arrow(150,240,310,240,'dot products');matrix(590,190,'Scores: queries × keys',4,5,'#a0afd9');arrow(720,240,890,240,'scale + mask');
  text(880,205,'Row-wise softmax');text(880,240,'Each row sums to 1');
  matrix(120,380,'A: attention probabilities',4,5,'#a0afd9');matrix(455,380,'V: keys × value width',5,3,'#dbb18b');arrow(260,420,430,420,'weighted sum');matrix(815,380,'O: queries × value width',4,3,'#9ed5b6');arrow(560,420,790,420);
  text(35,545,entry.options.vision?'M = 0 within each image/video sequence; sequences are separate.':'Causal M: 0 for allowed keys, −∞ for future or masked keys.',14);
  $('popupNote').textContent='Exact attention equation. Colored cells illustrate tensor dimensions, not checkpoint values. KV heads are repeated to match query heads before this operation; inference dropout is zero.';
 }else if(kind==='rope'){
  formula(String.raw`\begin{bmatrix}x'_i\\x'_{i+d/2}\end{bmatrix}=\begin{bmatrix}\cos\theta_i&-\sin\theta_i\\\sin\theta_i&\cos\theta_i\end{bmatrix}\begin{bmatrix}x_i\\x_{i+d/2}\end{bmatrix}`);
  line(160,350,540,350,'#777');line(350,500,350,160,'#777');arrow(350,350,500,300,'original pair');arrow(350,350,450,205,'rotated pair');
  graph.append(svg('path',{d:'M470,310 A125,125 0 0 0 415,240',stroke:'#dbb18b',fill:'none','stroke-width':2}));text(480,250,'θᵢ');
  text(620,210,'Rotate paired channels of Q and K');text(620,250,'Pairing follows rotate_half: first / second half');text(620,290,'V is unchanged');text(620,330,'Rotation preserves the pair’s length');
  formula(String.raw`x'=x\odot\cos\theta+\operatorname{rotateHalf}(x)\odot\sin\theta`,440);
  $('popupNote').textContent='The rotation shown is illustrative. Position angles come from the model’s rotary embedding; vision and multimodal variants assign positions across their configured axes.';
 }else if(kind==='linear'||kind==='neurons'){
  const network=spec.neurons;
  if(!network){text(40,180,'No neuron network definition is included in this Archview.');return;}
  if(network.formula)formula(network.formula);
  const {layers,links}=network;
  drawCompleteNeuronNetwork(entry,layers,links,graph);

 }else{
  const f=entry.options.formula;formula(f||String.raw`y=f(x)`);
  matrix(150,210,'Input elements',4,4,'#9ed5b6');arrow(280,270,470,270,'element-wise');text(500,280,entry.title);arrow(660,270,850,270);matrix(875,210,'Output elements',4,4,'#dbb18b');
  if(/norm/i.test(entry.title))text(140,450,'Normalization statistics are shared across the configured normalized dimensions.');
  $('popupNote').textContent='The formula describes the operation; colored cells illustrate tensor elements. Refer to the parent implementation for its dtype, epsilon, and broadcasting rules.';
 }
}
