// Shared viewport, zoom controls and block renderer for overview and drill-down.
class ArchitecturePanel {
 constructor(host,{graphId,label,controlPrefix=''}){
  this.zoom=1;
  this.host=host;
  host.classList.add('architecture-panel');
  const toolbar=document.createElement('div');toolbar.className='zoom-toolbar';
  const hint=document.createElement('span');hint.textContent='Wheel: horizontal scroll / Ctrl + wheel: zoom';this.hint=hint;this.flowDirection='horizontal';toolbar.append(hint);
  const button=(suffix,text,aria,action)=>{
   const b=document.createElement('button');b.type='button';b.className='secondary';b.id=controlPrefix+suffix;b.textContent=text;b.setAttribute('aria-label',aria);b.onclick=action;toolbar.append(b);return b;
  };
  button('zoomOut','−','Zoom out',()=>this.setZoom(this.zoom/1.2));
  this.output=document.createElement('output');this.output.id=controlPrefix+'zoomLevel';this.output.value='100%';toolbar.append(this.output);
  button('zoomIn','+','Zoom in',()=>this.setZoom(this.zoom*1.2));
  button('zoomReset','Reset','Reset zoom',()=>this.reset());
  button('zoomFit','Fit','Fit entire architecture',()=>this.fit());
  this.fullscreenButton=button('fullscreen','Fullscreen','Enter fullscreen',async()=>{
   try{
    if(document.fullscreenElement===host)await document.exitFullscreen();
    else await host.requestFullscreen();
   }catch(error){
    this.fullscreenStatus.textContent='Fullscreen is unavailable in this browser.';
   }
  });
  this.fullscreenButton.setAttribute('aria-pressed','false');
  this.fullscreenStatus=document.createElement('span');this.fullscreenStatus.className='fullscreen-status';this.fullscreenStatus.setAttribute('role','status');toolbar.append(this.fullscreenStatus);
  document.addEventListener('fullscreenchange',()=>{
   const active=document.fullscreenElement===host;
   this.fullscreenButton.textContent=active?'Exit fullscreen':'Fullscreen';
   this.fullscreenButton.setAttribute('aria-label',active?'Exit fullscreen':'Enter fullscreen');
   this.fullscreenButton.setAttribute('aria-pressed',String(active));
   this.fullscreenStatus.textContent='';
   requestAnimationFrame(()=>{if(this.fitted)this.fit();else this.setZoom(this.zoom);});
  });
  host.closest('dialog')?.addEventListener('close',()=>{
   if(document.fullscreenElement===host)document.exitFullscreen().catch(()=>{});
  });
  this.viewport=document.createElement('div');this.viewport.className='architecture-viewport';
  this.graph=document.createElementNS('http://www.w3.org/2000/svg','svg');this.graph.id=graphId;this.graph.classList.add('architecture-canvas');this.graph.setAttribute('role','img');this.graph.setAttribute('aria-label',label);
  this.viewport.append(this.graph);host.append(toolbar,this.viewport);
  this.viewport.addEventListener('wheel',e=>{
   e.preventDefault();
   if(e.ctrlKey){this.setZoom(this.zoom*Math.exp(-e.deltaY*.002),{x:e.clientX,y:e.clientY});return;}
   const unit=e.deltaMode===1?16:e.deltaMode===2?this.viewport.clientWidth:1;
   if(this.flowDirection==='vertical'&&!e.shiftKey){this.viewport.scrollTop+=e.deltaY*unit;this.viewport.scrollLeft+=e.deltaX*unit;}
   else this.viewport.scrollLeft+=(Math.abs(e.deltaX)>Math.abs(e.deltaY)?e.deltaX:e.deltaY)*unit;
  },{passive:false});
  let width=this.viewport.clientWidth,height=this.viewport.clientHeight;
  this.observer=new ResizeObserver(()=>{const resized=width!==this.viewport.clientWidth||(document.fullscreenElement===host&&height!==this.viewport.clientHeight);width=this.viewport.clientWidth;height=this.viewport.clientHeight;if(resized){if(this.fitted)this.fit();else this.setZoom(this.zoom);}});this.observer.observe(this.viewport);
 }
 setFlowDirection(direction){
  this.flowDirection=direction;
  this.hint.textContent=`Wheel: ${direction} scroll / Ctrl + wheel: zoom`;
  this.graph.dataset.flowDirection=direction;
 }
 baseWidth(v){
  if(this.flowDirection==='vertical')return v.width;
  if(document.fullscreenElement===this.host&&v.width>v.height)return Math.max(this.viewport.clientWidth,v.width*this.viewport.clientHeight/v.height);
  return v.width>v.height?Math.max(this.viewport.clientWidth,v.width*Math.min(1,Math.min(650,innerHeight*.65)/v.height)):this.viewport.clientWidth;
 }
 setZoom(value,anchor,fitting=false){
  const v=this.graph.viewBox.baseVal;if(this.graph.hidden || !v.width || !this.viewport.clientWidth)return;
  this.fitted=fitting;
  if(!Number.isFinite(value)||value<=0)return;
  const next=fitting?value:Math.max(.05,Math.min(4,value)),ratio=next/this.zoom;
  const bounds=this.viewport.getBoundingClientRect(),rect=this.graph.getBoundingClientRect();
  const ax=anchor?.x ?? bounds.left+this.viewport.clientWidth/2,ay=anchor?.y ?? bounds.top+Math.min(this.viewport.clientHeight,400)/2;
  const left=this.viewport.scrollLeft+(ax-rect.left)*(ratio-1),top=this.viewport.scrollTop+(ay-rect.top)*(ratio-1);
  this.zoom=next;
  const baseWidth=this.baseWidth(v);
  const width=baseWidth*next;
  this.graph.style.width=width+'px';this.graph.style.height=width*v.height/v.width+'px';
  this.viewport.scrollLeft=left;this.viewport.scrollTop=top;this.output.value=Number((next*100).toPrecision(3))+'%';
 }
 fit(){
  const v=this.graph.viewBox.baseVal;if(this.graph.hidden || !v.width || !this.viewport.clientWidth)return;
  const base=this.baseWidth(v),availableWidth=this.viewport.clientWidth;
  const availableHeight=this.viewport.clientHeight;
  if(!availableHeight)return;
  this.setZoom(Math.min(availableWidth/base,availableHeight/(base*v.height/v.width)),undefined,true);
  this.viewport.scrollLeft=0;this.viewport.scrollTop=0;
 }
 reset(){this.zoom=1;this.setZoom(1);this.viewport.scrollTop=0;this.viewport.scrollLeft=0;}
}
function architectureConnectionPath(x1,y1,x2,y2){
 if(x1===x2 || y1===y2)return `M${x1},${y1} L${x2},${y2}`;
 const mid=x2-8*Math.sign(x2-x1);
 return `M${x1},${y1} H${mid} V${y2} H${x2}`;
}
function architectureBlock({x,y,w,h,title,subtitle,classes='',attributes={},titleY=24,subtitleY=42,formula,io}){
 const group=svg('g',{class:'architecture-block '+classes+(io?' io-'+io:''),...attributes,...(io?{'data-block-role':io}:{})});
 if(io)group.append(svg('title',{},io==='input'?'Input tensor boundary':'Output tensor boundary'));
 group.append(svg('rect',{x,y,width:w,height:h,rx:io?h/2:14}));
 group.append(svg('text',{x:x+w/2,y:y+titleY,'text-anchor':'middle',class:'stage-title'},title));
 if(formula)appendBlockFormula(group,{x,y:y+33,w,formula});
 else if(subtitle)group.append(svg('text',{x:x+w/2,y:y+subtitleY,'text-anchor':'middle',class:'stage-subtitle'},subtitle));
 return group;
}
function compactArchitectureBlocks(graph){
 const changes=[];
 for(const group of graph.querySelectorAll('.architecture-block:not(.decoder-layer),.component-atom')){
  const rect=group.querySelector(':scope > rect');if(!rect)continue;
  const old={x:+rect.getAttribute('x'),y:+rect.getAttribute('y'),w:+rect.getAttribute('width'),h:+rect.getAttribute('height')};
  let left=Infinity,top=Infinity,right=-Infinity,bottom=-Infinity;
  for(const child of group.children){
   if(child.tagName==='text'){
    const b=child.getBBox();if(!b.width||!b.height)continue;left=Math.min(left,b.x);right=Math.max(right,b.x+b.width);top=Math.min(top,b.y);bottom=Math.max(bottom,b.y+b.height);
   }else if(child.tagName==='foreignObject'){
    const math=child.querySelector('.katex'),scale=graph.getBoundingClientRect().width/graph.viewBox.baseVal.width;
    if(!math||!scale)continue;
    const b=math.getBoundingClientRect(),width=b.width/scale,height=b.height/scale,cx=old.x+old.w/2;
    const y=+child.getAttribute('y');left=Math.min(left,cx-width/2);right=Math.max(right,cx+width/2);top=Math.min(top,y);bottom=Math.max(bottom,y+height);
   }
  }
  if(!Number.isFinite(left))continue;
  const paddingX=group.classList.contains('component-atom')?10:14,paddingY=group.classList.contains('component-atom')?8:10;
  const next={x:left-paddingX,y:top-paddingY,w:right-left+2*paddingX,h:bottom-top+2*paddingY};
  const shift=old.y+old.h/2-(next.y+next.h/2);
  next.y+=shift;
  for(const child of group.children)if(child.tagName==='text'||child.tagName==='foreignObject')child.setAttribute('y',+child.getAttribute('y')+shift);
  for(const child of group.children)if(child.tagName==='foreignObject'){child.setAttribute('x',next.x+paddingX);child.setAttribute('width',next.w-2*paddingX);}
  for(const[key,value]of Object.entries({x:next.x,y:next.y,width:next.w,height:next.h,rx:group.dataset.blockRole?next.h/2:6}))rect.setAttribute(key,value);
  changes.push({old,next});
 }
 for(const group of graph.querySelectorAll('.decoder-layer')){
  const rect=group.querySelector(':scope > rect');
  const old={x:+rect.getAttribute('x'),y:+rect.getAttribute('y'),w:+rect.getAttribute('width'),h:+rect.getAttribute('height')};
  const content=[...group.children].filter(c=>c.matches('text:not(.connection-shape-label),.component-atom,.residual-addition,.residual-skip'));
  const boxes=content.map(c=>c.getBBox()).filter(b=>b.width||b.height);
  const x=Math.min(...boxes.map(b=>b.x))-14,y=Math.min(...boxes.map(b=>b.y))-10;
  const next={x,y,w:Math.max(...boxes.map(b=>b.x+b.width))-x+14,h:Math.max(...boxes.map(b=>b.y+b.height))-y+10};
  rect.setAttribute('x',next.x);rect.setAttribute('y',next.y);rect.setAttribute('width',next.w);rect.setAttribute('height',next.h);rect.setAttribute('rx',8);changes.push({old,next,container:true});
 }
 const anchor=(point)=>{
  for(const{old,next,container}of changes){
   if(point.y>=old.y-5&&point.y<=old.y+old.h+5){
    if(Math.abs(point.x-old.x)<5)return {x:next.x,y:container?point.y:next.y+next.h/2};
    if(Math.abs(point.x-old.x-old.w)<5)return {x:next.x+next.w,y:container?point.y:next.y+next.h/2};
   }
   if(point.x>=old.x-5&&point.x<=old.x+old.w+5){
    if(Math.abs(point.y-old.y)<5)return {x:next.x+next.w/2,y:next.y};
    if(Math.abs(point.y-old.y-old.h)<5)return {x:next.x+next.w/2,y:next.y+next.h};
   }
  }
  return point;
 };
 for(const path of graph.querySelectorAll('path.architecture-edge,path.block-main-path')){
  const length=path.getTotalLength(),start=path.getPointAtLength(0),end=path.getPointAtLength(length),a=anchor(start),b=anchor(end);
  if(a.x!==start.x||a.y!==start.y||b.x!==end.x||b.y!==end.y){
   // Preserve the long orthogonal vision-to-text route.
   if(path.dataset.visionBridge)path.setAttribute('d',path.getAttribute('d').replace(/^M[-\d.]+,[-\d.]+/,`M${a.x},${a.y}`).replace(/V[-\d.]+$/,`V${b.y}`));
   else path.setAttribute('d',architectureConnectionPath(a.x,a.y,b.x,b.y));
  }
  const label=connectionShapeLabels.get(path);if(label){const midpoint=path.getPointAtLength(path.getTotalLength()/2);label.setAttribute('x',midpoint.x);label.setAttribute('y',midpoint.y-10);}
 }
 tightenArchitectureSpacing(graph);
 arrangeConnectionLabels(graph);
}
function tightenArchitectureSpacing(graph){
 const groups=[...graph.children].filter(n=>n.matches('.architecture-stage,.popup-node'));
 if(!groups.length)return;
 const items=groups.map(group=>({group,rect:group.querySelector(':scope>rect').getBBox(),column:Number(group.dataset.layoutColumn??group.querySelector(':scope>rect').getAttribute('x')),lane:group.dataset.layoutLane||'popup',dx:0,dy:0}));
 const paths=[...graph.children].filter(n=>n.matches('path.architecture-edge'));
 const records=paths.map(path=>{const length=path.getTotalLength(),a=path.getPointAtLength(0),b=path.getPointAtLength(length);const hit=(point)=>items.find(i=>point.x>=i.rect.x-1&&point.x<=i.rect.x+i.rect.width+1&&point.y>=i.rect.y-1&&point.y<=i.rect.y+i.rect.height+1);return {path,a,b,source:hit(a),target:hit(b)};});
 if(items.every(i=>i.lane==='popup')){
  // Place each node immediately after its actual dependencies, rather than
  // reserving a wide column for an unrelated branch at the same step.
  const rows=[...new Set(items.map(i=>Math.round(i.rect.y+i.rect.height/2)))].sort((a,b)=>a-b),centers=new Map();let top=16;
  for(const row of rows){const peers=items.filter(i=>Math.round(i.rect.y+i.rect.height/2)===row),height=Math.max(...peers.map(i=>i.rect.height));centers.set(row,top+height/2);top+=height+16;}
  for(const item of [...items].sort((a,b)=>a.column-b.column)){
   const incoming=records.filter(r=>r.target===item&&r.source),labelWidth=r=>connectionShapeLabels.get(r.path)?.getBBox().width||0;
   let left=Math.max(16,...incoming.map(r=>r.source.rect.x+r.source.dx+r.source.rect.width+Math.max(8,labelWidth(r)+4)));
   item.dy=centers.get(Math.round(item.rect.y+item.rect.height/2))-(item.rect.y+item.rect.height/2);
   const neighbors=items.filter(i=>i!==item&&i.positioned&&Math.abs(i.rect.y+i.dy+ i.rect.height/2-(item.rect.y+item.dy+item.rect.height/2))<(i.rect.height+item.rect.height)/2+8);
   for(const other of neighbors)if(left<other.rect.x+other.dx+other.rect.width+8&&left+item.rect.width>other.rect.x+other.dx-8)left=other.rect.x+other.dx+other.rect.width+8;
   item.dx=left-item.rect.x;item.positioned=true;item.group.setAttribute('transform',`translate(${item.dx},${item.dy})`);
  }
 }else{
 for(const lane of new Set(items.map(i=>i.lane))){
  const columns=[...new Set(items.filter(i=>i.lane===lane).map(i=>i.column))].sort((a,b)=>a-b);let left=30;
  for(const column of columns){
   const peers=items.filter(i=>i.lane===lane&&i.column===column),width=Math.max(...peers.map(i=>i.rect.width));
   for(const item of peers){item.dx=left-item.rect.x;item.group.setAttribute('transform',`translate(${item.dx},0)`);}
   const outgoing=records.filter(r=>peers.includes(r.source)&&r.target?.lane===lane);
   const labelWidth=Math.max(0,...outgoing.map(r=>connectionShapeLabels.get(r.path)?.getBBox().width||0));
   left+=width+Math.max(8,labelWidth+4);
  }
 }
 }
 for(const r of records){
  const ax=r.a.x+(r.source?.dx||0),bx=r.b.x+(r.target?.dx||0),ay=r.a.y+(r.source?.dy||0),by=r.b.y+(r.target?.dy||0);
  if(r.path.dataset.visionBridge)r.path.setAttribute('d',`M${ax},${r.a.y} H${ax+12} V280 H${bx} V${r.b.y}`);
  else r.path.setAttribute('d',architectureConnectionPath(ax,ay,bx,by));
 }
 const old=graph.viewBox.baseVal,right=Math.max(...items.map(i=>i.rect.x+i.dx+i.rect.width))+16,bottom=items.every(i=>i.lane==='popup')?Math.max(...items.map(i=>i.rect.y+i.dy+i.rect.height))+16:old.y+old.height;
 graph.setAttribute('viewBox',`0 ${old.y} ${right} ${bottom-old.y}`);
}
