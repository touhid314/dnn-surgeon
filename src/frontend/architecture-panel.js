// Shared viewport, zoom controls and block renderer for overview and drill-down.
class ArchitecturePanel {
 constructor(host,{graphId,label,controlPrefix=''}){
  this.zoom=1;
  host.classList.add('architecture-panel');
  const toolbar=document.createElement('div');toolbar.className='zoom-toolbar';
  const hint=document.createElement('span');hint.textContent='Wheel: horizontal scroll / Ctrl + wheel: zoom';toolbar.append(hint);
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
   this.viewport.scrollLeft+=(Math.abs(e.deltaX)>Math.abs(e.deltaY)?e.deltaX:e.deltaY)*unit;
  },{passive:false});
  let width=this.viewport.clientWidth;
  this.observer=new ResizeObserver(()=>{if(width!==this.viewport.clientWidth){width=this.viewport.clientWidth;if(this.fitted)this.fit();else this.setZoom(this.zoom);}});this.observer.observe(this.viewport);
 }
 baseWidth(v){return v.width>v.height?Math.max(this.viewport.clientWidth,v.width*Math.min(1,Math.min(650,innerHeight*.65)/v.height)):this.viewport.clientWidth;}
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
 // A straight final segment joins the arrow's shaft to its horizontal base.
 const tail=Math.min(18,Math.abs(x2-x1)/3)*Math.sign(x2-x1);
 const end=x2-tail,mid=(x1+end)/2;
 return `M${x1},${y1} C${mid},${y1} ${mid},${y2} ${end},${y2} L${x2},${y2}`;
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
