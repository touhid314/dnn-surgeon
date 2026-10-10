// Flat index/value plot for vector tensors; no perspective or 3D controls.
export class WeightLinePlot {
 constructor(host,{hover,select,zoom}) {
  this.canvas=document.createElement('canvas');this.canvas.className='weight-line-plot';this.canvas.setAttribute('aria-label','Two-dimensional plot of tensor index and weight value');host.append(this.canvas);
  this.selected=null;this.data=null;
  new ResizeObserver(()=>this.draw()).observe(host);
  this.canvas.addEventListener('pointermove',event=>hover(this.point(event),event));
  this.canvas.addEventListener('pointerleave',event=>hover(null,event));
  this.canvas.addEventListener('click',event=>{const point=this.point(event);if(point){this.selected=point.col;this.draw();select(point);}});
  this.canvas.addEventListener('wheel',event=>{
   if(!this.data)return;event.preventDefault();
   const point=this.point(event);if(!point)return;
   const [start,end]=this.domain(),span=end-start;
   const next=Math.min(this.total,262144,Math.max(2,Math.round(span*(event.deltaY<0?0.7:1.4))));
   if(next===span)return;
   const center=(point.bounds[2]+point.bounds[3])/2;
   const left=Math.max(0,Math.min(this.total-next,Math.round(center-next*(center-start)/span)));
   this.xView=[left,left+next];
   zoom([0,1,Math.min(this.total-1,left),Math.min(this.total,left+next)]);
  },{passive:false});
 }
 setData(data,total,scale){this.data=data;this.total=total;this.scale=scale;this.selected=null;this.draw();}
 domain(){return this.xView||this.data.region.slice(2);}
 point(event){
  if(!this.data||!this.bounds)return null;
  const rect=this.canvas.getBoundingClientRect(),x=event.clientX-rect.left,y=event.clientY-rect.top;
  const {left,right,top,bottom}=this.bounds;
  if(x<left||x>right||y<top||y>bottom)return null;
  const data=this.data,[start,end]=this.domain(),source=start+(x-left)/(right-left)*(end-start);
  if(source<data.region[2]||source>=data.region[3])return null;
  let col=0,best=Infinity;
  for(let i=0;i<data.grid_shape[1];i++){const distance=Math.abs((data.col_edges[i]+data.col_edges[i+1])/2-source);if(distance<best){best=distance;col=i;}}
  return {row:0,col,bounds:[0,1,data.col_edges[col],data.col_edges[col+1]],mean:data.values[0][col],min:data.minimums[0][col],max:data.maximums[0][col]};
 }
 draw(){
  const width=this.canvas.clientWidth,height=this.canvas.clientHeight;if(!width||!height||!this.data)return;
  const ratio=Math.min(devicePixelRatio||1,2);this.canvas.width=width*ratio;this.canvas.height=height*ratio;
  const ctx=this.canvas.getContext('2d');ctx.scale(ratio,ratio);ctx.fillStyle='#202020';ctx.fillRect(0,0,width,height);
  const data=this.data,minimum=this.scale.y_min,maximum=this.scale.y_max;
  const [start,end]=this.domain();
  this.canvas.dataset.xRange=JSON.stringify([start,end]);this.canvas.dataset.yRange=JSON.stringify([minimum,maximum]);
  const left=70,right=width-22,top=25,bottom=height-48;this.bounds={left,right,top,bottom};
  const x=value=>left+(value-start)/(end-start)*(right-left);
  const y=value=>bottom-(value-minimum)/(maximum-minimum)*(bottom-top);
  ctx.font='10px Consolas,monospace';ctx.lineWidth=1;
  for(let i=0;i<=5;i++){
   const value=minimum+(maximum-minimum)*i/5,py=y(value);
   ctx.strokeStyle='#353535';ctx.beginPath();ctx.moveTo(left,py);ctx.lineTo(right,py);ctx.stroke();
   ctx.fillStyle='#aaa';ctx.textAlign='right';ctx.fillText(Number(value.toPrecision(4)).toString(),left-9,py+3);
   const index=Math.round(start+(end-start)*i/5),px=x(index);
   ctx.beginPath();ctx.moveTo(px,top);ctx.lineTo(px,bottom);ctx.stroke();ctx.textAlign='center';ctx.fillText(index.toLocaleString('en-US'),px,bottom+17);
  }
  ctx.strokeStyle='#aaa';ctx.lineWidth=1.25;
  if(minimum<=0&&maximum>=0){ctx.beginPath();ctx.moveTo(left,y(0));ctx.lineTo(right,y(0));ctx.stroke();}
  if(start===0){ctx.beginPath();ctx.moveTo(x(0),top);ctx.lineTo(x(0),bottom);ctx.stroke();}
  ctx.fillStyle='#bbb';ctx.textAlign='right';if(minimum<=0&&maximum>=0)ctx.fillText('0',left-9,y(0)+3);
  ctx.fillStyle='#bbb';ctx.textAlign='center';ctx.fillText('Index',(left+right)/2,height-10);
  ctx.save();ctx.translate(15,(top+bottom)/2);ctx.rotate(-Math.PI/2);ctx.fillText('Weight value',0,0);ctx.restore();
  ctx.save();ctx.beginPath();ctx.rect(left,top,right-left,bottom-top);ctx.clip();ctx.lineWidth=1;
  for(let i=0;i<data.grid_shape[1];i++){
   const value=data.values[0][i];if(!Number.isFinite(value))continue;
   const px=x((data.col_edges[i]+data.col_edges[i+1]-1)/2),py=y(value);
   ctx.strokeStyle=value<0?'#efba98':'#a1d9bd';
   if(i&&Number.isFinite(data.values[0][i-1])){ctx.beginPath();ctx.moveTo(x((data.col_edges[i-1]+data.col_edges[i]-1)/2),y(data.values[0][i-1]));ctx.lineTo(px,py);ctx.stroke();}
   if(data.grid_shape[1]===1||this.selected===i){ctx.fillStyle=this.selected===i?'#fff':ctx.strokeStyle;ctx.beginPath();ctx.arc(px,py,2.5,0,Math.PI*2);ctx.fill();}
  }
  ctx.restore();
 }
}
