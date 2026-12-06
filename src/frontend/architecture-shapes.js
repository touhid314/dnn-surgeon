// Shared connection labels; shapes are supplied by the Archview.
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
