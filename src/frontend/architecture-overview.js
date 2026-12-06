// Arrange the outer graph without rotating or rebuilding composite internals.
function layoutArchitectureGraph(graph,panel){
 panel.setFlowDirection(graph.layout?.direction==='horizontal'?'horizontal':'vertical');
 if(panel.flowDirection==='horizontal')return false;
 const canvas=panel.graph;
 const groups=[...canvas.children].filter(n=>n.matches('.architecture-stage,.popup-node'));
 const items=graph.nodes.map(node=>{
  const group=groups.find(g=>(g.dataset.block||g.dataset.node)===node.id);
  if(!group)return null;
  const rect=group.querySelector(':scope>rect');if(!rect)return null;
  const box=rect.getBBox(),matrix=group.transform.baseVal.consolidate()?.matrix;
  const origin=matrix?new DOMPoint(box.x,box.y).matrixTransform(matrix):box;
  return {node,group,x:origin.x,y:origin.y,width:box.width,height:box.height,parents:[],children:[],roots:new Set()};
 }).filter(Boolean);
 if(!items.length)return false;
 const byId=new Map(items.map(item=>[item.node.id,item]));
 const edges=(graph.edges||[]).map(edge=>({edge,source:byId.get(edge.from),target:byId.get(edge.to)})).filter(e=>e.source&&e.target);
 for(const {source,target}of edges){source.children.push(target);target.parents.push(source);}
 const pending=new Map(items.map(item=>[item,item.parents.length]));
 const roots=items.filter(item=>!item.parents.length),queue=[...roots],ordered=[];
 for(const item of roots)item.roots.add(item.node.id);
 while(queue.length){
  const item=queue.shift();ordered.push(item);
  for(const child of item.children){
   for(const root of item.roots)child.roots.add(root);
   pending.set(child,pending.get(child)-1);if(!pending.get(child))queue.push(child);
  }
 }
 // Explicit cyclic presentations retain their authored arrangement.
 if(ordered.length!==items.length){panel.setFlowDirection('horizontal');return false;}
 for(const item of [...ordered].reverse())item.depth=item.children.length?1+Math.max(...item.children.map(child=>child.depth)):0;
 const depth=Math.max(...items.map(item=>item.depth));
 for(const item of ordered)item.rank=panel===overviewPanel?depth-item.depth:item.parents.length?1+Math.max(...item.parents.map(parent=>parent.rank)):0;
 // Separate input branches share a row only where needed and join centrally.
 const columns=roots.map(root=>({id:root.node.id,width:Math.max(0,...items.filter(item=>item.roots.size===1&&item.roots.has(root.node.id)).map(item=>item.width))}));
 const gutter=16,padding=16;
 const headers=[...canvas.children].filter(n=>n.dataset.architectureBefore!==undefined),footers=[...canvas.children].filter(n=>n.dataset.architectureAfter!==undefined);
 const rows=[...new Set(items.map(item=>item.rank))].sort((a,b)=>a-b);
 const splitRows=rows.some(rank=>{
  const peers=items.filter(item=>item.rank===rank);
  return peers.some((a,i)=>peers.slice(i+1).some(b=>[...a.roots].some(root=>b.roots.has(root))));
 });
 // Reuse authored branch columns instead of recentering each row independently.
 const trackKeys=panel!==overviewPanel&&splitRows?[...new Set(rows.flatMap(rank=>{
  const peers=items.filter(item=>item.rank===rank);
  return peers.length>1?peers.filter(item=>item.parents.length===1).map(item=>item.node.column??item.node.x).filter(Number.isFinite):[];
 }))].sort((a,b)=>a-b):[];
 const tracks=trackKeys.map(key=>({key,width:Math.max(0,...items.filter(item=>(item.node.column??item.node.x)===key&&item.parents.length<2).map(item=>item.width))}));
 let trackLeft=padding;
 for(const track of tracks){track.left=trackLeft;track.center=trackLeft+track.width/2;trackLeft+=track.width+gutter;}
 if(tracks.length){
  for(const item of ordered){
   const own=tracks.findIndex(track=>track.key===(item.node.column??item.node.x));
   const childTracks=item.children.map(child=>tracks.findIndex(track=>track.key===(child.node.column??child.node.x))).filter(index=>index>=0);
   item.tracks=item.parents.length>1?new Set(item.parents.flatMap(parent=>[...parent.tracks])):item.parents.length&&item.parents[0].tracks.size>1&&item.parents[0].children.length===1?new Set(item.parents[0].tracks):own>=0?new Set([own]):item.parents.length?new Set(item.parents[0].tracks):new Set(childTracks.length?childTracks:tracks.map((_,i)=>i));
  }
 }
 let width=splitRows?Math.max(...rows.map(rank=>{const peers=items.filter(item=>item.rank===rank);return peers.reduce((sum,item)=>sum+item.width,0)+gutter*(peers.length-1);})):columns.reduce((total,column)=>total+column.width,0)+gutter*(columns.length-1);
 if(tracks.length)width=Math.max(width,trackLeft-padding-gutter);
 const required=Math.max(...items.map(item=>item.width),...[...headers,...footers].map(n=>{const b=n.getBBox();return b.x+b.width-padding;}));
 if(required>width){const extra=(required-width)/columns.length;columns.forEach(column=>column.width+=extra);width=required;}
 let left=padding;
 for(const column of columns){column.left=left;left+=column.width+gutter;}
 let top=Math.max(padding,...headers.map(n=>{const b=n.getBBox();return b.y+b.height+12;}));
 for(const rank of rows){
  const peers=items.filter(item=>item.rank===rank),height=Math.max(...peers.map(item=>item.height));
  const orderedPeers=[...peers].sort((a,b)=>a.y-b.y||a.x-b.x);
  let rowLeft=padding+(width-orderedPeers.reduce((sum,item)=>sum+item.width,0)-gutter*(peers.length-1))/2;
  for(const item of peers){
   const spans=columns.filter(column=>item.roots.has(column.id));
   const start=Math.min(...spans.map(column=>column.left)),end=Math.max(...spans.map(column=>column.left+column.width));
   if(tracks.length){const centers=[...item.tracks].map(index=>tracks[index].center);item.left=(Math.min(...centers)+Math.max(...centers))/2-item.width/2;}
   else if(splitRows){const offset=orderedPeers.slice(0,orderedPeers.indexOf(item)).reduce((sum,peer)=>sum+peer.width+gutter,0);item.left=rowLeft+offset;}
   else item.left=(start+end-item.width)/2;
   item.top=top+(height-item.height)/2;
   const wrapper=svg('g',{'data-overview-node':item.node.id,transform:`translate(${item.left-item.x},${item.top-item.y})`});
   item.group.before(wrapper);wrapper.append(item.group);
  }
  const outgoing=edges.filter(edge=>edge.source.rank===rank);
  top+=height+Math.max(18,...outgoing.map(({edge})=>edge.label?30:18));
 }
 // The saved SVG's outer links and lane captions are replaced; inner links stay.
 for(const child of [...canvas.children])if(child.matches('path.architecture-edge,text'))child.remove();
 const markerId=canvas.id+'OverviewArrow',defs=svg('defs'),marker=svg('marker',{id:markerId,markerWidth:8,markerHeight:8,viewBox:'0 0 8 8',refX:8,refY:4,orient:'auto'});
 marker.append(svg('path',{d:'M0,0 L8,4 L0,8 Z',fill:'#9ba6b9'}));defs.append(marker);canvas.prepend(defs);
 let channel=0;
 for(const {edge,source,target}of edges){
  const x1=source.left+source.width/2,y1=source.top+source.height,x2=target.left+target.width/2,y2=target.top,mid=tracks.length?y2-8:(y1+y2)/2;
  const obstacles=items.filter(item=>item!==source&&item!==target);
  const crosses=obstacles.some(item=>(item.top<mid&&item.top+item.height>y1&&x1>=item.left&&x1<=item.left+item.width)||(item.top<y2&&item.top+item.height>mid&&x2>=item.left&&x2<=item.left+item.width)||(mid>item.top&&mid<item.top+item.height&&Math.max(x1,x2)>item.left&&Math.min(x1,x2)<item.left+item.width));
  const bypass=target.rank-source.rank>1&&crosses,lane=width+padding+16+channel*10;
  if(bypass)channel++;
  const d=bypass?`M${x1},${y1} V${y1+8} H${lane} V${y2-8} H${x2} V${y2}`:x1===x2?`M${x1},${y1} V${y2}`:`M${x1},${y1} V${mid} H${x2} V${y2}`;
  const path=svg('path',{d,class:'architecture-edge','marker-end':`url(#${markerId})`,'data-from':edge.from,'data-to':edge.to});canvas.append(path);
  const shape=edge.shape||source.node.outputShape||source.group.dataset.outputShape||target.node.inputShape||target.group.dataset.inputShape;
  if(shape&&shape!=='unknown'){
   const vertical=x1===x2||bypass;
   const label=svg('text',{x:bypass?lane+5:vertical?x1+5:(x1+x2)/2,y:vertical?mid+3:mid-4,'text-anchor':vertical?'start':'middle',class:'connection-shape-label','font-size':8,fill:'#b5c7df',stroke:'#1e1e1e','stroke-width':3,'paint-order':'stroke','pointer-events':'none'},shape);
   label.append(svg('title',{},'Tensor shape: '+shape));canvas.append(label);
   label.connectionPath=path;
  }
  if(edge.label)canvas.append(svg('text',{x:x2+5,y:y2-5,'text-anchor':'start',class:'edge-label'},edge.label));
 }
 for(const footer of footers){const box=footer.getBBox();footer.setAttribute('transform',`translate(0,${top-box.y+12})`);top+=box.height+24;}
 canvas.dataset.flowDirection='vertical';
 canvas.setAttribute('viewBox',`0 0 ${width+2*padding} ${top}`);
 const occupied=items.map(item=>({x:item.left,y:item.top,width:item.width,height:item.height}));
 const overlaps=(a,b)=>a.x<b.x+b.width+2&&a.x+a.width>b.x-2&&a.y<b.y+b.height+2&&a.y+a.height>b.y-2;
 for(const label of [...canvas.children].filter(n=>n.matches('text.connection-shape-label'))){
  const path=label.connectionPath,length=path.getTotalLength();
  const original={x:label.getAttribute('x'),y:label.getAttribute('y'),anchor:label.getAttribute('text-anchor')};
  let box=label.getBBox();
  if(occupied.some(other=>overlaps(box,other))){
   let found=false;
   for(const t of [.5,.25,.75,.15,.85,.35,.65,.05,.95]){
    const p=path.getPointAtLength(length*t),next=path.getPointAtLength(Math.min(length,length*t+1)),vertical=Math.abs(next.y-p.y)>Math.abs(next.x-p.x);
    for(const side of [1,-1]){
     label.setAttribute('x',vertical?p.x+side*5:p.x);label.setAttribute('y',vertical?p.y+3:p.y-4);
     label.setAttribute('text-anchor',vertical?(side===1?'start':'end'):'middle');box=label.getBBox();
     if(!occupied.some(other=>overlaps(box,other))){found=true;break;}
    }
    if(found)break;
   }
   if(!found){label.setAttribute('x',original.x);label.setAttribute('y',original.y);label.setAttribute('text-anchor',original.anchor);box=label.getBBox();}
  }
  occupied.push(box);
 }
 // Account for labels beside vertical links, without adding frame padding.
 const bounds=canvas.getBBox();
 const minLeft=Math.min(0,bounds.x-4),right=Math.max(width+2*padding,bounds.x+bounds.width+4);
 canvas.setAttribute('viewBox',`${minLeft} 0 ${right-minLeft} ${Math.max(top,bounds.y+bounds.height+4)}`);
 return true;
}
