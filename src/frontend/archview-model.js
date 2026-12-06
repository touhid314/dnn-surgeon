// Generic package reader. Model diagrams and metadata live in Archview folders.
const drawPortableGraph=drawArchviewGraph;
drawArchviewGraph=function(graph,panel){
 if(!graph.presentation)return drawPortableGraph(graph,panel);
 const parsed=new DOMParser().parseFromString('<svg xmlns="http://www.w3.org/2000/svg">'+graph.presentation.svg+'</svg>','image/svg+xml');
 if(parsed.querySelector('parsererror'))throw Error('Invalid Archview SVG');
 const allowed=new Set(['svg','g','defs','marker','path','rect','circle','text','tspan','title','line','polyline','polygon','ellipse']);
 for(const element of [...parsed.documentElement.querySelectorAll('*')]){
  if(!allowed.has(element.localName)){element.remove();continue;}
  for(const attr of [...element.attributes])if(/^on/i.test(attr.name)||['href','style'].includes(attr.localName)||/url\s*\(/i.test(attr.value)&&!/^url\(#[\w-]+\)$/.test(attr.value))element.removeAttribute(attr.name);
 }
 panel.graph.replaceChildren(...[...parsed.documentElement.childNodes].map(n=>document.importNode(n,true)));
 panel.graph.setAttribute('viewBox',graph.presentation.viewBox);panel.graph.hidden=false;
 for(const action of graph.presentation.bindings){
  const element=[...panel.graph.querySelectorAll('[data-archview-action]')].find(n=>n.dataset.archviewAction===action.id);
  if(!element)continue;
  element.onclick=e=>{e.stopPropagation();if(element.classList.contains('architecture-stage')){panel.graph.querySelectorAll('.architecture-stage').forEach(n=>n.classList.toggle('selected',n===element));}if(action.inspectOnly){const component=data.components.find(c=>c.name===action.path);if(component){$('layerPicker').hidden=true;inspectLayer(component);}else inspectBlock(action.title,action.description,action.prefixes);}else openComponent(action.title,action.path,action.prefixes,action.options);};
  element.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();element.onclick(e);}};
 }
 layoutArchitectureGraph(graph,panel);
 panel.reset();
};
const readArchview=loadArchview;
loadArchview=async function(key){
 await readArchview(key);
 if(!activeArchview.context)return;
 data=structuredClone(activeArchview.context);selectedFile=activeArchview.checkpoint;
 $('weightsLink').hidden=false;$('weightsLink').href=link('safetensors.html');
 $('config').textContent=JSON.stringify(data.config,null,2);
 $('architectureCaption').textContent=`${data.implementation.class} - Archview - Shapes: B = batch, T = text tokens, N = packed vision tokens`;
 const config=data.config.text_config||data.config;
 for(const [label,value] of [['Saved values',fmt(data.elements)],['Tensors',fmt(data.tensors.length)],['Decoder blocks',config.num_hidden_layers],['Hidden size',config.hidden_size]]){
  const item=document.createElement('div'),number=document.createElement('strong'),name=document.createElement('span');number.textContent=value;name.textContent=label;item.append(number,name);$('facts').append(item);
 }
};
load=async function(file){
 try{
 if(file.startsWith('archview:'))return loadArchview(file.slice(9));
 const state=await(await fetch('/api/archviews/model?'+new URLSearchParams({file}))).json();
 if(state.ready){await loadArchview(state.id);if(state.stale)$('architectureCaption').textContent+=' - Checkpoint changed; rebuild this package to update its architecture.';return;}
 activeArchview=null;document.getElementById('archviewHtml')?.remove();$('popupPanel').hidden=false;$('weightsLink').hidden=false;
 return originalLoad(file);
 }catch(error){$('error').hidden=false;$('error').textContent=error.message;}
};
const archviewBack=$('popupBack').onclick;
$('popupBack').onclick=()=>{if(activeArchview?.context)originalBack();else archviewBack();};
