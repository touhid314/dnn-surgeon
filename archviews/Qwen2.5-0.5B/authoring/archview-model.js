// Model-specific generation runs once. The reader below uses only saved recipes.
const buildBlueprint=blueprint;
function buildModelArchview(){
 const doc=exportNativeArchview();
 doc.context=structuredClone(data);doc.checkpoint=selectedFile;
 for(const module of data.implementation.modules){
  const graph=doc.graphs['module:'+module.name];
  graph.recipe=buildBlueprint(module.name);
  if(/\.layers\.\d+$|\.blocks\.\d+$/.test(module.name))graph.residualRecipe=buildBlueprint(module.name,{residual:true});
 }
 for(const graph of Object.values(doc.graphs))for(const node of graph.recipe?.nodes||[]){
  const child=doc.graphs['module:'+node.path];
  if(child&&node.shapes?.input){
   child.variants ||= {};
   child.variants[node.shapes.input] ||= buildBlueprint(node.path,{inputShape:node.shapes.input,outputShape:node.shapes.output});
  }
 }
 const graph=$('architectureGraph'),copy=graph.cloneNode(true),bindings=[];
 const prefix=data.config.model_type==='qwen3_5'?'model.language_model':'model';
 const tied=(data.config.text_config||data.config).tie_word_embeddings||data.config.tie_word_embeddings;
 for(const element of copy.querySelectorAll('.architecture-stage,.component-atom,.residual-addition')){
  const id='action'+bindings.length;element.dataset.archviewAction=id;
  const block=element.dataset.block,container=element.closest('.decoder-layer');
  let path=element.dataset.component;
  if(!path&&container){const blockId=container.dataset.block;path=blockId.startsWith('vision-')?'model.visual.blocks.'+blockId.slice(7):prefix+'.layers.'+blockId.slice(8);}
  if(!path)path=({embedding:prefix+'.embed_tokens',patches:'model.visual.patch_embed',merger:'model.visual.merger',norm:prefix+'.norm',head:tied?prefix+'.embed_tokens':'lm_head'})[block];
  bindings.push({id,title:element.querySelector('.stage-title,.residual-op-label')?.textContent||'Identity residual addition',path,
   options:element.classList.contains('residual-addition')?{residual:true}:{},
   inspectOnly:element.classList.contains('decoder-layer')||!path,
   description:element.querySelector('.stage-subtitle')?.textContent||'',prefixes:element.classList.contains('residual-addition')?[]:path?[path]:[]});
 }
 doc.graphs[doc.root].presentation={svg:copy.innerHTML,viewBox:graph.getAttribute('viewBox'),bindings};
 // Preserve hidden duplicate labels without allowing arbitrary inline CSS.
 for(const label of copy.querySelectorAll('[style]')){if(label.style.display==='none')label.setAttribute('display','none');label.removeAttribute('style');}
 doc.graphs[doc.root].presentation.svg=copy.innerHTML;
 return doc;
}

// Reuse the existing panels and primitive visualizers; no Qwen blueprint runs here.
blueprint=function(path,options={}){
 if(!activeArchview?.context)return buildBlueprint(path,options);
 const graph=activeArchview.graphs['module:'+path],recipe=options.residual?graph?.residualRecipe:graph?.variants?.[options.inputShape]||graph?.recipe;
 if(!recipe)throw Error('This Archview has no saved diagram for '+path);
 return structuredClone(recipe);
};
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
 if(state.ready)return loadArchview(state.id);
 activeArchview=null;document.getElementById('archviewHtml')?.remove();$('popupPanel').hidden=false;
 await originalLoad(file);
 if(!$('error').hidden||!data||selectedFile!==file||!data.implementation.available||!['qwen2','qwen3','qwen3_5'].includes(data.config.model_type))return;
 const response=await fetch('/api/archviews/model',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({file,document:buildModelArchview()})}),result=await response.json();
 if(!response.ok)throw Error(result.detail);
 await loadArchview(result.id);
 }catch(error){$('error').hidden=false;$('error').textContent=error.message;}
};
const archviewBack=$('popupBack').onclick;
$('popupBack').onclick=()=>{if(activeArchview?.context)originalBack();else archviewBack();};
