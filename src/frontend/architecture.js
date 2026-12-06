const $=id=>document.getElementById(id);
const SVG='http://www.w3.org/2000/svg';
let data,selectedFile,loadRequest=0;
let suppressComponentPopup=false;
const fmt=n=>Number(n).toLocaleString();
function link(page,tensor,file=selectedFile){return page+'?'+new URLSearchParams({file,...(tensor?{tensor}:{})});}
function svg(tag,attrs={},text){const n=document.createElementNS(SVG,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n;}
const overviewPanel=new ArchitecturePanel($('overviewPanel'),{graphId:'architectureGraph',label:'Overall model architecture'});
function resetArchitectureZoom(){overviewPanel.reset();}
function showSource(prefix){
 const modules=data.implementation.modules || [];
 const m=modules.find(m=>m.name===prefix);
 const source=m&&data.implementation.classes[m.class];
 $('sourceDetails').hidden=!source;$('sourceLocation').textContent=source?`${source.file}:${source.line}`:'';$('forwardSource').textContent=source?.code || '';
}
function showTensors(tensors){
 $('detailTensors').replaceChildren();
 const heading=document.createElement('h3');heading.textContent=`Saved weights (${tensors.length})`;$('detailTensors').append(heading);
 if(!tensors.length){const p=document.createElement('p');p.className='muted';p.textContent='This component has no separately saved weights.';$('detailTensors').append(p);}
 for(const t of tensors){const row=document.createElement('div');row.className='tensor';const name=document.createElement('code');name.textContent=t.name;const meta=document.createElement('p');meta.textContent=`[${t.shape.join(' x ')}] ${t.dtype}`;row.append(name,meta);for(const[label,page]of[['Matrix','safetensors.html'],['3D terrain','terrain.html']]){const a=document.createElement('a');a.textContent=label;a.href=link(page,t.name,t.file);row.append(a);}$('detailTensors').append(row);}
}
function inspectBlock(title,description,prefixes=[],sourcePrefix=prefixes[0]){
 $('layerPicker').hidden=true;$('blockFlow').replaceChildren();$('detailTitle').textContent=title;$('detailInfo').textContent=description;
 showTensors(data.tensors.filter(t=>prefixes.some(p=>t.name===p||t.name.startsWith(p+'.'))));showSource(sourcePrefix);
 if(!suppressComponentPopup && activeArchview?.graphs['module:'+sourcePrefix])openComponent(title,sourcePrefix,prefixes);
}
function inspectLayer(component){
 $('layerPicker').hidden=true;$('detailTitle').textContent=component.name;
 const binding=activeArchview?.graphs[activeArchview.root]?.presentation?.bindings?.find(a=>a.path===component.name);
 $('detailInfo').textContent=binding?.description||component.kind;
 showTensors(component.tensors);showSource(component.name);$('blockFlow').replaceChildren();
}
async function load(file){const request=++loadRequest;selectedFile=file;$('error').hidden=true;history.replaceState(null,'',link('architecture.html'));$('weightsLink').href=link('safetensors.html');try{const r=await fetch('/api/safetensors/architecture?'+new URLSearchParams({file}));const d=await r.json();if(request!==loadRequest)return;if(!r.ok)throw Error(d.detail);data=d;$('modelTitle').textContent=d.model_name;$('facts').replaceChildren();const c=d.config.text_config || d.config;for(const[label,value]of[['Saved values',fmt(d.elements)],['Tensors',fmt(d.tensors.length)],['Decoder blocks',c.num_hidden_layers || '-'],['Hidden size',c.hidden_size || '-']]){const div=document.createElement('div'),strong=document.createElement('strong'),span=document.createElement('span');strong.textContent=value;span.textContent=label;div.append(strong,span);$('facts').append(div);}$('config').textContent=JSON.stringify(d.config,null,2);renderCheckpointStructure();}catch(e){$('error').textContent=e.message;$('error').hidden=false;}}
$('fileSelect').onchange=()=>load($('fileSelect').value);
(async()=>{if(new URLSearchParams(location.search).has('archview'))return;try{const r=await fetch('/api/safetensors/files');const d=await r.json();if(!d.files.length)throw Error('No Safetensors models available.');for(const f of d.files){const o=document.createElement('option');o.value=f.path;o.textContent=f.path;$('fileSelect').append(o);}const preferred=new URLSearchParams(location.search).get('file');if(d.files.some(f=>f.path===preferred))$('fileSelect').value=preferred;await load($('fileSelect').value);}catch(e){$('error').textContent=e.message;$('error').hidden=false;}})();

function renderCheckpointStructure(){
 const graph=$('architectureGraph');graph.hidden=true;$('genericModules').hidden=false;$('genericModules').replaceChildren();
 $('architectureCaption').textContent='Checkpoint structure. Open an Archview package for an authored execution diagram.';
 for(const component of data.components){const button=document.createElement('button');button.className='component';button.textContent=component.name;button.onclick=()=>inspectBlock(component.name,component.kind,[component.name]);$('genericModules').append(button);}
}
