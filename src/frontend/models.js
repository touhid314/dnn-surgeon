const box = document.getElementById('models');
const error = document.getElementById('error');
const showError = e => { error.textContent = e.message; error.hidden = false; };
async function request(url, options) { const r = await fetch(url, options); const data = await r.json(); if (!r.ok) throw Error(data.detail || 'Could not open model'); return data; }
async function loadModels() {
  error.hidden = true;
  try {
    const data = await request('/api/safetensors/files'); box.replaceChildren();
    const groups = new Map();
    for (const file of data.files) {
      // Only numbered shards are combined; standalone files remain distinct.
      const key = /-\d+-of-\d+\.safetensors$/.test(file.path) ? file.path.slice(0,file.path.lastIndexOf('/')) : file.path;
      if (!groups.has(key)) groups.set(key, []); groups.get(key).push(file);
    }
    for (const [key, files] of groups) {
      const card = document.createElement('article'); card.className = 'model-card';
      const badge = document.createElement('div'); badge.className = 'eyebrow'; badge.textContent = 'SAFETENSORS CHECKPOINT';
      const title = document.createElement('h2'); title.textContent = files[0].path.startsWith('opened/') ? files[0].path.split('/').at(-1) : key.replace(/\/model\.safetensors$/, '');
      const meta = document.createElement('div'); meta.className = 'muted'; meta.textContent = `${(files.reduce((n,f)=>n+f.size_bytes,0)/1e9).toFixed(2)} GB \u00b7 ${files.length} weight file${files.length === 1 ? '' : 's'}`;
      const a=document.createElement('a');a.className='button';a.textContent='Open model';a.href='architecture.html?'+new URLSearchParams({file:files[0].path});
      card.append(badge,title,meta,a); box.append(card);
    }
    if (!groups.size) box.textContent = 'No models yet. Open a local Safetensors file above.';
  } catch(e) { box.replaceChildren(); showError(e); }
}
document.getElementById('refresh').onclick = loadModels;
document.getElementById('openForm').onsubmit = async e => {
  e.preventDefault(); const button = document.getElementById('openButton'); button.disabled = true; error.hidden = true;
  try { const data = await request('/api/safetensors/open', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:document.getElementById('modelPath').value})}); location.href = 'architecture.html?' + new URLSearchParams({file:data.file}); }
  catch(e) { showError(e); button.disabled = false; }
};
loadModels();
document.getElementById('uploadForm').onsubmit=async e=>{
  e.preventDefault();error.hidden=true;const b=document.getElementById('uploadButton');b.disabled=true;
  const body=new FormData();for(const f of document.getElementById('weightUploads').files)body.append('weights',f);
  for(const f of document.getElementById('sidecarUploads').files)body.append('sidecars',f);
  document.getElementById('uploadStatus').textContent='Uploading and validating model files...';
  try {const d=await request('/api/safetensors/upload',{method:'POST',body});location.href='architecture.html?'+new URLSearchParams({file:d.file});}
  catch(e){showError(e);b.disabled=false;document.getElementById('uploadStatus').textContent='Upload failed. Check the files and try again.';}
};
