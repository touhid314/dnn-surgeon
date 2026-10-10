if(new URLSearchParams(location.search).get('embedded')==='1'){
 document.documentElement.classList.add('embedded-view');
 document.addEventListener('DOMContentLoaded',()=>{
  const details=document.querySelector('.header-card');
  const extra=document.createElement('div');extra.className='weight-file-details';
  if(details)details.querySelector('summary').after(extra);
  const facts=document.querySelector('.file-facts');
  const download=document.getElementById('originalDownload');
  if(details&&facts)extra.append(facts);
  if(details&&download)extra.append(download);
  const tensorDownload=document.getElementById('tensorDownload');
  if(details&&tensorDownload)extra.append(tensorDownload);
  const position=document.getElementById('positionLabel');
  const title=document.querySelector('.tensor-title-row');
  if(position&&title)title.append(position);
 });
 document.addEventListener('click',event=>{
  const anchor=event.target.closest('a[href]');if(!anchor||event.button!==0||event.ctrlKey||event.metaKey||event.shiftKey||event.altKey)return;
  const url=new URL(anchor.href,location.href);
  if(url.origin===location.origin&&['/safetensors.html','/terrain.html'].includes(url.pathname)&&window.parent!==window){event.preventDefault();window.parent.openWeightView(url.href);}
 });
 document.addEventListener('keydown',event=>{if(event.key==='Escape'&&window.parent!==window){event.preventDefault();window.parent.document.getElementById('weightDialog')?.close();}});
}
