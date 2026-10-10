function updateModelNavigation() {
  const file=document.getElementById('fileSelect')?.value;
  if(!file)return;
  const tensor=document.getElementById('tensorName')?.textContent;
  for(const a of document.querySelectorAll('header a')) {
    const page=a.getAttribute('href')?.split('?')[0];
    if(['architecture.html','safetensors.html','terrain.html'].includes(page)) a.href=page+'?'+new URLSearchParams({file,...(tensor && page!=='architecture.html'?{tensor}:{})});
  }
}
document.getElementById('fileSelect')?.addEventListener('change',updateModelNavigation);
new MutationObserver(updateModelNavigation).observe(document.getElementById('tensorName'),{childList:true});
