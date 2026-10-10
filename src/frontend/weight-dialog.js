const weightDialog=document.createElement('dialog');weightDialog.id='weightDialog';weightDialog.className='weight-dialog';weightDialog.setAttribute('aria-labelledby','weightViewTitle');
const weightHeader=document.createElement('div');weightHeader.className='popup-header';
const weightTitle=document.createElement('h2');weightTitle.id='weightViewTitle';
const weightClose=document.createElement('button');weightClose.className='secondary';weightClose.type='button';weightClose.textContent='Close';weightClose.setAttribute('aria-label','Close weight view');weightClose.onclick=()=>weightDialog.close();
weightHeader.append(weightTitle,weightClose);
const weightFrame=document.createElement('iframe');weightFrame.id='weightViewFrame';weightFrame.title='Weight inspector';weightDialog.append(weightHeader,weightFrame);document.body.append(weightDialog);addWindowChrome(weightDialog,{title:weightTitle,close:weightClose});
const weightSource=document.createElement('select');weightSource.id='weightSourceSelect';weightSource.setAttribute('aria-label','Weight model file');weightSource.disabled=true;weightTitle.after(weightSource);
let weightSourceObserver;
weightFrame.addEventListener('load',()=>{
 weightSourceObserver?.disconnect();
 const heading=weightFrame.contentDocument?.querySelector('.tensor-title-row,.heading');
 if(heading)mountWeightModes(heading);
 const source=weightFrame.contentDocument?.getElementById('fileSelect');
 if(!source){weightSource.replaceChildren();weightSource.disabled=true;return;}
 const sync=()=>{weightSource.replaceChildren(...Array.from(source.options,option=>option.cloneNode(true)));weightSource.value=source.value;weightSource.disabled=!source.options.length;};
 sync();source.addEventListener('change',sync);
 weightSourceObserver=new MutationObserver(sync);weightSourceObserver.observe(source,{childList:true,subtree:true});
});
weightSource.addEventListener('change',()=>{
 const source=weightFrame.contentDocument?.getElementById('fileSelect');if(!source)return;
 source.value=weightSource.value;source.dispatchEvent(new weightFrame.contentWindow.Event('change',{bubbles:true}));
});
let weightModeButtons=[];
function mountWeightModes(heading){
 const modes=document.createElement('div');modes.className='weight-view-modes';modes.setAttribute('role','group');modes.setAttribute('aria-label','Weight visualization');
 weightModeButtons=[];
 const activePath=new URL(weightFrame.src).pathname;
 for(const [label,path] of [['Matrix','/safetensors.html'],['Plot','/terrain.html']]){
  const button=document.createElement('button');button.type='button';button.textContent=label;
  const active=path===activePath;button.classList.toggle('active',active);button.setAttribute('aria-pressed',String(active));button.disabled=active;
  button.addEventListener('click',()=>{
   const url=new URL(weightFrame.src);
   const current=weightFrame.contentDocument;
   const file=current?.getElementById('fileSelect')?.value;
   const tensor=current?.getElementById('tensorName')?.textContent;
   if(file)url.searchParams.set('file',file);
   if(tensor)url.searchParams.set('tensor',tensor);
   url.pathname=path;openWeightView(url.href);
  });
  weightModeButtons.push({button,path});modes.append(button);
 }
 heading.prepend(modes);
}
function openWeightView(href){
 const url=new URL(href,location.href);
 if(url.origin!==location.origin||!['/safetensors.html','/terrain.html'].includes(url.pathname))return;
 url.searchParams.set('embedded','1');
 weightTitle.textContent='Weights';weightFrame.title=url.pathname==='/terrain.html'?'Weight plot':'Weight matrix';
 for(const {button,path} of weightModeButtons){const active=path===url.pathname;button.classList.toggle('active',active);button.setAttribute('aria-pressed',String(active));button.disabled=active;}
 weightSource.disabled=true;weightFrame.src=url.href;if(!weightDialog.open)weightDialog.showModal();
}
document.addEventListener('click',event=>{
 const anchor=event.target.closest('a[href]');if(!anchor||event.button!==0||event.ctrlKey||event.metaKey||event.shiftKey||event.altKey)return;
 const url=new URL(anchor.href,location.href);
 if(url.origin===location.origin&&['/safetensors.html','/terrain.html'].includes(url.pathname)){event.preventDefault();openWeightView(url.href);}
});
weightDialog.addEventListener('close',()=>{weightFrame.src='about:blank';});
weightDialog.addEventListener('click',event=>{if(event.target!==weightDialog)return;const r=weightDialog.getBoundingClientRect();if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)weightDialog.close();});
