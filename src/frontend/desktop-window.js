// Shared desktop window chrome for component, utility and weight dialogs.
function addWindowChrome(dialog,{title,close,back}){
 dialog.classList.add('desktop-window');
 const content=document.createElement('div');content.className='window-content';
 while(dialog.firstChild)content.append(dialog.firstChild);
 const bar=document.createElement('div');bar.className='window-titlebar';
 const actions=document.createElement('div');actions.className='window-actions';
 if(back){
  back.classList.add('window-back');back.replaceChildren();
  back.setAttribute('aria-label','Back');back.title='Back';
  const icon=document.createElementNS('http://www.w3.org/2000/svg','svg');
  icon.setAttribute('viewBox','0 0 24 24');icon.setAttribute('width','18');icon.setAttribute('height','18');icon.setAttribute('aria-hidden','true');
  const arrow=document.createElementNS('http://www.w3.org/2000/svg','path');
  arrow.setAttribute('d','M19 12H5 M12 5l-7 7 7 7');arrow.setAttribute('fill','none');arrow.setAttribute('stroke','currentColor');arrow.setAttribute('stroke-width','1.8');arrow.setAttribute('stroke-linecap','round');arrow.setAttribute('stroke-linejoin','round');
  icon.append(arrow);back.append(icon);bar.append(back);
 }
 title.classList.add('window-title');bar.append(title);
 const maximize=document.createElement('button');maximize.type='button';maximize.className='window-maximize';maximize.textContent='\u25a1';maximize.setAttribute('aria-label','Maximize window');maximize.setAttribute('aria-pressed','false');
 maximize.onclick=()=>{const expanded=dialog.classList.toggle('window-maximized');maximize.textContent=expanded?'\u2750':'\u25a1';maximize.setAttribute('aria-label',expanded?'Restore window':'Maximize window');maximize.setAttribute('aria-pressed',String(expanded));};
 close.classList.add('window-close');close.textContent='\u00d7';if(!close.hasAttribute('aria-label'))close.setAttribute('aria-label','Close window');
 actions.append(maximize,close);bar.append(actions);dialog.append(bar,content);
 // Remove empty headers after moving their controls into the title bar.
 content.querySelector('.popup-header,.utility-heading')?.remove();
 dialog.addEventListener('close',()=>{dialog.classList.remove('window-maximized');maximize.textContent='\u25a1';maximize.setAttribute('aria-label','Maximize window');maximize.setAttribute('aria-pressed','false');});
 return content;
}
for(const id of ['componentDialog','configDialog','controlsDialog']){
 const dialog=document.getElementById(id);if(!dialog)continue;
 const header=dialog.querySelector('.popup-header,.utility-heading');
 const subtitle=header.querySelector('#popupSubtitle');if(subtitle)header.after(subtitle);
 addWindowChrome(dialog,{title:header.querySelector('h2'),close:header.querySelector('#popupClose,[data-close-dialog]'),back:header.querySelector('#popupBack')});
}
