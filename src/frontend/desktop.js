const appMenus=[...document.querySelectorAll('.app-menu')];
function closeAppMenus(){appMenus.forEach(menu=>menu.open=false);}
appMenus.forEach(menu=>{
 menu.addEventListener('toggle',()=>{if(menu.open)appMenus.filter(other=>other!==menu).forEach(other=>other.open=false);});
 menu.querySelector('.menu-items').addEventListener('click',closeAppMenus);
});
document.addEventListener('click',event=>{if(!event.target.closest('.app-menu'))closeAppMenus();});
document.addEventListener('keydown',event=>{if(event.key==='Escape')closeAppMenus();});
document.querySelectorAll('[data-close-dialog]').forEach(button=>button.onclick=()=>document.getElementById(button.dataset.closeDialog).close());
document.querySelectorAll('[data-app-action]').forEach(button=>button.onclick=()=>{
 switch(button.dataset.appAction){
  case 'zoom-in':overviewPanel.setZoom(overviewPanel.zoom*1.2);break;
  case 'zoom-out':overviewPanel.setZoom(overviewPanel.zoom/1.2);break;
  case 'reset':overviewPanel.reset();break;
  case 'fullscreen':overviewPanel.fullscreenButton.click();break;
  case 'config':document.getElementById('configDialog').showModal();break;
  case 'shortcuts':document.getElementById('controlsDialog').showModal();break;
  case 'inspector':button.setAttribute('aria-pressed',String(!document.body.classList.toggle('inspector-hidden')));break;
 }
});
