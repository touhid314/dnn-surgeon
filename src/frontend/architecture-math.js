// Shared KaTeX renderer; formulas come from the Archview.
function appendBlockFormula(group,{x,y,w,formula,height=32,fontSize=13}){
 const foreign=svg('foreignObject',{x:x+8,y,width:w-16,height,class:'block-formula','data-latex':formula});
 const content=document.createElementNS('http://www.w3.org/1999/xhtml','div');content.className='block-formula-content';content.style.fontSize=fontSize+'px';
 katex.render(formula,content,{displayMode:false,throwOnError:true,trust:false,output:'htmlAndMathml'});
 foreign.append(content);group.append(foreign);return foreign;
}
