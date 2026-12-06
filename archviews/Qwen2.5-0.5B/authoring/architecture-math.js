// Formula blocks use KaTeX; dimensions remain separate activation-shape labels.
const blockMath={
 silu:String.raw`\operatorname{SiLU}(x)=x\,\sigma(x)`,
 gelu:String.raw`\operatorname{GELU}(x)=\frac{x}{2}\left[1+\operatorname{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right]`,
 geluTanh:String.raw`\frac{x}{2}\left[1+\tanh\!\left(\sqrt{\frac{2}{\pi}}\,(x+0.044715x^3)\right)\right]`
};
function activationMath(type,attrs={}){
 if(type==='SiLU'||type==='SiLUActivation')return blockMath.silu;
 if(['GELU','GELUTanh','NewGELUActivation','GELUActivation','PytorchGELUTanh'].includes(type))return type.includes('Tanh')||type==='NewGELUActivation'||attrs.approximate==='tanh'?blockMath.geluTanh:blockMath.gelu;
 return null;
}
function annotateBlockMath(spec,options){
 const type=spec.source?.name || '',attrs=spec.module?.attributes || {};
 for(const n of spec.nodes){
  let formula=null,w=240;
  const child=n.path&&nativeModule(n.path),childType=child&&data.implementation.classes[child.class]?.name;
  if(childType)formula=activationMath(childType,child.attributes);
  if(options.residual&&n.id==='sum')formula=String.raw`y=x+F(x)`;
  if(type==='Linear'&&n.id==='step1')formula=String.raw`y=xW^{\mathsf T}`+(attrs.bias?'+b':'');
  if(type.includes('RMSNorm')){
   if(n.id==='step1')formula=String.raw`\hat{x}=\frac{x}{\sqrt{\operatorname{mean}(x^2)+\varepsilon}}`;
   if(n.id==='step2')formula=type==='Qwen3_5RMSNorm'?String.raw`y=\hat{x}\odot(1+w)`:String.raw`y=\hat{x}\odot w`;
   if(n.label==='SiLU gate')formula=String.raw`y=u\odot\operatorname{SiLU}(g)`;
  }
  if(type==='LayerNorm'){
   if(n.id==='step1')formula=String.raw`\mu=\operatorname{mean}(x),\quad v=\operatorname{var}(x)`;
   if(n.id==='step2')formula=String.raw`\hat{x}=\frac{x-\mu}{\sqrt{v+\varepsilon}}`;
   if(n.id==='step3')formula=String.raw`y=w\odot\hat{x}+b`;
  }
  if(n.id==='step1'&&activationMath(type,attrs))formula=activationMath(type,attrs);
  if(n.id==='mul')formula=type.includes('Attention')?String.raw`y=u\odot\sigma(g)`:String.raw`y=\operatorname{act}(g)\odot u`;
  if(n.label==='SiLU'&&!formula)formula=blockMath.silu;
  if(n.id==='beta')formula=String.raw`\beta=\sigma(b)`;
  if(n.id==='decay')formula=String.raw`g=-e^{A_{\log}}\odot\operatorname{softplus}(a+\Delta t_{\mathrm{bias}})`;
  if(n.id==='gate'&&type.includes('Attention'))formula=String.raw`\sigma(g)=\frac{1}{1+e^{-g}}`;
  if(n.id==='qr'||n.id==='kr')formula=String.raw`x'=x\odot\cos\theta+\operatorname{rotateHalf}(x)\odot\sin\theta`;
  if(formula){
   if(formula===blockMath.geluTanh)w=430;
   else if(n.id==='decay'||n.id==='qr'||n.id==='kr')w=380;
   else if(formula===blockMath.gelu)w=300;
   n.formula=formula;n.w=Math.max(n.w,w);
  }
 }
}
function appendBlockFormula(group,{x,y,w,formula,height=32,fontSize=13}){
 const foreign=svg('foreignObject',{x:x+8,y,width:w-16,height,class:'block-formula','data-latex':formula});
 const content=document.createElementNS('http://www.w3.org/1999/xhtml','div');content.className='block-formula-content';content.style.fontSize=fontSize+'px';
 katex.render(formula,content,{displayMode:false,throwOnError:true,trust:false,output:'htmlAndMathml'});
 foreign.append(content);group.append(foreign);return foreign;
}
