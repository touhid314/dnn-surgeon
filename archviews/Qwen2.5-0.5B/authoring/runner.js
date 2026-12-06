load=async file=>{activeArchview=null;await originalLoad(file);for(const component of data.components){component.kind=data.tensors.some(t=>t.name.startsWith(component.name+'.linear_attn.'))?'Linear attention + MLP':component.name.includes('.visual.blocks.')?'Vision transformer block':'Self-attention + MLP';}renderArchitecture();};
window.generatePackage=()=>buildModelArchview();
