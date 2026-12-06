"""Author the GLM-4-9B-0414 diagrams from its local config, modules and checkpoint.

Run with the repository venv Python. Model-specific wiring belongs in this package.
"""
import json
import sys
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'backend'))
from model_architecture import inspect_architecture
from archview import validate, model_stamp


def generate():
    checkpoint = ROOT / 'models_under_test' / PACKAGE.name / 'model-00001-of-00004.safetensors'
    context = inspect_architecture(checkpoint)
    implementation = context['implementation']
    if not implementation['available']:
        raise RuntimeError(implementation['reason'])
    config = context['config']
    modules = {m['name']: m for m in implementation['modules']}
    classes = implementation['classes']
    hidden, middle = config['hidden_size'], config['intermediate_size']
    state = f'[B, T, {hidden}]'
    weights = {t['name']: t for t in context['tensors']}
    source_dir = PACKAGE / 'source'
    source_dir.mkdir(exist_ok=True)
    for source in classes.values():
        original = Path(source['file']) if source.get('file') else None
        if original and original.is_file():
            destination = source_dir / original.name
            if not destination.exists():
                shutil.copy2(original, destination)
            source['file'] = 'source/' + original.name
    model_source = Path(implementation['file'])
    shutil.copy2(model_source, source_dir / model_source.name)
    implementation['file'] = 'source/' + model_source.name

    def node(id, label, step, row=405, sub='', path='', input=state, output=None, formula=None, **extra):
        result = dict(id=id, label=label, x=row, y=20+step*110, sub=sub, path=path,
                      w=190, h=94, shapes={'input': input, 'output': output or input}, **extra)
        if formula:
            result['formula'] = formula
            result['w'] = max(240, len(formula)*4)
        if id in ('in', 'out'):
            result['io'] = 'input' if id == 'in' else 'output'
        return result

    def chain(nodes):
        return [{'from': a['id'], 'to': b['id']} for a, b in zip(nodes, nodes[1:])]

    def tensor(path):
        return f'[B, T, {modules[path]["attributes"]["out_features"]}]'

    def recipe(path):
        module = modules[path]
        source = classes[module['class']]
        type = source['name']
        attrs = module['attributes']
        nodes, edges, note = [], [], 'Verified against the native forward implementation. Shapes are symbolic; no inference was performed.'
        network = None
        if type == 'Linear':
            inp, out = f'[B, T, {attrs["in_features"]}]', f'[B, T, {attrs["out_features"]}]'
            formula = r'y_j=\sum_iW_{ji}x_i' + ('+b_j' if attrs['bias'] else '')
            nodes = [node('in','Input',0,input=inp), node('projection','Linear',1,input=inp,output=out,formula=formula),node('out','Output',2,input=out)]
            network = {'layers': [['Input',attrs['in_features']],['Output',attrs['out_features'],attrs]],'links': [[0,1,None,path+'.weight']], 'formula': formula}
        elif type == 'Embedding':
            nodes = [node('in','Token IDs',0,input='[B, T]'),node('lookup','Embedding lookup',1,input='[B, T]',output=state,formula=r'y_{b,t,:}=W_{\mathrm{ID}_{b,t},:}'),node('out','Embeddings',2)]
        elif type == 'Glm4RMSNorm':
            width = weights[path+'.weight']['shape'][-1]
            shape = f'[..., {width}]'
            nodes = [node('in','Input',0,input=shape),node('statistics','Float32 RMS',1,input=shape,formula=r'r=\sqrt{\operatorname{mean}(x^2)+\varepsilon}'),node('normalize','Normalize',2,input=shape,formula=r'\hat x=x/r'),node('affine','Learned affine scale',3,input=shape,formula=r'y=w\odot\hat x',parameterNames=[path+'.weight']),node('out','Output',4,input=shape)]
            note += f' Epsilon {attrs["variance_epsilon"]}. Learned scale, no bias; statistics use float32, output returns to the input dtype.'
        elif type == 'SiLUActivation':
            shape = f'[B, T, {middle}]'
            nodes = [node('in','Input',0,input=shape),node('activation','SiLU',1,input=shape,formula=r'\operatorname{SiLU}(x)=x\sigma(x)'),node('out','Output',2,input=shape)]
        elif type == 'Glm4MLP':
            fused = path+'.gate_up_proj'
            a = modules[fused]['attributes']
            down = modules[path+'.down_proj']['attributes']
            mid = f'[B, T, {middle}]'
            nodes = [node('in','Input',0),node('fused','gate_up_proj',1,path=fused,output=tensor(fused)),
                     node('gate','Gate half',2,row=180,input=tensor(fused),output=mid,sub=f'Rows 0..{middle-1}'),
                     node('up','Up half',2,row=635,input=tensor(fused),output=mid,sub=f'Rows {middle}..{2*middle-1}',detailOptions={'html':'details/fused-mlp.html'}),
                     node('act','SiLU',3,row=180,path=path+'.activation_fn',input=mid,formula=r'g=\operatorname{SiLU}(g_0)'),
                     node('mul','Element-wise product',4,input=mid,formula=r'z=\operatorname{SiLU}(g_0)\odot u'),
                     node('down','down_proj',5,path=path+'.down_proj',input=mid,output=state),node('out','Output',6)]
            edges = [dict(zip(('from','to'), pair)) for pair in [('in','fused'),('fused','gate'),('fused','up'),('gate','act'),('act','mul'),('up','mul'),('mul','down'),('down','out')]]
            gate_attrs = dict(a, out_features=middle)
            formula = r'\begin{bmatrix}g_0\\u\end{bmatrix}=W_{gu}x,\quad y=W_d(\operatorname{SiLU}(g_0)\odot u)'
            network = {'layers':[['Input',hidden],['Gate / activation',middle,gate_attrs],['Up',middle,gate_attrs],['Product',middle],['Output',hidden,down]],
                       'links':[[0,1,None,fused+'.weight',{'rowOffset':0}],[0,2,None,fused+'.weight',{'rowOffset':middle}],[1,3,'element'],[2,3,'element'],[3,4,None,path+'.down_proj.weight']], 'formula':formula}
            note += f' Gate/up projection is fused: first {middle} rows are gate, next {middle} rows are up. Both projections have no bias.'
        elif type == 'Glm4Attention':
            heads, kv, d = config['num_attention_heads'],config['num_key_value_heads'],config['head_dim']
            qshape, kshape = f'[B, {heads}, T, {d}]',f'[B, {kv}, Tk, {d}]'
            nodes = [node('in','Hidden states',0)]
            for id,row in [('q',60),('k',310),('v',560)]:
                projection=path+'.'+id+'_proj'
                shape=qshape if id=='q' else kshape
                nodes += [node(id+'proj',id+'_proj',1,row=row,path=projection,output=tensor(projection)),node(id+'heads',id.upper()+' heads',2,row=row,input=tensor(projection),output=shape,sub=f'{heads if id=="q" else kv} heads, {d} channels')]
                edges += [{'from':'in','to':id+'proj'},{'from':id+'proj','to':id+'heads'}]
            for id,row,shape in [('q',60,qshape),('k',310,kshape)]:
                nodes.append(node(id+'rope','Partial interleaved RoPE',3,row=row,input=shape,sub='Rotate first 64 channels; pass last 64 through',detailOptions={'html':'details/partial-rope.html'}))
                edges.append({'from':id+'heads','to':id+'rope'})
            nodes += [node('cache','Optional KV cache update',4,row=310,input=kshape,output=kshape),
                      node('repeat','Repeat KV heads',5,row=310,input=kshape,output=f'[B, {heads}, Tk, {d}]',sub=f'Each KV head repeated {heads//kv} times'),
                      node('attn','Scaled dot-product attention',6,input=f'Q {qshape}; K/V [B, {heads}, Tk, {d}]',output=state,sub='Causal mask; inference dropout zero'),
                      node('outproj','o_proj',7,path=path+'.o_proj'),node('out','Output',8)]
            edges += [dict(zip(('from','to'),pair)) for pair in [('krope','cache'),('vheads','cache'),('cache','repeat'),('qrope','attn'),('repeat','attn'),('attn','outproj'),('outproj','out')]]
            note += ' Q/K/V projections have biases; output projection has no bias. KV cache is runtime state. RoPE pairs adjacent channels in the first half of each head, unlike half-split channel pairing.'
        elif type == 'Glm4DecoderLayer':
            steps = [('in','Input',''),('norm1','Input RMSNorm','input_layernorm'),('attn','Self-attention','self_attn'),('postattn','Post-attention RMSNorm','post_self_attn_layernorm'),('add1','Residual add',''),('norm2','Pre-MLP RMSNorm','post_attention_layernorm'),('mlp','MLP (SiLU)','mlp'),('postmlp','Post-MLP RMSNorm','post_mlp_layernorm'),('add2','Residual add',''),('out','Output','')]
            nodes = [node(id,label,i,path=path+'.'+child if child else '',formula=r'u=x+F(x)' if id=='add1' else r'y=u+G(u)' if id=='add2' else None) for i,(id,label,child) in enumerate(steps)]
            edges = chain(nodes)+[{'from':'in','to':'add1','label':'Identity skip'},{'from':'add1','to':'add2','label':'Identity skip'}]
            note += ' Four RMSNorms: branches are normalized before and after attention/MLP. Residuals use element-wise addition of the unchanged input, with no projection or learned residual scale.'
        elif type == 'Glm4RotaryEmbedding':
            nodes = [node('in','Position IDs',0,input='[B, T]'),node('frequencies','Rotary angles',1,sub='64 rotary dimensions, theta 10000',input='[B, T]',output='[B, T, 64]'),node('out','Cosine / sine',2,input='[B, T, 64]',detailOptions={'html':'details/partial-rope.html'})]
        else:
            children = [m for m in modules if m.rsplit('.',1)[0]==path and m!=path]
            nodes = [node('child'+str(i),classes[modules[child]['class']]['name'],i,path=child,sub=child,input='unknown') for i,child in enumerate(children)]
            if not nodes:nodes=[node('native',type,0,sub='Native implementation and saved parameters',input='unknown')]
            note = 'Module contents, not an inferred execution order. Exact forward source is included.'
        if not edges and type not in ('ModuleList','Glm4Model','Glm4ForCausalLM'):
            edges=chain(nodes)
        spec={'nodes':nodes,'edges':edges,'width':1100,'height':max(n['y']+n['h'] for n in nodes)+30,'module':module,'source':source,'note':note}
        if network:spec['neurons']=network
        return spec

    graphs = {}
    for path in modules:
        spec=recipe(path)
        nodes=[]
        for n in spec['nodes']:
            child=n['path'];detail={}
            if child in modules:detail['graph']='module:'+child
            if n.get('detailOptions',{}).get('html'):detail['html']=n['detailOptions']['html']
            nodes.append({'id':n['id'],'title':n['label'],'description':n['sub'],'inputShape':n['shapes']['input'],'outputShape':n['shapes']['output'],'detail':detail})
        residual={'nodes':[node('in','Unchanged input x',0,row=80),node('branch','Branch output F(x)',0,row=700),node('sum','Element-wise addition',1,formula=r'y=x+F(x)'),node('out','Output',2)],
                  'edges':[{'from':'in','to':'sum','label':'Identity skip'},{'from':'branch','to':'sum'},{'from':'sum','to':'out'}],'module':modules[path],'source':None,'width':1100,'height':600,'note':'Identity shortcut: unchanged input plus branch output, element-wise. No projection, scaling, gate or concatenation.'}
        graphs['module:'+path]={'nodes':nodes,'edges':spec['edges'],'recipe':spec,'residualRecipe':residual}

    # Save a fully expanded, horizontal overview. All click actions are portable data.
    svg=ET.Element('svg');bindings=[];overview_nodes=[]
    def el(parent,tag,text=None,**attrs):
        item=ET.SubElement(parent,tag,{key.replace('_','-'):str(value) for key,value in attrs.items()})
        if text is not None:item.text=text
        return item
    defs=el(svg,'defs')
    for id,color in [('architectureArrow','#9ba6b9'),('residualArrow','#7982d5')]:
        marker=el(defs,'marker',id=id,markerWidth=8,markerHeight=8,viewBox='0 0 8 8',refX=8,refY=4,orient='auto')
        el(marker,'path',d='M0,0 L8,4 L0,8 Z',fill=color)
    def bind(group,title,path='',options=None,inspect=False,description=''):
        id='action'+str(len(bindings));group.set('data-archview-action',id)
        bindings.append({'id':id,'title':title,'path':path,'prefixes':[path] if path and not options else [],'options':options or {},'inspectOnly':inspect,'description':description})
    def line(parent,x,xx,y=150,shape=state,cls='architecture-edge'):
        el(parent,'path',d=f'M{x},{y} H{xx}',**{'class':cls,'marker-end':'url(#architectureArrow)'})
        if shape:el(parent,'text',shape,x=(x+xx)/2,y=y-6,text_anchor='middle',**{'class':'connection-shape-label','font-size':8,'fill':'#b5c7df'})
    def stage(id,title,subtitle,x,w,path='',role=None):
        group=el(svg,'g',**{'class':'architecture-block architecture-stage'+(' io-'+role if role else ''),'data-block':id,'data-layout-column':x,'data-layout-lane':'text','role':'button','tabindex':0})
        el(group,'rect',x=x,y=118,width=w,height=64,rx=32 if role else 6)
        el(group,'text',title,x=x+w/2,y=142,text_anchor='middle',**{'class':'stage-title'})
        el(group,'text',subtitle,x=x+w/2,y=162,text_anchor='middle',**{'class':'stage-subtitle'})
        bind(group,title,path,inspect=not path,description=subtitle)
        output='[B, T]' if role=='input' else '[B, T, 151552]' if id in ('head','logits') else state
        overview_nodes.append({'id':id,'title':title,'role':role,'outputShape':output,'x':x,'y':118,'width':w,'height':64})
        return x+w
    x=30;x=stage('input','Token IDs','Text input',x,160,role='input');line(svg,x,x+66,shape='[B, T]');x+=66
    x=stage('embedding','Token embedding','151,552 vocabulary x 4,096 channels',x,300,'model.embed_tokens');line(svg,x,x+66);x+=66
    for index in range(config['num_hidden_layers']):
        path=f'model.layers.{index}';begin=x;spec=graphs['module:'+path]['recipe']
        group=el(svg,'g',**{'class':'architecture-block architecture-stage stack decoder-layer','data-block':'decoder-'+str(index),'data-layout-column':x,'data-layout-lane':'text','data-input-shape':state,'data-output-shape':state,'role':'button','tabindex':0})
        border=el(group,'rect',x=x,y=30,width=1,height=200,rx=8)
        title=el(group,'text',f'Decoder {index}',x=0,y=57,text_anchor='middle',**{'class':'stage-title'})
        subtitle=el(group,'text','Attention + gated MLP / four RMSNorms',x=0,y=76,text_anchor='middle',**{'class':'stage-subtitle'})
        bind(group,f'Decoder {index}',path,inspect=True,description=spec['note'])
        branch=x+8;prior=x;sums=[];x=begin+20
        for n in spec['nodes'][1:-1]:
            if n['id'].startswith('add'):
                cx=x+14;line(group,prior,cx-10)
                sum=el(group,'g',**{'class':'residual-addition','role':'button','tabindex':0});el(sum,'circle',cx=cx,cy=150,r=10,**{'class':'sum-node'});el(sum,'text','+',x=cx,y=154,text_anchor='middle',**{'class':'sum-label'})
                bind(sum,'Identity residual addition',path,options={'residual':True})
                upper=n['id']=='add1';sy=105 if upper else 205
                el(group,'path',d=f'M{branch},150 V{sy} H{cx} V{140 if upper else 160}',**{'class':'residual-skip','marker-end':'url(#residualArrow)'})
                el(group,'text',state,x=(branch+cx)/2,y=sy-6,text_anchor='middle',**{'class':'connection-shape-label','font-size':8,'fill':'#b5c7df'})
                el(group,'text','identity skip',x=(branch+cx)/2,y=sy+14,text_anchor='middle',**{'class':'skip-label'})
                prior=cx+10;x=prior+66;branch=prior
            else:
                width=max(82,len(n['label'])*6+20);line(group,prior,x,shape=None if prior==begin else state)
                atom=el(group,'g',**{'class':'component-atom','data-component':n['path'],'role':'button','tabindex':0})
                el(atom,'rect',x=x,y=130,width=width,height=40,rx=5,**{'class':'inner-stage'})
                el(atom,'text',n['label'],x=x+width/2,y=154,text_anchor='middle',**{'class':'residual-op-label'})
                bind(atom,n['label'],n['path']);prior=x+width;x=prior+66
        line(group,prior,x,shape=state);border.set('width',str(x-begin+8));title.set('x',str((begin+x+8)/2));subtitle.set('x',str((begin+x+8)/2))
        overview_nodes.append({'id':'decoder-'+str(index),'title':f'Decoder {index}','outputShape':state,'detail':{'graph':'module:'+path},'x':begin,'y':30,'width':x-begin+8,'height':200})
        x+=8;line(svg,x,x+66);x+=66
    x=stage('norm','Final RMSNorm','4,096 channels',x,190,'model.norm');line(svg,x,x+66);x+=66
    x=stage('head','Output projection','4,096 channels to 151,552 logits',x,290,'lm_head');line(svg,x,x+100,shape='[B, T, 151552]');x+=100
    x=stage('logits','Logits','Model output',x,170,role='output')
    graphs['overview']={'nodes':overview_nodes,'edges':chain(overview_nodes),'presentation':{'svg':''.join(ET.tostring(child,encoding='unicode') for child in svg),'viewBox':f'0 0 {x+16} 250','bindings':bindings}}
    file=checkpoint.relative_to(ROOT/'models_under_test').as_posix()
    doc={'format':'archview','version':1,'title':PACKAGE.name,'root':'overview','graphs':graphs,'checkpoint':file,'context':context,
         'description':'General-purpose GLM-4-9B text model. Exact native decoder wiring, fused MLP and partial interleaved RoPE.',
         'generated':{'file':file,'stamp':model_stamp(file)},'authoring':{'generator':'generate.py','repository':'zai-org/GLM-4-9B-0414'}}
    validate(doc)
    (PACKAGE/'archview.json').write_text(json.dumps(doc,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'Generated {len(graphs)} graphs, {len(context["tensors"])} saved tensors, {context["elements"]:,} values')


if __name__ == '__main__':
    generate()
