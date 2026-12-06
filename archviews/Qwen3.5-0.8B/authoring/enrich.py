"""Qwen package neuron wiring and delta-rule details."""
def enrich(doc):
    modules={m['name']:m for m in doc['context']['implementation']['modules']}
    def network(path,source):
     a=modules[path]['attributes'];term=lambda a,n:('+'+n) if a.get('bias') is True else ''
     if source=='Linear':return {'layers':[['Input',a['in_features']],['Output',a['out_features'],a]],'links':[[0,1,None,path+'.weight']],'formula':r'y_j=\sum_iW_{ji}x_i'+term(a,'b_j')}
     child=lambda n:modules.get(path+'.'+n,{}).get('attributes')
     gate,up,down=child('gate_proj'),child('up_proj'),child('down_proj')
     if gate and up and down:return {'layers':[['Input',gate['in_features']],['Gate / activation',gate['out_features'],gate],['Up',up['out_features'],up],['Product',gate['out_features']],['Output',down['out_features'],down]],'links':[[0,1,None,path+'.gate_proj.weight'],[0,2,None,path+'.up_proj.weight'],[1,3,'element'],[2,3,'element'],[3,4,None,path+'.down_proj.weight']],'formula':r'y=W_{\rm down}(\operatorname{act}(W_{\rm gate}x'+term(gate,r'b_{\rm gate}')+r')\odot(W_{\rm up}x'+term(up,r'b_{\rm up}')+'))'+term(down,r'b_{\rm down}')}
     first,second=child('linear_fc1'),child('linear_fc2')
     if first and second:return {'layers':[['Input',first['in_features']],['Hidden / activation',first['out_features'],first],['Output',second['out_features'],second]],'links':[[0,1,None,path+'.linear_fc1.weight'],[1,2,None,path+'.linear_fc2.weight']],'formula':r'y=W_2\operatorname{act}(W_1x'+term(first,'b_1')+')'+term(second,'b_2')}
    for key,graph in doc['graphs'].items():
     recipe=graph.get('recipe')
     if not recipe:continue
     path=key.removeprefix('module:');source=recipe.get('source',{}).get('name','')
     neurons=network(path,source)
     if neurons:
      recipe['neurons']=neurons
      for variant in graph.get('variants',{}).values():variant['neurons']=neurons
     for spec in [recipe,*graph.get('variants',{}).values()]:
      for n in spec['nodes']:
       if n.get('label')=='Gated delta rule':n['detailOptions']={'operationDefinition':{'formulas':[r'\widetilde S_t=e^{g_t}S_{t-1},\quad\delta_t=\beta_t(v_t-k_t^{\mathsf T}\widetilde S_t)',r'S_t=\widetilde S_t+k_t\delta_t^{\mathsf T},\qquad o_t=q_t^{\mathsf T}S_t'],'steps':[['Prior state','Key x value memory'],['Decay','Multiply by exp(g)'],['Delta update','Correct predicted value with beta'],['Readout','Query reads updated state']],'note':'Qwen3.5 delta update, verified against the native implementation. Q/K are L2-normalized; Q is scaled by 1/sqrt(head_k_dim). Prefill uses equivalent chunk computation; cached decoding carries state.'}}
    for action in doc['graphs'][doc['root']]['presentation']['bindings']:
     if action.get('inspectOnly') and action.get('path'):
      g=doc['graphs'].get('module:'+action['path'],{})
      action['description']=g.get('residualRecipe',{}).get('note',action.get('description',''))

    for graph in doc["graphs"].values():
        for recipe in [graph.get("recipe"), *graph.get("variants", {}).values()]:
            if recipe: recipe["vision"] = "Vision" in recipe.get("source", {}).get("name", "")
    for graph in doc['graphs'].values():
        for spec in [graph.get('recipe'), *graph.get('variants', {}).values()]:
            if not spec: continue
            nodes={n['id']:n for n in spec['nodes']}
            for edge in spec['edges']:
                a,b=nodes[edge['from']],nodes[edge['to']]
                edge['shape']=b['shapes']['input'] if (edge['from']=='qproj' and edge['to']=='gate') or edge['to'] in ('q','k','val') else a['shapes']['output']
    return doc
