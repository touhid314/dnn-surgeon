"""Check shared outer layout, ports, scrolling, and unchanged composite internals."""
import json
from urllib.parse import urlencode
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={'width': 1600, 'height': 900})
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    files = [
        'Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors',
        'Qwen2.5-0.5B/model.safetensors',
        'GLM-4-9B-0414/model-00001-of-00004.safetensors',
    ]
    for file in files:
        page.goto('http://127.0.0.1:8000/architecture.html?' + urlencode({'file': file}))
        page.wait_for_function('activeArchview?.context !== undefined', timeout=120000)
        report = page.evaluate('''() => {
            const canvas=overviewPanel.graph, graph=activeArchview.graphs[activeArchview.root];
            const saved=new DOMParser().parseFromString('<svg xmlns="http://www.w3.org/2000/svg">'+graph.presentation.svg+'</svg>','image/svg+xml');
            const nodes=[...canvas.querySelectorAll('[data-overview-node]')];
            const bounds=element=>{
                const rect=element.querySelector('rect'), b=rect.getBBox();
                const m=canvas.getCTM().inverse().multiply(rect.getCTM());
                const p=new DOMPoint(b.x,b.y).matrixTransform(m);
                return {x:p.x,y:p.y,width:b.width,height:b.height};
            };
            const boxes=new Map(nodes.map(n=>[n.dataset.overviewNode,bounds(n)]));
            const close=(a,b)=>Math.abs(a-b)<.01;
            const links=[...canvas.children].filter(n=>n.matches('path.architecture-edge'));
            const ports=links.every(path=>{
                const a=boxes.get(path.dataset.from),b=boxes.get(path.dataset.to);
                const start=path.getPointAtLength(0),end=path.getPointAtLength(path.getTotalLength());
                return a&&b&&close(start.x,a.x+a.width/2)&&close(start.y,a.y+a.height)&&close(end.x,b.x+b.width/2)&&close(end.y,b.y)&&b.y>=a.y+a.height;
            });
            const unchanged=[...canvas.querySelectorAll('.decoder-layer')].every(group=>{
                const original=saved.querySelector('[data-block="'+group.dataset.block+'"]');
                const geometry=n=>[...n.querySelectorAll('rect,path,circle,text')].map(child=>({
                    tag:child.localName,coordinates:['x','y','width','height','d','cx','cy','r','transform'].map(key=>child.getAttribute(key)),
                    text:child.localName==='text'?child.textContent:null
                }));
                return original && JSON.stringify(geometry(group))===JSON.stringify(geometry(original));
            });
            const allBoxes=[...boxes.values()];
            const overlaps=allBoxes.some((a,i)=>allBoxes.slice(i+1).some(b=>a.x<b.x+b.width-1&&a.x+a.width>b.x+1&&a.y<b.y+b.height-1&&a.y+a.height>b.y+1));
            return {model:activeArchview.title,direction:overviewPanel.flowDirection,nodes:nodes.length,edges:links.length,expectedEdges:graph.edges.length,ports,unchanged,overlaps,zoom:overviewPanel.zoom};
        }''')
        assert report['direction'] == 'vertical', report
        assert report['edges'] == report['expectedEdges'], report
        assert report['ports'] and report['unchanged'] and not report['overlaps'], report
        assert report['zoom'] == 1, report
        page.mouse.move(300, 500)
        page.mouse.wheel(0, 350)
        page.wait_for_function('overviewPanel.viewport.scrollTop > 0')
        page.keyboard.down('Control')
        page.mouse.wheel(0, -150)
        page.keyboard.up('Control')
        page.wait_for_function('overviewPanel.zoom > 1')
        page.get_by_role('button', name='Reset zoom', exact=True).first.click()
        page.wait_for_function('overviewPanel.viewport.scrollTop === 0 && overviewPanel.zoom === 1')
        page.locator('.component-atom').first.click()
        assert page.locator('#componentDialog').is_visible()
        assert page.evaluate('popupPanel.flowDirection') == 'vertical'
        recipes = page.evaluate('''() => {
            const seen=new Set();
            return Object.entries(activeArchview.graphs).filter(([name,graph])=>{
                if(!graph.recipe)return false;
                const key=JSON.stringify([graph.recipe.nodes.map(n=>[n.id,n.label]),graph.recipe.edges]);
                if(seen.has(key))return false;seen.add(key);return true;
            }).map(([name])=>name);
        }''')
        for recipe in recipes:
            metrics = page.evaluate('''name => {
                const spec=structuredClone(activeArchview.graphs[name].recipe);
                drawPopup(spec);finishComponentLayout();
                const canvas=popupPanel.graph;
                const boxes=new Map([...canvas.querySelectorAll('[data-overview-node]')].map(group=>{
                    const rect=group.querySelector('rect'),box=rect.getBBox();
                    const matrix=canvas.getCTM().inverse().multiply(rect.getCTM());
                    const origin=new DOMPoint(box.x,box.y).matrixTransform(matrix);
                    return [group.dataset.overviewNode,{x:origin.x,y:origin.y,w:box.width,h:box.height}];
                }));
                const values=[...boxes.values()];
                const overlap=values.some((a,i)=>values.slice(i+1).some(b=>a.x<b.x+b.w-1&&a.x+a.w>b.x+1&&a.y<b.y+b.h-1&&a.y+a.h>b.y+1));
                const paths=[...canvas.children].filter(node=>node.matches('path.architecture-edge'));
                const ports=paths.every(path=>{
                    const a=boxes.get(path.dataset.from),b=boxes.get(path.dataset.to);
                    const start=path.getPointAtLength(0),end=path.getPointAtLength(path.getTotalLength());
                    return a&&b&&Math.abs(start.x-a.x-a.w/2)<.01&&Math.abs(start.y-a.y-a.h)<.01&&Math.abs(end.x-b.x-b.w/2)<.01&&Math.abs(end.y-b.y)<.01;
                });
                const view=canvas.viewBox.baseVal,bounds=canvas.getBBox();
                const contained=bounds.x>=view.x-1&&bounds.x+bounds.width<=view.x+view.width+1;
                return {overlap,ports,contained,edges:paths.length,expected:spec.edges.length};
            }''', recipe)
            assert not metrics['overlap'] and metrics['ports'] and metrics['contained'] and metrics['edges'] == metrics['expected'], (recipe, metrics)
        report['nested_diagrams'] = len(recipes)
        page.locator('#popupClose').click()
        page.locator('#zoomFit').click()
        assert page.evaluate('''() => {
            const box=overviewPanel.graph.getBoundingClientRect(),v=overviewPanel.viewport;
            return overviewPanel.fitted&&overviewPanel.zoom<1&&box.width<=v.clientWidth+1&&box.height<=v.clientHeight+1;
        }''')
        page.locator('#zoomReset').click()
        # Explicit horizontal packages and cyclic presentations remain intact.
        fallback = page.evaluate('''() => {
            const graph=structuredClone(activeArchview.graphs[activeArchview.root]);
            graph.layout={direction:'horizontal'};drawArchviewGraph(graph,overviewPanel);
            const horizontal=overviewPanel.flowDirection==='horizontal'&&overviewPanel.graph.getAttribute('viewBox')===graph.presentation.viewBox;
            delete graph.layout;graph.edges.push({from:graph.edges[0].to,to:graph.edges[0].from});
            drawArchviewGraph(graph,overviewPanel);
            return horizontal&&overviewPanel.flowDirection==='horizontal'&&overviewPanel.graph.getAttribute('viewBox')===graph.presentation.viewBox;
        }''')
        assert fallback
        print(json.dumps(report))
    assert not errors, errors
    browser.close()
