from playwright.sync_api import sync_playwright
from urllib.parse import urlencode
import json
with sync_playwright() as p:
 b=p.chromium.launch();page=b.new_page(viewport={'width':1600,'height':900});errors=[];page.on('pageerror',lambda e: errors.append(str(e)))
 file='GLM-4-9B-0414/model-00001-of-00004.safetensors'
 page.goto('http://127.0.0.1:8000/architecture.html?'+urlencode({'file':file}));page.wait_for_function('activeArchview?.title === "GLM-4-9B-0414"',timeout=120000)
 assert page.locator('.decoder-layer').count()==40
 assert page.locator('.decoder-layer').first.locator('.component-atom').count()==6
 assert page.evaluate('data.tensors.length')==523
 assert page.evaluate('data.elements')==9400279040
 assert page.locator('#fileSelect').input_value()==file
 page.screenshot(path='.glm4-overview.png')
 page.locator('.component-atom[data-component="model.layers.0.self_attn"]').click()
 page.locator('#popupGraph [data-node="qrope"]').click()
 assert page.locator('#archviewHtml').count()==1
 assert page.frame_locator('#archviewHtml').locator('h1').inner_text()=='Partial interleaved rotary position embedding'
 assert page.frame_locator('#archviewHtml').locator('math').count()==2
 page.frame_locator('#archviewHtml').locator('#angle').fill('90')
 page.frame_locator('#archviewHtml').locator('#angle').dispatch_event('input')
 assert page.frame_locator('#archviewHtml').locator('#value').inner_text()=='90°'
 page.locator('#popupBack').click();assert page.locator('#archviewHtml').count()==0
 page.locator('#popupGraph [data-node="attn"]').click();assert page.locator('#popupGraph .katex').count()>0
 page.locator('#popupClose').click()
 page.locator('.component-atom[data-component="model.layers.0.mlp"]').click()
 page.locator('#popupGraph [data-node="up"]').click();assert 'One matrix' in page.frame_locator('#archviewHtml').locator('h1').inner_text()
 page.locator('#popupBack').click();page.locator('#fundamentalToggle').click()
 assert page.locator('#popupGraph circle').count()==49280
 assert page.evaluate('''() => {
  const circle=k=>document.querySelector(`[data-neuron-layer="${k}"] circle`);
  return +circle(0).getAttribute('cy')<+circle(1).getAttribute('cy')&&circle(1).getAttribute('cy')===circle(2).getAttribute('cy')&&+circle(3).getAttribute('cy')<+circle(4).getAttribute('cy');
 }''')
 page.locator('#neuronControls select').select_option('2');page.locator('#neuronControls input').fill('0');page.locator('#neuronControls button').click()
 page.wait_for_function('document.querySelector(`[data-weight-row="13696"][data-weight-col="0"]`)?.dataset.weightValue !== undefined',timeout=60000)
 edge=page.locator('[data-weight-row="13696"][data-weight-col="0"]').first
 value=edge.get_attribute('data-weight-value')
 actual=page.request.get('http://127.0.0.1:8000/api/safetensors/matrix',params={'file':file,'name':'model.layers.0.mlp.gate_up_proj.weight','row':13696,'col':0,'rows':1,'cols':1}).json()['cells'][0][0]['value']
 assert value==actual,(value,actual)
 assert page.locator('#connectionDetails').is_hidden();edge.dispatch_event('click');assert value in page.locator('#connectionDetails').inner_text()
 page.locator('#popupClose').click()
 page.locator('.component-atom[data-component="model.layers.0.post_mlp_layernorm"]').click();page.locator('#popupGraph [data-node="affine"]').click();assert page.locator('#popupWeights a').count()==2
 page.locator('#popupClose').click()
 page.goto('http://127.0.0.1:8000/architecture.html?'+urlencode({'file':'GLM-4-9B-0414/model-00004-of-00004.safetensors'}));page.wait_for_function('activeArchview?.title === "GLM-4-9B-0414"')
 assert page.evaluate('archviewKey')=='GLM-4-9B-0414'
 page.reload();page.wait_for_function('activeArchview?.context !== undefined');assert page.locator('#fileSelect').input_value()!=''
 assert not errors,errors
 print(json.dumps({'model':'GLM-4-9B-0414','decoder_blocks':40,'norms_per_block':4,'saved_tensors':523,'parameters':9400279040,'neurons':49280,'up_branch_weight_row':13696,'exact_weight':value,'all_shards_open_same_package':True,'HTML_and_back':True,'errors':errors}))
 b.close()

