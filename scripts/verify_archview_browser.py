from playwright.sync_api import sync_playwright
from urllib.parse import urlencode
import json
with sync_playwright() as p:
 b=p.chromium.launch()
 page=b.new_page(viewport={'width':1600,'height':900})
 errors=[];page.on('pageerror',lambda e: errors.append(str(e)))
 for file,prefix in [('Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors','model.language_model'),('Qwen2.5-0.5B/model.safetensors','model')]:
  page.goto('http://127.0.0.1:8000/architecture.html?'+urlencode({'file':file}))
  page.wait_for_function('activeArchview?.context !== undefined',timeout=120000)
  key=page.evaluate('archviewKey')
  api=[]
  page.route('**/api/safetensors/architecture?*',lambda route:(api.append(route.request.url),route.abort()))
  page.goto('http://127.0.0.1:8000/architecture.html?'+urlencode({'file':file}))
  page.wait_for_function('activeArchview?.context !== undefined')
  assert not api
  page.evaluate('()=>{renderArchitecture=()=>{throw Error("Legacy overview called while reading")};annotatePopupShapes=()=>{throw Error("Model blueprint called while reading")}}')
  mixer='linear_attn' if prefix.endswith('language_model') else 'self_attn'
  page.locator(f'.component-atom[data-component="{prefix}.layers.0.{mixer}"]').click()
  assert page.locator('#componentDialog').is_visible()
  if mixer=='linear_attn':
   page.locator('#popupGraph [data-node="conv"]').click()
   assert 'Conv1d' in page.locator('#popupTitle').inner_text()
   assert page.locator('#popupWeights a').count()>0
   page.locator('#popupBack').click()
   assert page.locator('#popupGraph [data-node="conv"]').count()==1
  else:
   page.locator('#popupGraph [data-node="attn"]').click()
   assert page.locator('#popupGraph .katex').count()>0
   page.locator('#popupBack').click()
  page.locator('#popupClose').click()
  page.locator(f'.component-atom[data-component="{prefix}.layers.0.mlp"]').click()
  page.locator('#fundamentalToggle').click()
  assert page.locator('#neuronControls').count()==1
  assert page.locator('#popupGraph circle').count()>1000
  page.locator('#popupBack').click()
  assert page.locator('#fundamentalToggle').count()==1
  page.locator('#popupClose').click()
  if mixer=='linear_attn':
   page.locator('.component-atom[data-component="model.visual.blocks.0.attn"]').click()
   page.locator('#popupGraph [data-node="attn"]').click()
   assert page.locator('#popupGraph .katex').count()>0
   page.locator('#popupClose').click()
   page.locator('.component-atom[data-component="model.visual.blocks.0.norm1"]').click()
   page.locator('#popupGraph [data-node="step3"]').click()
   assert page.locator('#popupWeights a').count()==4
   page.locator('#popupClose').click()
  page.locator('.residual-addition').first.click()
  assert 'Identity shortcut' in page.locator('#popupNote').inner_text()
  page.locator('#popupClose').click()
  print(json.dumps({'model':file,'package':key,'cached_without_generation':not api,'overview_vertical':page.evaluate('overviewPanel.flowDirection==="vertical"'),'errors':errors}))
  page.unroute('**/api/safetensors/architecture?*')
 assert not errors,errors
 page.goto('http://127.0.0.1:8000/architecture.html?archview=example')
 page.wait_for_function('activeArchview?.title === "Portable architecture example"')
 print('independent example works')
 b.close()






