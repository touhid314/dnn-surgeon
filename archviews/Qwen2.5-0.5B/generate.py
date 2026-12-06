"""Rebuild this model's Archview using its package-local authoring definitions."""
from pathlib import Path
import sys,json
from urllib.parse import urlencode
from playwright.sync_api import sync_playwright
PACKAGE=Path(__file__).resolve().parent
ROOT=PACKAGE.parents[1]
sys.path.insert(0,str(ROOT/'src/backend'))
sys.path.insert(0,str(PACKAGE/'authoring'))
from archview import validate,model_stamp
from enrich import enrich

def generate():
    previous=json.loads((PACKAGE/'archview.json').read_text(encoding='utf-8'))
    file=previous['checkpoint']
    with sync_playwright() as p:
        browser=p.chromium.launch()
        page=browser.new_page(viewport={'width':1600,'height':900})
        page.goto('http://127.0.0.1:8000/api/archviews/'+PACKAGE.name+'/assets/authoring/generate.html?'+urlencode({'file':file}))
        page.wait_for_function('data?.implementation?.available && document.querySelectorAll(".architecture-stage").length>0',timeout=120000)
        document=enrich(page.evaluate('generatePackage()'))
        browser.close()
    document['title']=PACKAGE.name
    document['authoring']={'generator':'generate.py'}
    document['generated']={'file':file,'stamp':model_stamp(file)}
    if previous.get('runtime'):document['runtime']=previous['runtime']
    validate(document)
    (PACKAGE/'archview.json').write_text(json.dumps(document,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Rebuilt',PACKAGE.name)
if __name__=='__main__':generate()
