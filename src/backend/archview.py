"""Portable, versioned architecture folders; independent of model implementations."""
import json
import shutil
import uuid
from pathlib import Path, PurePosixPath
from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
import io
import zipfile
import hashlib
import re
from safetensor_inspector import resolve_file

ROOT = Path(__file__).resolve().parents[2] / 'archviews'
router = APIRouter(prefix='/api/archviews')

def relative_path(name):
    path = PurePosixPath(name.replace('\\', '/'))
    if path.is_absolute() or not path.parts or any(p in ('..', '.') or ':' in p for p in path.parts):
        raise HTTPException(400, 'Invalid Archview relative path')
    return path

def validate(document):
    if document.get('format') != 'archview' or document.get('version') != 1:
        raise HTTPException(400, 'Expected Archview format version 1')
    graphs = document.get('graphs')
    if not isinstance(graphs, dict) or document.get('root') not in graphs:
        raise HTTPException(400, 'Archview root graph is missing')
    for graph in graphs.values():
        nodes = graph.get('nodes', [])
        ids = [n.get('id') for n in nodes]
        if not nodes or any(not isinstance(n, str) or not n for n in ids) or len(set(ids)) != len(ids):
            raise HTTPException(400, 'Graph needs nodes with unique string IDs')
        for node in nodes:
            detail = node.get('detail', {})
            if 'graph' in detail and detail['graph'] not in graphs:
                raise HTTPException(400, 'Unknown nested graph')
            if 'html' in detail:
                relative_path(detail['html'])
        for edge in graph.get('edges', []):
            if edge.get('from') not in ids or edge.get('to') not in ids:
                raise HTTPException(400, 'Connection refers to an unknown node')
    return document

def folder(key):
    path = (ROOT / key).resolve()
    if not path.is_relative_to(ROOT.resolve()) or not path.is_dir():
        raise HTTPException(404, 'Archview folder not found')
    return path

def manifest(path):
    try:
        return validate(json.loads((path / 'archview.json').read_text(encoding='utf-8')))
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(400, 'Invalid archview.json') from exc

@router.get('')
def list_archviews():
    ROOT.mkdir(exist_ok=True)
    result = []
    for path in sorted(ROOT.iterdir()):
        if path.is_dir() and (path / 'archview.json').is_file():
            try:
                doc = manifest(path)
                result.append({'id': path.name, 'title': doc.get('title', path.name), 'generated': bool(doc.get('generated')) and path.name == package_name(doc.get('title', path.name))})
            except HTTPException:
                continue
    return {'archviews': result}

def model_stamp(file):
    checkpoint = resolve_file(file)
    sources = sorted(checkpoint.parent.glob('*.safetensors')) + sorted(checkpoint.parent.glob('*.json')) + sorted(checkpoint.parent.glob('*.py'))
    return hashlib.sha256(json.dumps([(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in sources]).encode()).hexdigest()

@router.get('/model')
def model_package(file: str):
    stamp = model_stamp(file)
    checkpoint = resolve_file(file)
    key = package_name(checkpoint.parent.name)
    for path in sorted(ROOT.iterdir()) if ROOT.exists() else []:
        if not path.is_dir() or not (path / 'archview.json').is_file():
            continue
        try:
            doc = manifest(path)
        except HTTPException:
            continue
        files = {doc.get('checkpoint'), doc.get('generated', {}).get('file')}
        files.update(t.get('file') for t in doc.get('context', {}).get('tensors', []))
        if file in files:
            return {'id': path.name, 'ready': True, 'stale': doc.get('generated', {}).get('stamp') != stamp}
    return {'id': key, 'ready': False}


def package_name(title):
    name = re.sub(r'[^\w.()-]+', '-', str(title)).strip(' .-')[:100]
    if not name:
        raise HTTPException(400, 'Archview needs a readable model name')
    return name

class ModelPackageRequest(BaseModel):
    file: str
    document: dict

@router.post('/model')
def save_model_package(request: ModelPackageRequest):
    state = model_package(request.file)
    doc = validate(request.document)
    doc['generated'] = {'file': request.file, 'stamp': model_stamp(request.file)}
    key = package_name(doc.get('title') or state['id'])
    target = ROOT / key
    target.mkdir(parents=True, exist_ok=True)
    temporary = target / 'archview.json.tmp'
    temporary.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(target / 'archview.json')
    return {'id': key, 'ready': True}

@router.get('/{key}/manifest')
def get_manifest(key: str):
    return manifest(folder(key))

@router.get('/{key}/download')
def download_folder(key: str):
    base = folder(key)
    manifest(base)
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in base.rglob('*'):
            relative = path.relative_to(base)
            if path.is_file() and not path.is_symlink() and '__pycache__' not in relative.parts and path.suffix not in ('.pyc', '.pyo'):
                archive.write(path, 'archview/' + path.relative_to(base).as_posix())
    return Response(output.getvalue(), media_type='application/zip', headers={'Content-Disposition': 'attachment; filename="architecture.archview.zip"'})

@router.get('/{key}/assets/{asset:path}')
def get_asset(key: str, asset: str):
    base = folder(key)
    path = (base / str(relative_path(asset))).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise HTTPException(404, 'Archview asset not found')
    return FileResponse(path)

@router.post('/import')
def import_folder(files: list[UploadFile] = File(...)):
    ROOT.mkdir(exist_ok=True)
    key = 'imported-' + uuid.uuid4().hex[:12]
    target = ROOT / key
    target.mkdir()
    try:
        names = [relative_path(f.filename or '') for f in files]
        # Browser directory picker includes the top-level folder name.
        prefix = names[0].parts[0] if names and all(len(n.parts)>1 and n.parts[0]==names[0].parts[0] for n in names) else None
        seen = set()
        for upload, name in zip(files, names):
            name = PurePosixPath(*name.parts[1:]) if prefix else name
            if str(name) in seen:
                raise HTTPException(400, 'Duplicate Archview filename')
            seen.add(str(name))
            path = target / str(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('wb') as output:
                shutil.copyfileobj(upload.file, output)
        doc = manifest(target)
        for graph in doc['graphs'].values():
            for node in graph['nodes']:
                html = node.get('detail', {}).get('html')
                if html and not (target / str(relative_path(html))).is_file():
                    raise HTTPException(400, 'Missing HTML detail: ' + html)
        readable = package_name(doc.get('title', 'Architecture'))
        destination = ROOT / readable
        number = 2
        while destination.exists():
            destination = ROOT / (readable + '-' + str(number)); number += 1
        target.rename(destination)
        return {'id': destination.name, 'title': doc.get('title', destination.name)}
    except Exception:
        shutil.rmtree(target)
        raise
    finally:
        for upload in files:
            upload.file.close()

class ExportRequest(BaseModel):
    document: dict

@router.post('/export')
def export_document(request: ExportRequest):
    doc = validate(request.document)
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('archview/archview.json', json.dumps(doc, indent=2))
    return Response(output.getvalue(), media_type='application/zip', headers={'Content-Disposition': 'attachment; filename="architecture.archview.zip"'})
