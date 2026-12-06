import io
import json
import sys
import tempfile
import unittest
import zipfile
import re
from pathlib import Path
from unittest.mock import patch
from fastapi import HTTPException, UploadFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'backend'))
import archview

class ArchviewTests(unittest.TestCase):
    def test_app_source_has_no_model_family_definitions(self):
        source = Path(__file__).resolve().parents[1] / 'src'
        for path in source.rglob('*'):
            if path.suffix not in ('.py', '.js', '.html') or 'vendor' in path.parts:
                continue
            self.assertIsNone(re.search(r'qwen\d|glm\d|glm_ocr', path.read_text(encoding='utf-8'), re.I), str(path))

    def test_generated_model_cache_invalidates_and_exports(self):
        with tempfile.TemporaryDirectory() as root, patch.object(archview, 'ROOT', Path(root)), patch.object(archview, 'resolve_file', return_value=Path(root)/'My-model-8M'/'weights.safetensors'), patch.object(archview, 'model_stamp', return_value='first') as stamp:
            self.assertFalse(archview.model_package('model/weights.safetensors')['ready'])
            document = self.document()
            document['context'] = {'config': {'hidden_size': 8}}
            result = archview.save_model_package(archview.ModelPackageRequest(file='model/weights.safetensors', document=document))
            self.assertTrue(archview.model_package('model/weights.safetensors')['ready'])
            self.assertEqual(archview.get_manifest(result['id'])['context'], document['context'])
            archive = zipfile.ZipFile(io.BytesIO(archview.download_folder(result['id']).body))
            self.assertEqual(json.loads(archive.read('archview/archview.json'))['generated']['stamp'], 'first')
            stamp.return_value = 'changed'
            self.assertTrue(archview.model_package('model/weights.safetensors')['ready'])
            self.assertTrue(archview.model_package('model/weights.safetensors')['stale'])

    def document(self):
        return {'format': 'archview', 'version': 1, 'root': 'main', 'graphs': {'main': {'nodes': [{'id': 'conv', 'detail': {'html': 'details/conv.html'}}], 'edges': []}}}

    def test_folder_import_and_export_preserve_relative_assets(self):
        with tempfile.TemporaryDirectory() as root, patch.object(archview, 'ROOT', Path(root)):
            uploads = [UploadFile(io.BytesIO(json.dumps(self.document()).encode()), filename='model/archview.json'), UploadFile(io.BytesIO(b'<h1>Conv</h1>'), filename='model/details/conv.html')]
            result = archview.import_folder(uploads)
            self.assertEqual(archview.get_manifest(result['id']), self.document())
            cache = Path(root) / result['id'] / '__pycache__'
            cache.mkdir()
            (cache / 'generate.cpython-310.pyc').write_bytes(b'cache')
            archive = zipfile.ZipFile(io.BytesIO(archview.download_folder(result['id']).body))
            self.assertEqual(archive.read('archview/details/conv.html'), b'<h1>Conv</h1>')
            self.assertFalse(any('__pycache__' in name for name in archive.namelist()))

    def test_invalid_graph_links_and_paths_are_rejected(self):
        doc = self.document()
        doc['graphs']['main']['edges'] = [{'from': 'conv', 'to': 'missing'}]
        with self.assertRaises(HTTPException):
            archview.validate(doc)
        for name in ['../outside', 'C:/secret', '/absolute']:
            with self.assertRaises(HTTPException):
                archview.relative_path(name)

    def test_incomplete_import_is_removed(self):
        with tempfile.TemporaryDirectory() as root, patch.object(archview, 'ROOT', Path(root)):
            with self.assertRaises(HTTPException):
                archview.import_folder([UploadFile(io.BytesIO(json.dumps(self.document()).encode()), filename='archview.json')])
            self.assertEqual(list(Path(root).iterdir()), [])
