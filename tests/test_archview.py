import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from fastapi import HTTPException, UploadFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'backend'))
import archview

class ArchviewTests(unittest.TestCase):
    def document(self):
        return {'format': 'archview', 'version': 1, 'root': 'main', 'graphs': {'main': {'nodes': [{'id': 'conv', 'detail': {'html': 'details/conv.html'}}], 'edges': []}}}

    def test_folder_import_and_export_preserve_relative_assets(self):
        with tempfile.TemporaryDirectory() as root, patch.object(archview, 'ROOT', Path(root)):
            uploads = [UploadFile(io.BytesIO(json.dumps(self.document()).encode()), filename='model/archview.json'), UploadFile(io.BytesIO(b'<h1>Conv</h1>'), filename='model/details/conv.html')]
            result = archview.import_folder(uploads)
            self.assertEqual(archview.get_manifest(result['id']), self.document())
            archive = zipfile.ZipFile(io.BytesIO(archview.download_folder(result['id']).body))
            self.assertEqual(archive.read('archview/details/conv.html'), b'<h1>Conv</h1>')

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
