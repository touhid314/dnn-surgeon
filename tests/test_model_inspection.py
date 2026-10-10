import json
import struct
import sys
import tempfile
import unittest
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "backend"))
from fastapi.testclient import TestClient
from main import app
from model_architecture import inspect_architecture
from execution_graph import ForwardRecorder
from safetensor_inspector import OPENED_FILES, MODELS_DIR
import torch


class ModelInspectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.weights = self.folder / "model.safetensors"
        header = json.dumps({"linear.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}).encode()
        self.weights.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<4f", 1, 2, 3, 4))
        self.client = TestClient(app)
        self.files = dict(OPENED_FILES)
        self.created = []

    def tearDown(self):
        OPENED_FILES.clear(); OPENED_FILES.update(self.files)
        for folder in self.created:
            shutil.rmtree(folder)
        self.temp.cleanup()

    def test_open_without_onnx_and_no_config(self):
        r = self.client.post("/api/safetensors/open", json={"path": str(self.weights)})
        self.assertEqual(r.status_code, 200, r.text)
        r = self.client.get("/api/safetensors/architecture", params=r.json())
        self.assertEqual(r.status_code, 200, r.text)
        self.assertFalse(r.json()["implementation"]["available"])
        self.assertEqual(len(r.json()["tensors"]), 1)

    def test_upload_weights_without_onnx(self):
        r = self.client.post("/api/safetensors/upload", files=[("weights", ("model.safetensors", self.weights.read_bytes()))])
        self.assertEqual(r.status_code, 200, r.text)
        self.created.append((MODELS_DIR / r.json()["file"]).parent)
        self.assertEqual(self.client.get("/api/safetensors/architecture", params=r.json()).status_code, 200)

    def test_qwen_resolves_native_module_tree_and_forward_source(self):
        path = next((MODELS_DIR / "Qwen3.5-0.8B").glob("*.safetensors"))
        d = inspect_architecture(path)
        impl = d["implementation"]
        self.assertTrue(impl["available"], impl.get("reason"))
        self.assertEqual(impl["class"], "Qwen3_5ForConditionalGeneration")
        names = {m["name"] for m in impl["modules"]}
        self.assertIn("model.language_model.layers.0.linear_attn", names)
        self.assertIn("model.language_model.layers.3.self_attn", names)
        self.assertIn("model.visual.blocks.0", names)
        layer = next(m for m in impl["modules"] if m["name"] == "model.language_model.layers.0")
        source = impl["classes"][layer["class"]]
        self.assertIn("residual + hidden_states", source["code"])
        self.assertTrue(Path(source["file"]).is_file())

    def test_recorder_preserves_residual_and_weight_dependencies(self):
        class Residual(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2, bias=False)
            def forward(self, x):
                return self.linear(x) + x
        model = Residual().eval()
        recorder = ForwardRecorder(model, [{"name": "linear.weight", "shape": [2, 2], "file": "test/model.safetensors"}])
        x = torch.ones(1, 2)
        recorder.register(x, "main:input:x", "x")
        with torch.inference_mode(), recorder:
            result = model(x)
        addition = next(n for n in recorder.nodes if n["op"] == "aten.add.Tensor")
        self.assertIn("x", addition["inputs"])
        self.assertIn({"from": "main:input:x", "to": addition["id"], "value": "x"}, recorder.edges)
        self.assertTrue(any(n["weights"] for n in recorder.nodes))
        self.assertEqual(recorder.source(result)[0], addition["id"])

    def test_invalid_weights_upload_cleans_folder(self):
        before = set(MODELS_DIR.glob("uploaded-*"))
        r = self.client.post("/api/safetensors/upload", files=[("weights", ("model.safetensors", b"invalid"))])
        self.assertEqual(r.status_code, 400)
        self.assertEqual(before, set(MODELS_DIR.glob("uploaded-*")))


if __name__ == "__main__":
    unittest.main()
