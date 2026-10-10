import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "backend"))
from safetensor_inspector import read_manifest, read_matrix
from terrain_sampler import exact_plot_values


class ExactPlotTests(unittest.TestCase):
    def test_higher_rank_views_preserve_all_values_and_original_coordinates(self):
        for shape in ((6, 1, 4), (2, 3, 4), (2, 2, 3, 4)):
            with self.subTest(shape=shape), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'model.safetensors'
                values = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32).reshape(shape)
                save_file({'weights': values}, str(path))
                manifest = read_manifest(path)
                rows, cols = values.numel() // shape[-1], shape[-1]
                plot = exact_plot_values(path, manifest, 'weights', 0, rows, 0, cols, (), flatten=True)
                matrix = read_matrix(path, manifest, 'weights', 0, 0, rows, cols, [], flatten=True)
                self.assertEqual(plot['values'], values.reshape(rows, cols).tolist())
                self.assertEqual(matrix['shape'], [rows, cols])
                for row in range(rows):
                    for col in range(cols):
                        cell = matrix['cells'][row][col]
                        self.assertEqual(float(cell['value']), plot['values'][row][col])
                        self.assertEqual(values[tuple(cell['coordinates'])].item(), float(cell['value']))
                # Explicit slices remain available for callers requesting them.
                sliced = read_matrix(path, manifest, 'weights', 0, 0, shape[-2], cols, [1] * (len(shape) - 2))
                self.assertEqual(float(sliced['cells'][0][0]['value']), values[tuple([1] * (len(shape) - 2) + [0, 0])].item())

    def test_opposite_weights_and_spikes_are_not_averaged(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.safetensors"
            values = torch.tensor([[10., -10., 1., -1.], [2., -2., 3., -3.]], dtype=torch.bfloat16)
            save_file({"weights": values}, str(path))
            manifest = read_manifest(path)
            result = exact_plot_values(path, manifest, "weights", 0, 2, 0, 4, ())
            self.assertEqual(result["values"], values.float().tolist())
            self.assertEqual(result["row_edges"], [0, 1, 2])
            self.assertEqual(result["col_edges"], [0, 1, 2, 3, 4])
            self.assertTrue(result["exact"])

    def test_adjacent_tiles_preserve_all_coordinates_and_global_extrema(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.safetensors"
            values = torch.arange(24, dtype=torch.float32).reshape(4, 6)
            save_file({"weights": values}, str(path))
            manifest = read_manifest(path)
            left = exact_plot_values(path, manifest, "weights", 0, 4, 0, 3, ())
            right = exact_plot_values(path, manifest, "weights", 0, 4, 3, 6, ())
            restored = [a + b for a, b in zip(left["values"], right["values"])]
            self.assertEqual(restored, values.tolist())
            self.assertEqual(right["col_edges"], [3, 4, 5, 6])
            self.assertEqual(left["tensor_summary"], {"raw_min": 0., "raw_max": 23.})
            self.assertEqual(left["tensor_summary"], right["tensor_summary"])

    def test_long_vectors_keep_every_value(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.safetensors"
            values = torch.arange(8192, dtype=torch.float32)
            save_file({"weights": values}, str(path))
            result = exact_plot_values(path, read_manifest(path), "weights", 0, 1, 0, 8192, ())
            self.assertEqual(result["values"][0], values.tolist())
            self.assertEqual(result["grid_shape"], [1, 8192])
