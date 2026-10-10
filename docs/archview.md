# Archview v1

An Archview is a folder with `archview.json` at its root. JSON describes blocks,
connections, and nested diagrams. Optional HTML/CSS/JavaScript/image files provide
custom interactive details. No Python model implementation is required to read it.

Open **File → Open Archview folder** in the architecture page. Imported folders are
copied to `archviews/` and survive server restarts. Alternatively, place a folder
directly in `archviews/` and select it from the model dropdown. Share the folder,
or use **File → Export Archview** to download a ZIP; extract before opening it.
Exporting an imported package preserves its assets. Exporting a native model
captures the available symbolic diagrams, native source, and weight references;
it does not package checkpoint bytes or execute the model. The example is at
`archviews/example/`.

```json
{
  "format": "archview",
  "version": 1,
  "title": "My model",
  "root": "main",
  "graphs": {
    "main": {
      "nodes": [
        {"id": "x", "title": "Input", "role": "input", "outputShape": "[B, 8]"},
        {"id": "linear", "title": "Linear", "description": "8 to 2, no bias",
         "formula": "y=xW^{\\mathsf T}", "outputShape": "[B, 2]",
         "detail": {"html": "details/linear.html"}}
      ],
      "edges": [{"from": "x", "to": "linear", "shape": "[B, 8]"}]
    }
  }
}
```

Graph node IDs must be unique. Edges refer to nodes in the same graph. Optional
node fields: `description`, KaTeX `formula`, `inputShape`, `outputShape`,
`role` (`input` or `output`), `x`, `y`, `width`, `height`, `source`, `weights`,
and `detail`. Positions describe left-to-right ordering and branch rows; the
shared panel compacts blocks to content and arrow-label width. Cyclic connections
may be specified, but there is no automatic general-purpose cycle layout.

`detail.graph` references another entry in `graphs`. `detail.html` references a
file relative to the package root. `detail.note` provides explanatory text.
Blocks without either still open an inspector with their formula, metadata,
source and saved-weight references. Back, zoom, Fit, and fullscreen retain the
app's existing behavior for graph views. HTML views use the same window chrome
and can implement their own interactive visualization.

Edges may include `shape` and `label` (connection meaning, e.g. identity skip).
If `shape` is absent, the source node's `outputShape` is used. Shapes are author
provided text; the reader does not infer or claim execution order or dimensions.

Weights are optional objects `{ "name": "layer.weight", "shape": [2,8],
"dtype": "F32", "file": "checkpoint/model.safetensors" }`. `file` must match a
checkpoint already available in the app for Matrix/Plot links to work. Packages
without checkpoints still show their complete architecture.

HTML is loaded in a sandboxed iframe that permits scripts but isolates it from
the app's DOM and origin. Use relative URLs for CSS, JS, and images so the folder
remains portable. Include any libraries you need in the folder, and preserve
their licenses. Avoid machine-specific absolute paths and external dependencies.
