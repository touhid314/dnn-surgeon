# Archview v1

An Archview is a portable folder with `archview.json` at its root. Model-specific
wiring, formulas, shapes, neuron connectivity, source, generators and HTML details
belong inside that folder. `src/` contains the shared app, graph/primitive
renderers, checkpoint readers and window controls.

Packages are named after the model and parameter size, for example:

- `archviews/Qwen3.5-0.8B/`
- `archviews/Qwen2.5-0.5B/`
- `archviews/GLM-4-9B-0414/`

The checkpoint selector locates a package using its `checkpoint` or saved tensor
file references. Every shard of a checkpoint opens the same architecture. There
are no model-family switches in the app source. Unknown checkpoints show their
saved structure until an Archview is supplied; that structure is not presented
as an execution diagram.

Open File -> Open Archview folder, or put a folder directly under `archviews/`.
Imports are stored under their readable title; duplicate titles get a numbered
suffix. File -> Export Archview downloads the complete folder as a ZIP, including
HTML, styles, source and authoring files. Extract before importing.

## Basic document

```json
{
  "format": "archview",
  "version": 1,
  "title": "My-model-8M",
  "root": "main",
  "graphs": {
    "main": {
      "nodes": [
        {"id": "input", "title": "Input", "role": "input", "outputShape": "[B, 8]"},
        {"id": "linear", "title": "Linear", "formula": "y=xW^{\\mathsf T}",
         "outputShape": "[B, 2]", "detail": {"html": "details/linear.html"}}
      ],
      "edges": [{"from": "input", "to": "linear", "shape": "[B, 8]"}]
    }
  }
}
```

Node IDs are unique within each graph. Edges reference nodes in that graph.
Optional node fields are `description`, KaTeX `formula`, `inputShape`,
`outputShape`, `role`, `x`, `y`, `width`, `height`, `source`, `weights`, and
`detail`. Positions define flow columns and branch rows; the shared panel
compacts content and arrows. There is no automatic general cycle layout.

All graphs, including component popups, are arranged vertically by the shared reader. Saved composite
SVG blocks keep their horizontal internal layout. Independent input branches
occupy separate columns and join at their shared downstream blocks. Node order
comes from the saved edges, without model-specific layout rules. Set a graph's
`layout` to `{"direction": "horizontal"}` to keep its authored horizontal layout;
cyclic presentations also retain their authored layout. Neuron networks flow
top to bottom, with horizontal neuron rows and parallel gate/up branches.
Wheel scrolling follows the panel's flow direction,
with Shift + wheel available for horizontal scrolling.

`detail.graph` selects a nested graph, `detail.html` opens a relative HTML file,
and `detail.note` adds explanatory text. Edge `shape` is the tensor shape;
`label` describes the connection, such as identity skip. Authors supply shapes
and execution order; the reader does not infer them from saved tensor names.

Weights are objects with `name`, `shape`, `dtype` and `file`. The file key must
match an available checkpoint for Matrix/Plot links to work. A package does not
copy checkpoint bytes. Architecture and included source can be read without the
checkpoint or its generation environment.

## Detailed model packages

`context` saves configuration, module attributes, source and tensor metadata.
`checkpoint` is the selected checkpoint file key. A graph named `module:<path>`
may include a `recipe` with `nodes`, `edges`, `module`, `source`, and `note`.
Recipe nodes use `id`, `label`, `sub`, `x`, `y`, `w`, `h`, `path`, `shapes`,
`formula`, `io`, `parameterNames` and optional `detailOptions`. Recipe edges can
include `shape`. `variants` selects a recipe by incoming shape; `residualRecipe`
stores the actual residual operation.

A recipe's optional `neurons` object contains `layers`, `links` and `formula`.
Each layer is `[label, count, attributes]`. A connection is
`[from, to, mode, weightName, offsets]`; `mode` is null for learned weights or
`element` for element-wise wiring. `offsets` can contain `rowOffset` and
`colOffset`, supporting fused matrices without assuming parameter names. Bias
availability comes from recorded layer attributes. Exact values are fetched
from the checkpoint, never averaged or inferred.

`detailOptions.html` supplies package-local interactive details.
`detailOptions.operationDefinition` can supply `formulas`, `steps` and `note`
for a model-specific primitive. The shared app does not define its equation.

The root graph may have a `presentation` with saved SVG, a `viewBox`, and action
`bindings`. These preserve expanded overview layouts. Bindings contain `id`,
`title`, `path`, `prefixes`, `options`, `inspectOnly` and `description`. SVG scripts,
handlers and external references are removed before display.

HTML runs in a sandboxed iframe inside the existing desktop window. Scripts are
allowed, but app DOM/origin access is isolated. Include dependencies and assets
inside the package using relative URLs. Imported HTML is never used as a model
generator.

## Authoring and rebuilding

Each installed model includes its generator and model-specific authoring files.
The reader does not run these generators. Rebuild explicitly after changing a
checkpoint/configuration; stale snapshots are identified in the status bar.
Qwen generators use the package-local authoring page and require the running
inspector server. GLM's generator reads the local checkpoint and native source.

```powershell
.venv\Scripts\python.exe archviews\Qwen3.5-0.8B\generate.py
.venv\Scripts\python.exe archviews\Qwen2.5-0.5B\generate.py
.venv\Scripts\python.exe archviews\GLM-4-9B-0414\generate.py
```

GLM-4's package records four RMSNorm operations per decoder block, exact
identity-add residuals, a fused gate/up MLP with separate matrix row offsets,
and partial interleaved RoPE. Its interactive HTML details live in `details/`.
The official checkpoint is general-purpose text generation, not GLM-OCR.

The optional `runtime.traceAdapter` names a package-local Python adapter for
staged inference. Runtime adapters are native local code and are used only when
starting a trace; importing an architecture or viewing HTML does not run them.

Verify with the inspector server running:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -q
.venv\Scripts\python.exe scripts\verify_archview_browser.py
.venv\Scripts\python.exe scripts\verify_glm_archview_browser.py
.venv\Scripts\python.exe scripts\verify_vertical_archview_browser.py
```
