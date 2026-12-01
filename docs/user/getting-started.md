# Getting Started

After [installing tractography](installation.md), run this first tracking workflow.

## Quickstart (Python)

The example below downloads the iFOD dataset, uses its FreeSurfer white-matter mask to define the tracking domain, and generates a tractogram from its FOD image.
The first run downloads the data and requires internet access and a working OpenCL runtime.
The dataset is cached, so subsequent runs reuse the downloaded files.
The documented example is also covered by the opt-in integration test `pixi run -e cpu test-examples`.

```python
--8<-- "examples/iflow_tractogram.py"
```

Run the example with `python examples/iflow_tractogram.py`.
By default, the script saves `iflow-tractogram.tck` in the current directory.
Pass `--output path/to/file.tck` to choose another output path.
