# Installation

Python 3.12 or newer is required.

## GPU installation

If you have a GPU and the drivers are installed and up to date, clone the repository and install it in editable mode:

```bash
git clone https://github.com/cronos-inria/tractography.git
cd tractography
pip install -e .
```

## CPU installation

For CPU-based OpenCL through PoCL, the repository provides a Pixi environment. Install Pixi, clone the repository, and run project commands from the checkout with `pixi run -e cpu <command>`.

For an initial runnable workflow after installation, see [Getting Started](getting-started.md).
