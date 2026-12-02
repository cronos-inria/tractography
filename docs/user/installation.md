# Installation

PyPI support is planned, but the package must currently be installed from source.
The package makes extensive use of GPU acceleration, so GPU installation is the recommended way to use it, but a CPU installation is also possible.
Python 3.12 or newer is required.
Installing from source also requires [Git](https://git-scm.com/downloads).

## GPU installation

Install a vendor OpenCL runtime/ICD that exposes your GPU.
GPU drivers alone are not sufficient unless they include a working OpenCL runtime.
First, clone the repository:

```bash
git clone https://github.com/cronos-inria/tractography.git
cd tractography
```

[Pixi](https://pixi.prefix.dev/latest/installation/) is the recommended way to install the GPU environment on Linux x86-64 and macOS ARM64.
Install the project and its dependencies with:

```bash
pixi install
```

Check that the command-line interface starts and run the test suite:

```bash
pixi run tractography --help
pixi run test
```

As a pip fallback, install the package from the cloned source tree:

```bash
python -m pip install -e .
```

Install pytest, check the command-line interface, and run the test suite with:

```bash
python -m pip install pytest
tractography --help
python -m pytest -p no:cacheprovider test --ignore-glob='*/integration/*'
```

## CPU installation

For CPU-based OpenCL through PoCL, [install Pixi](https://pixi.prefix.dev/latest/installation/), clone the repository, and install the project's `cpu` environment:

```bash
git clone https://github.com/cronos-inria/tractography.git
cd tractography
pixi install -e cpu
```

The environment installs the project in editable mode along with PoCL and its Python dependencies. The committed Pixi environment is configured for Linux x86-64 and macOS ARM64.
For example, display the command-line help with `pixi run -e cpu tractography --help`, or run the test suite with `pixi run -e cpu test`.

For an initial runnable workflow after installation, see [Getting Started](getting-started.md).
