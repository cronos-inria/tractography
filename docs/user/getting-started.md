# Getting Started

After [installing tractography](installation.md), run this first tracking workflow.

Both sections below use the public example dataset: a four-dimensional FOD image storing spherical-harmonic coefficients (`sub-001_fod.nii.gz`) and a FreeSurfer white-matter segmentation (`wm.mgz`) used as the tracking [domain](domains.md).
The FOD image uses a real, symmetric spherical-harmonics representation with `lmax = 8` (45 coefficients per voxel), the same basis used by [DIPY](https://dipy.org/) and [MRtrix3](https://www.mrtrix.org/).
Every nonzero voxel of `wm.mgz` is a white-matter voxel, so it can be passed directly as a voxel domain without building a separate mask.
The dataset is downloaded on first use and cached, so later runs reuse the downloaded files.

Both the transport and diffusion algorithms are shown below.
Deterministic and probabilistic tracking are also available; see [Choosing an algorithm](index.md#choosing-an-algorithm) and [Concepts, Theory & Conventions](../concepts/index.md) for their descriptions.

## Command-line interface

If you are using Pixi, simply precede all commands with `pixi run`, for example `pixi run tractography --help`.
If you are using a CPU build, also include the `-e cpu` option to all commands, for example `pixi run -e cpu tractography --help`.
Download the dataset with the `download` command, which prints the extracted dataset directory:

```bash
DATA_DIR=$(tractography download)
echo $DATA_DIR
```

Generate a transport tractogram from the FOD image, using `wm.mgz` as the voxel domain:

```bash
tractography tractogram \
    "$DATA_DIR/derivatives/sub-001/mrtrix3/sub-001_fod.nii.gz" \
    transport-tractogram.tck \
    --domain "$DATA_DIR/derivatives/sub-001/freesurfer/mri/wm.mgz" \
    --algorithm transport \
        --number-of-seeds 100000
```

The diffusion algorithm uses the same inputs, selected with `--algorithm diffusion`:

```bash
tractography tractogram \
    "$DATA_DIR/derivatives/sub-001/mrtrix3/sub-001_fod.nii.gz" \
    diffusion-tractogram.tck \
    --domain "$DATA_DIR/derivatives/sub-001/freesurfer/mri/wm.mgz" \
    --algorithm diffusion \
        --number-of-seeds 100000 \
    --rng 42
```

The examples save tractograms in `.tck` format; pass a `.trx` output path instead to stream TRX output in batches.
Pass `--algorithm deterministic` or `--algorithm probabilistic` to use those algorithms instead.
Run `tractography tractogram --help` for the remaining options, such as `--save-at`, `--maximum-streamline-length`, and TRX batching with `--batch-size`.

To save the configured voxel domain once as a reusable HDF5 file, run `tractography domain` and pass the result to later tracking commands with `--domain`:

```bash
tractography domain \
    "$DATA_DIR/derivatives/sub-001/freesurfer/mri/wm.mgz" \
    white-matter-domain.h5
```

The saved domain can replace the original MGZ path in the tractogram examples above.
See the [domain guide](domains.md#create-a-domain-from-the-command-line) for label selection and optional boundary visualization export.

## Python interface

`tg.data.download` downloads and caches the same dataset, and `tg.tractogram` is the main entry point for tracking.
Passing a 4D FOD image infers the [local model](local-models.md) automatically, and passing the `wm.mgz` image directly as `domain` uses its nonzero voxels as the voxel domain:

```python
import nibabel as nib
import tractography as tg

data_dir = tg.data.download()
fod_path = data_dir / "derivatives" / "sub-001" / "mrtrix3" / "sub-001_fod.nii.gz"
wm_path = data_dir / "derivatives" / "sub-001" / "freesurfer" / "mri" / "wm.mgz"

fod = nib.loadsave.load(fod_path)
domain = nib.loadsave.load(wm_path)

# Transport tracking is used when `algorithm` is omitted.
transport_tractogram = tg.tractogram(fod, seeds=100000, domain=domain)
nib.streamlines.save(transport_tractogram, "transport-tractogram.tck")
```

Pass an explicit algorithm instance to use diffusion tracking instead.
Diffusion requires a local model built from the FOD image's coefficient count:

```python
local_model = tg.local.from_shape(fod.shape, model="sh")
diffusion_algorithm = tg.algorithm.Diffusion(local_model, rng=42)

diffusion_tractogram = tg.tractogram(
    fod, seeds=100000, domain=domain, algorithm=diffusion_algorithm
)
nib.streamlines.save(diffusion_tractogram, "diffusion-tractogram.tck")
```

`tg.algorithm.Deterministic` and `tg.algorithm.Probabilistic` are constructed the same way, from the same `local_model`, and passed as `algorithm=` to `tg.tractogram`.

For a lower-level walkthrough that builds the [domain](domains.md), [field](fields.md), and [local model](local-models.md) objects explicitly, see `examples/iflow_tractogram.py`:

```python
--8<-- "examples/iflow_tractogram.py"
```

Run the example with `python examples/iflow_tractogram.py`.
By default, the script saves `iflow-tractogram.tck` in the current directory.
Pass `--output path/to/file.tck` to choose another output path.
The documented example is also covered by the opt-in integration test `pixi run -e cpu test-examples`.
