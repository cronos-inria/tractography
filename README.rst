Welcome to tractography's homepage!
===================================
  
`tractography`, abbreviated `tg`, is a Python package that implements different tractography algorithms.

The software provides the ``tractography`` Python module, which includes **functions and tools to produce streamlines from diffusion MRI**.

Quickstart
----------

Install
^^^^^^^

If you have a GPU and have the drivers installed and up-to-date, the install should be as simple as cloning the repository and using pip. We recommend installing in editable mode with

.. code-block:: bash

   git clone https://github.com/cronos-inria/tractography.git
   cd tractography
   pip install -e .

If you would like to use the CPU version, then we recommend using anaconda for the installation

.. code-block:: bash

    conda create -n tractography python=3
    conda activate tractography
    conda install anaconda::binutils
    conda install numpy
    conda install -c conda-forge pocl
    conda install -c conda-forge pyopencl
    git clone https://github.com/cronos-inria/tractography.git
    cd tractography
    pip install -e .

Testing
^^^^^^^

To verify the installation, make sure you are in the tractography directory and run

.. code-block:: bash

   python -m unittest

Command-line interface
^^^^^^^^^^^^^^^^^^^^^^

Many feature of the package are available via the command-line interface.
You can see the different subcommands using :code:`tractography --help`.
A simple streamline generation pipeline follows these steps:

1. estimate fibre orientation distributions (FOD);
2. sample starting seeds from the tracking-domain boundary or load a seed array;
3. run the tractography algorithm to generate streamlines.

This package supports steps 2 and 3, step 1 has to be performed with other software.
The tractogram command can load a seed file or sample seeds from the
tracking-domain boundary.

For example, run tractography with the transport algorithm using either a seed
file or boundary sampling:

.. code-block:: bash

   tractography tractogram path-to-fod.nii.gz tractogram.tck --number-of-seeds 100000 --algorithm transport
   tractography tractogram path-to-fod.nii.gz tractogram.tck --seeds seeds.txt --algorithm transport
   tractography tractogram path-to-fod.nii.gz tractogram-default.tck --algorithm transport

The seed file is optional. ``--number-of-seeds`` controls boundary sampling
and defaults to 1,000,000 when no seed file is supplied.
Seed arrays can be saved or loaded separately with ``tg.seeds.save`` and
``tg.seeds.load``.

An optional ``--domain`` can supply a 3D NIfTI or MGZ mask, or a VTU file containing
linear tetrahedra. For example, ``tractography tractogram
path-to-fod.nii.gz tractogram.tck --seeds seeds.txt --domain mesh.vtu`` uses the
tetrahedral mesh as the tracking domain. VTU meshes are read with meshio; the
domain boundary is derived from the tetrahedron connectivity.

Python
^^^^^^

To generate streamlines from the Python package using the diffusion (probabilistic) algorithm

.. code-block:: python

   import tractography as tg
   import nibabel as nib

   # Load the FOD and white-matter mask as images.
   fod = nib.load("fod.nii.gz")
   wm = nib.load("wm.nii.gz")

   # Configure the tracking domain and algorithm.
   domain = tg.domain.Image(wm)
   model = tg.local.RealSymmetricSphericalHarmonics(fod.shape[-1])
   algorithm = tg.algorithm.Diffusion(
      model, step_size=0.001, gamma=1.0, noise_variance=0.1
   )

   # Run tractography. The algorithm is passed directly, with no config object.
   streamlines = tg.tractogram(
      fod,
      50000,
      domain,
      algorithm,
      save_at=0.25,
      maximum_streamline_length=300.0,
      batch_size=50000,
   )
