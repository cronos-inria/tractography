from importlib.metadata import PackageNotFoundError, version

import numpy as np
import numpy.typing as npt
from nibabel.affines import apply_affine
from nibabel.nifti1 import Nifti1Image
from nibabel.spatialimages import SpatialImage
from nibabel.streamlines.tractogram import Tractogram
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from . import (
    algorithm,
    data,
    domain,
    field,
    local,
    opencl,
    seeds,
    tracking,
    utils,
)
from .algorithm import BaseAlgorithm, Transport
from .domain import BaseDomain, boundary
from .domain import Image as ImageDomain
from .field import BaseField
from .field import Image as ImageField
from .opencl import OpenCLRuntime

try:
    __version__ = version("tractography")
except PackageNotFoundError:
    __version__ = "0+unknown"

_seeds = seeds

__all__ = [
    "__version__",
    "algorithm",
    "data",
    "domain",
    "field",
    "local",
    "opencl",
    "seeds",
    "tracking",
    "utils",
    "OpenCLRuntime",
    "BaseAlgorithm",
    "Transport",
    "BaseDomain",
    "ImageDomain",
    "boundary",
    "BaseField",
    "ImageField",
    "connectome",
    "tod",
    "tractogram",
]


def _validate_algorithm(tracking_algorithm: BaseAlgorithm) -> None:
    if not isinstance(tracking_algorithm, BaseAlgorithm):
        raise TypeError("algorithm must be a BaseAlgorithm instance.")


def connectome(
    field: SpatialImage | field.BaseField,
    n_seeds: int = 1000000,
    domain: domain.BaseDomain | SpatialImage | None = None,
    algorithm: BaseAlgorithm | None = None,
    segmentation: SpatialImage | None = None,
    *,
    model: str | None = None,
    distance_upper_bound: float = 4.0,
    maximum_streamline_length: float = 300.0,
    minimum_streamline_length: float = 0.0,
    runtime: OpenCLRuntime | None = None,
    rng: utils.RNGInput = None,
) -> tuple[csr_matrix, npt.NDArray]:
    """Generate a boundary or region connectome.

    ``field`` may be a supported four-dimensional spatial image or an existing
    spatial field. For an image, the corresponding local model is inferred
    from its coefficient count. If ``algorithm`` is omitted, transport is
    selected. The tracking domain defaults to nonzero image-field voxels.

    Without ``segmentation``, the raw directed boundary-vertex connectome is
    returned as a CSR matrix, with vertex indices in ``labels``. When a
    segmentation is supplied, boundary vertices are assigned to their nearest
    positive segmentation voxel within ``distance_upper_bound``. The directed
    boundary matrix is aggregated by region without symmetrizing it, and the
    result remains a CSR matrix. Its start distribution follows the selected
    domain's boundary density; per-track barycentric deposition is unchanged
    and is not multiplied by density.

    Args:
        field: A supported 4D spatial image or a prepared spatial field.
        n_seeds: Number of tracks to launch from the FOD-domain boundary.
        domain: Optional tracking domain, either a domain object or a 3D
            NiBabel ``SpatialImage``. If omitted, nonzero image-field voxels
            are used.
        algorithm: Orientation-update algorithm. Defaults to transport using
            the local model inferred from the field's parameter count.
        model: Optional ``"auto"``, ``"dti"``, or ``"sh"`` choice used when
            constructing the default algorithm. Automatic selection treats
            six coefficients as DTI; use ``"sh"`` for a six-coefficient SH model.
        segmentation: Optional 3D spatial image of positive integer region
            labels.
        distance_upper_bound: Maximum distance for assigning a boundary vertex
            to a nonzero segmentation voxel.
        maximum_streamline_length: Maximum propagation distance, limiting each
            track to ``floor(maximum_streamline_length / algorithm.step_size)``
            steps.
        minimum_streamline_length: Minimum propagated distance for a track to
            contribute to the connectome.
        runtime: Optional OpenCL runtime to reuse. One is created when omitted.
        rng: Integer seed, NumPy generator, or ``None`` for boundary sampling.

    Returns:
        A tuple containing the directed connectome as a SciPy CSR matrix and
        its row/column labels. Without a segmentation, labels are boundary
        vertex indices; with a segmentation, they are the positive region
        labels.
    """

    if not isinstance(n_seeds, (int, np.integer)) or n_seeds < 0:
        raise ValueError("n_seeds must be a non-negative integer.")
    if not np.isfinite(distance_upper_bound) or distance_upper_bound < 0:
        raise ValueError("distance_upper_bound must be finite and non-negative.")
    if not np.isfinite(maximum_streamline_length) or maximum_streamline_length < 0:
        raise ValueError("maximum_streamline_length must be finite and non-negative.")
    if not np.isfinite(minimum_streamline_length) or minimum_streamline_length < 0:
        raise ValueError("minimum_streamline_length must be finite and non-negative.")
    if minimum_streamline_length > maximum_streamline_length:
        raise ValueError(
            "minimum_streamline_length must not exceed maximum_streamline_length."
        )

    seg_data = None
    labels = None
    if segmentation is not None:
        if not isinstance(segmentation, SpatialImage):
            raise TypeError("segmentation must be a SpatialImage or None.")

        # Use the proxy directly to avoid get_fdata()'s cached float64 copy.
        seg_data = np.asanyarray(segmentation.dataobj)
        if seg_data.ndim != 3:
            raise ValueError("Segmentation image must be three-dimensional.")
        labels = np.unique(seg_data[seg_data > 0])
        labels = labels[labels > 0]
        if len(labels) == 0:
            return csr_matrix((0, 0), dtype=np.float32), labels

    if isinstance(field, SpatialImage):
        if field.ndim != 4:
            raise ValueError("The tracking image must be four-dimensional.")
        tracking_field = ImageField(field)

        # Avoid get_fdata()'s cached float64 copy when deriving the mask.
        domain_image = Nifti1Image(
            np.any(np.asanyarray(field.dataobj) != 0, axis=-1).astype(np.uint8),
            field.affine if field.affine is not None else np.eye(4),
        )
        model_shape = field.shape
    elif isinstance(field, BaseField):
        tracking_field = field
        model_shape = (field.n_parameters,)
        if isinstance(field, ImageField):
            domain_image = Nifti1Image(
                np.any(field.values != 0, axis=-1).astype(np.uint8),
                np.linalg.inv(field.inverse_affine),
            )
        else:
            domain_image = None
    else:
        raise TypeError("field must be a SpatialImage or a BaseField instance.")

    if algorithm is None:
        local_model = local.from_shape(model_shape, model=model)
        tracking_algorithm = Transport(local_model)
    else:
        if model is not None:
            raise ValueError("model cannot be combined with an explicit algorithm.")
        _validate_algorithm(algorithm)
        tracking_algorithm = algorithm
    if tracking_algorithm.local_model.n_parameters != tracking_field.n_parameters:
        raise ValueError(
            "Algorithm local model parameter count does not match the field: "
            f"{tracking_algorithm.local_model.n_parameters} != "
            f"{tracking_field.n_parameters}"
        )

    if domain is not None and not isinstance(domain, (SpatialImage, BaseDomain)):
        raise TypeError("domain must be a BaseDomain, SpatialImage, or None.")
    if isinstance(domain, SpatialImage):
        tracking_domain = ImageDomain(domain)
    elif domain is not None:
        tracking_domain = domain
    elif domain_image is not None:
        # Read directly from the proxy without populating the float64 cache.
        if not np.any(np.asanyarray(domain_image.dataobj) != 0):
            if labels is None:
                return csr_matrix((0, 0), dtype=np.float32), np.empty(0, dtype=np.intp)
            return csr_matrix((len(labels), len(labels)), dtype=np.float32), labels
        tracking_domain = ImageDomain(domain_image)
    else:
        raise ValueError("A domain is required when the field is not an image field.")

    boundary_matrix = tracking.connectome(
        tracking_field,
        n_seeds,
        tracking_domain,
        tracking_algorithm,
        maximum_streamline_length=maximum_streamline_length,
        minimum_streamline_length=minimum_streamline_length,
        runtime=runtime,
        rng=rng,
    )

    if labels is None:
        return boundary_matrix, np.arange(boundary_matrix.shape[0], dtype=np.intp)

    assert seg_data is not None and labels is not None and segmentation is not None
    voxel_indices = np.argwhere(seg_data > 0)
    affine = segmentation.affine if segmentation.affine is not None else np.eye(4)
    voxel_centers = apply_affine(affine, voxel_indices)
    distances, nearest = cKDTree(voxel_centers).query(
        tracking_domain.boundary.vertices,
        distance_upper_bound=distance_upper_bound,
    )
    distances = np.asarray(distances).reshape(-1)
    nearest = np.asarray(nearest, dtype=np.intp).reshape(-1)
    assigned = np.isfinite(distances)
    label_indices = {label: index for index, label in enumerate(labels)}
    vertex_labels = np.zeros(len(tracking_domain.boundary.vertices), dtype=np.intp)
    assigned_voxels = voxel_indices[nearest[assigned]]
    assigned_labels = seg_data[
        assigned_voxels[:, 0], assigned_voxels[:, 1], assigned_voxels[:, 2]
    ]
    vertex_labels[assigned] = np.fromiter(
        (label_indices[label] for label in assigned_labels),
        dtype=np.intp,
        count=np.count_nonzero(assigned),
    )
    selected = np.flatnonzero(assigned)
    assignment = csr_matrix(
        (
            np.ones(len(selected), dtype=np.float32),
            (vertex_labels[selected], selected),
        ),
        shape=(len(labels), len(vertex_labels)),
    )
    matrix = (assignment @ boundary_matrix @ assignment.T).tocsr()
    return matrix, labels


def tod(
    field: SpatialImage | field.BaseField,
    n_seeds: int = 1000000,
    domain: domain.BaseDomain | SpatialImage | None = None,
    algorithm: BaseAlgorithm | None = None,
    *,
    model: str | None = None,
    maximum_streamline_length: float = 300.0,
    minimum_streamline_length: float = 0.0,
    runtime: OpenCLRuntime | None = None,
    rng: utils.RNGInput = None,
    normalize: bool = True,
    symmetric: bool = True,
) -> Nifti1Image:
    """Estimate a track-orientation distribution (TOD) from a field.

    ``field`` may be a supported four-dimensional spatial image or an existing
    spatial field. For an image, the local model is inferred from its
    coefficient count. If ``algorithm`` is omitted, transport is selected.
    Seeds are sampled from the piecewise-linear density on the boundary of
    ``domain`` (uniform by default). When no domain is supplied, nonzero
    image-field voxels define it. The TOD is accumulated on the field's image
    grid. For a custom field, an image-backed domain is required to define the
    output grid. Each nonempty voxel is normalized to unit integral by default.
    Set ``normalize=False`` to retain the accumulated SH coefficients.
    By default, output contains 45 symmetric real SH coefficients through
    degree 8. Set ``symmetric=False`` to output 81 real coefficients for all
    degrees 0 through 8. This option changes TOD output only and does not
    change the tracking field's local-model interpretation.

    Args:
        field: A supported 4D spatial image or a prepared spatial field.
        n_seeds: Number of boundary-seeded tracks.
        domain: Optional tracking domain, either a domain object or a 3D
            NiBabel ``SpatialImage``. If omitted, nonzero image-field voxels
            are used.
        algorithm: Orientation-update algorithm. Defaults to transport using
            the local model inferred from the field's parameter count.
        model: Optional ``"auto"``, ``"dti"``, or ``"sh"`` choice used when
            constructing the default algorithm. Automatic selection treats
            six coefficients as DTI; use ``"sh"`` for a six-coefficient SH model.
        maximum_streamline_length: Maximum propagation distance, limiting each
            track to ``floor(maximum_streamline_length / algorithm.step_size)``
            steps.
        minimum_streamline_length: Minimum propagated distance required for a
            track to contribute to the TOD.
        runtime: Optional OpenCL runtime to reuse. One is created when omitted.
        rng: Integer seed, NumPy generator, or ``None`` for boundary sampling.
        normalize: Whether to normalize each nonempty voxel to unit integral.
        symmetric: Whether to use the 45-coefficient symmetric basis. When
            false, output includes all degrees 0 through 8.

    Returns:
        A NIfTI image with 45 real, symmetric spherical-harmonic TOD
        coefficients per voxel by default, or 81 real coefficients when
        ``symmetric`` is false.

    Raises:
        TypeError: If the field, domain, or algorithm has an unsupported type.
        ValueError: If the image/model is unsupported, the field and algorithm
            are incompatible, or a numeric option is invalid.
    """

    if not isinstance(n_seeds, (int, np.integer)) or n_seeds < 0:
        raise ValueError("n_seeds must be a non-negative integer.")
    if not np.isfinite(maximum_streamline_length) or maximum_streamline_length < 0:
        raise ValueError("maximum_streamline_length must be finite and non-negative.")
    if not np.isfinite(minimum_streamline_length) or minimum_streamline_length < 0:
        raise ValueError("minimum_streamline_length must be finite and non-negative.")
    if minimum_streamline_length > maximum_streamline_length:
        raise ValueError(
            "minimum_streamline_length must not exceed maximum_streamline_length."
        )
    if isinstance(field, SpatialImage):
        if field.ndim != 4:
            raise ValueError("The tracking image must be four-dimensional.")
        tracking_field = ImageField(field)

        # Avoid get_fdata()'s cached float64 copy when deriving the mask.
        domain_image = Nifti1Image(
            np.any(np.asanyarray(field.dataobj) != 0, axis=-1).astype(np.uint8),
            field.affine if field.affine is not None else np.eye(4),
        )
        model_shape = field.shape
        grid_shape = field.shape[:3]
        grid_affine = field.affine if field.affine is not None else np.eye(4)
        grid_header = field.header.copy() if isinstance(field, Nifti1Image) else None
    elif isinstance(field, BaseField):
        tracking_field = field
        model_shape = (field.n_parameters,)
        if isinstance(field, ImageField):
            domain_image = Nifti1Image(
                np.any(field.values != 0, axis=-1).astype(np.uint8),
                np.linalg.inv(field.inverse_affine),
            )
            grid_shape = tuple(int(size) for size in field.dims[:3])
            grid_affine = np.linalg.inv(field.inverse_affine)
            grid_header = None
        else:
            domain_image = None
            grid_shape = None
            grid_affine = None
            grid_header = None
    else:
        raise TypeError("field must be a SpatialImage or a BaseField instance.")

    if algorithm is None:
        local_model = local.from_shape(model_shape, model=model)
        tracking_algorithm = Transport(local_model)
    else:
        if model is not None:
            raise ValueError("model cannot be combined with an explicit algorithm.")
        _validate_algorithm(algorithm)
        tracking_algorithm = algorithm
    if tracking_algorithm.local_model.n_parameters != tracking_field.n_parameters:
        raise ValueError(
            "Algorithm local model parameter count does not match the field: "
            f"{tracking_algorithm.local_model.n_parameters} != "
            f"{tracking_field.n_parameters}"
        )

    if domain is not None and not isinstance(domain, (SpatialImage, BaseDomain)):
        raise TypeError("domain must be a BaseDomain, SpatialImage, or None.")
    if isinstance(domain, SpatialImage):
        if domain.ndim != 3:
            raise ValueError("Domain image must be three-dimensional.")
        domain_image = domain
        if grid_shape is None:
            grid_shape = domain.shape
            grid_affine = domain.affine
            grid_header = (
                domain.header.copy() if isinstance(domain, Nifti1Image) else None
            )
    elif domain is not None:
        tracking_domain = domain
        if grid_shape is None and isinstance(domain, ImageDomain):
            grid_shape = tuple(int(size) for size in domain.dims[:3])
            grid_affine = np.linalg.inv(domain.inverse_affine)
    elif domain_image is not None:
        domain = domain_image
    else:
        raise ValueError("A domain is required when the field is not an image field.")

    if grid_shape is None or grid_affine is None:
        raise ValueError(
            "A field image or image-based domain is required to define the TOD grid."
        )

    grid_header = grid_header.copy() if grid_header is not None else None
    if grid_header is not None:
        grid_header.set_data_shape(grid_shape)
        grid_header.set_data_dtype(np.float32)
    image_grid = Nifti1Image(
        np.zeros(grid_shape, dtype=np.float32), grid_affine, header=grid_header
    )

    if isinstance(domain, SpatialImage):
        # Read directly from the proxy without populating the float64 cache.
        if not np.any(np.asanyarray(domain.dataobj) != 0):
            output_header = image_grid.header.copy()
            n_coefficients = 45 if symmetric else 81
            output_header.set_data_shape(tuple(grid_shape) + (n_coefficients,))
            return Nifti1Image(
                np.zeros(tuple(grid_shape) + (n_coefficients,), dtype=np.float32),
                grid_affine,
                header=output_header,
            )
        tracking_domain = ImageDomain(domain)
    elif domain is None:
        raise ValueError("Could not infer a tracking domain from the field.")

    return tracking.tod(
        tracking_field,
        n_seeds,
        tracking_domain,
        tracking_algorithm,
        image_grid,
        maximum_streamline_length=maximum_streamline_length,
        minimum_streamline_length=minimum_streamline_length,
        runtime=runtime,
        rng=rng,
        normalize=normalize,
        symmetric=symmetric,
    )


def tractogram(
    field: SpatialImage | field.BaseField,
    seeds: npt.NDArray[np.float32] | int,
    domain: domain.BaseDomain | SpatialImage | None = None,
    algorithm: BaseAlgorithm | None = None,
    *,
    model: str | None = None,
    save_at: float = 1.0,
    maximum_streamline_length: float = 300.0,
    minimum_streamline_length: float = 0.0,
    batch_size: int = 50000,
    runtime: OpenCLRuntime | None = None,
    rng: utils.RNGInput = None,
) -> Tractogram:
    """Generate streamlines from a spatial image or an existing field.

    This is the main entry point for tractography. Pass a four-dimensional
    spatial image containing either six diffusion-tensor coefficients per voxel
    or 45 real, symmetric spherical-harmonic coefficients per voxel. The
    appropriate local model and image field are created automatically. A
    prepared :class:`tractography.field.BaseField` can also be passed directly.

    If ``algorithm`` is omitted, transport tracking is used. If ``domain`` is
    omitted, the nonzero voxels of the image field define the tracking domain.
    For a custom field, provide a domain unless the field is an image field
    created by this package.

    ``seeds`` may be an array with shape ``(n_seeds, 8)`` or an integer count.
    Array rows use the canonical layout ``(x, y, z, 1, dx, dy, dz, 0)``.
    Directions are normalized. An integer samples seed
    locations from the piecewise-linear density on the domain boundary
    (uniform by default), nudges them slightly inside the domain, and points
    each seed inward.

    Example:
        ``tractogram(fod_image, seeds=10000)``

    The returned NiBabel tractogram is held in memory. For very large runs,
    use the command-line interface, which can stream TRX output in batches.

    Args:
        field: A supported 4D spatial image or a prepared spatial field.
        seeds: An ``(n_seeds, 8)`` array of seed positions and directions, or
            a non-negative number of boundary seeds to generate.
        domain: Optional tracking domain, either a domain object or a 3D
            NiBabel ``SpatialImage``. If omitted, nonzero image-field voxels
            are used.
        algorithm: Orientation-update algorithm. Defaults to transport using
            the local model inferred from the field's parameter count.
        model: Optional ``"auto"``, ``"dti"``, or ``"sh"`` choice used when
            constructing the default algorithm. Automatic selection treats
            six coefficients as DTI; use ``"sh"`` for a six-coefficient SH model.
        save_at: Distance interval between saved points, in field coordinates.
        maximum_streamline_length: Maximum propagation distance per track.
            It limits tracking to ``floor(maximum_streamline_length /
            algorithm.step_size)`` steps. Saved-point capacity is computed
            separately from ``save_at`` and includes the initial seed.
        minimum_streamline_length: Minimum propagated distance for retaining
            a streamline, independent of ``save_at``.
        batch_size: Maximum seeds passed to each low-level tracking call.
        runtime: Optional OpenCL runtime to reuse across seed generation and
            tracking. One is created when omitted.
        rng: Integer seed, NumPy generator, or ``None`` for generated boundary
            seeds. It does not control the algorithm's stochastic updates.

    Returns:
        A NiBabel tractogram whose points are in the field/domain world
        coordinate system.

    Raises:
        TypeError: If the field, seeds, domain, or algorithm has an unsupported
            type.
        ValueError: If the image/model is unsupported, the field and algorithm
            are incompatible, or a numeric tracking option is invalid.
    """

    if not np.isfinite(save_at) or save_at <= 0:
        raise ValueError("save_at must be finite and positive.")
    if not np.isfinite(maximum_streamline_length) or maximum_streamline_length < 0:
        raise ValueError("maximum_streamline_length must be finite and non-negative.")
    if maximum_streamline_length < save_at:
        raise ValueError(
            "maximum_streamline_length must be greater than or equal to save_at."
        )
    if not np.isfinite(minimum_streamline_length) or minimum_streamline_length < 0:
        raise ValueError("minimum_streamline_length must be finite and non-negative.")
    if minimum_streamline_length > maximum_streamline_length:
        raise ValueError(
            "minimum_streamline_length must not exceed maximum_streamline_length."
        )
    if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if isinstance(field, SpatialImage):
        if field.ndim != 4:
            raise ValueError("The tracking image must be four-dimensional.")
        tracking_field = ImageField(field)

        # Avoid get_fdata()'s cached float64 copy when deriving the mask.
        domain_image = Nifti1Image(
            np.any(np.asanyarray(field.dataobj) != 0, axis=-1).astype(np.uint8),
            field.affine if field.affine is not None else np.eye(4),
        )
        model_shape = field.shape
    elif isinstance(field, BaseField):
        tracking_field = field
        model_shape = (field.n_parameters,)
        if isinstance(field, ImageField):
            affine = np.linalg.inv(field.inverse_affine)
            domain_image = Nifti1Image(
                np.any(field.values != 0, axis=-1).astype(np.uint8), affine
            )
        else:
            domain_image = None
    else:
        raise TypeError("field must be a SpatialImage or a BaseField instance.")

    if algorithm is None:
        local_model = local.from_shape(model_shape, model=model)
        tracking_algorithm = Transport(local_model)
    else:
        if model is not None:
            raise ValueError("model cannot be combined with an explicit algorithm.")
        _validate_algorithm(algorithm)
        tracking_algorithm = algorithm
    if save_at < tracking_algorithm.step_size:
        raise ValueError(
            "save_at must be greater than or equal to algorithm.step_size."
        )
    if tracking_algorithm.local_model.n_parameters != tracking_field.n_parameters:
        raise ValueError(
            "Algorithm local model parameter count does not match the field: "
            f"{tracking_algorithm.local_model.n_parameters} != "
            f"{tracking_field.n_parameters}"
        )

    if isinstance(seeds, (int, np.integer)):
        if seeds < 0:
            raise ValueError(
                "seeds must be a non-negative integer or an (n_seeds, 8) array."
            )
        n_seeds = int(seeds)
    elif isinstance(seeds, np.ndarray):
        seeds = _seeds.validate_seed_array(seeds)
        n_seeds = len(seeds)
    else:
        raise TypeError(
            "seeds must be a non-negative integer or an (n_seeds, 8) array."
        )

    if domain is not None and not isinstance(domain, (SpatialImage, BaseDomain)):
        raise TypeError("domain must be a BaseDomain, SpatialImage, or None.")
    if n_seeds == 0:
        return Tractogram([], affine_to_rasmm=np.eye(4))

    if isinstance(domain, SpatialImage):
        tracking_domain = ImageDomain(domain)
    elif domain is not None:
        tracking_domain = domain
    elif domain_image is not None:
        tracking_domain = ImageDomain(domain_image)
    else:
        raise ValueError(
            "A domain is required when the field is not an image field and "
            "does not provide an image-derived nonzero domain."
        )

    if isinstance(seeds, (int, np.integer)):
        if runtime is None:
            runtime = OpenCLRuntime()
        seeds = boundary.seed(
            tracking_domain.boundary, n_seeds, rng=rng, runtime=runtime
        )
    if len(seeds) == 0:
        return Tractogram([], affine_to_rasmm=np.eye(4))
    if runtime is None:
        runtime = OpenCLRuntime()

    streamlines = []
    for start in range(0, len(seeds), batch_size):
        result = tracking.tractogram(
            tracking_field,
            seeds[start : start + batch_size],
            tracking_domain,
            tracking_algorithm,
            save_at=save_at,
            maximum_streamline_length=maximum_streamline_length,
            runtime=runtime,
            minimum_streamline_length=minimum_streamline_length,
        )
        streamlines.extend(result.streamlines)
    return Tractogram(streamlines, affine_to_rasmm=np.eye(4))
