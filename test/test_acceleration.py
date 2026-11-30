import numpy as np
import pytest

from tractography.acceleration import BVH, TetrahedronBVH, TriangleBVH


def _leaf_primitives(bvh: BVH) -> list[int]:
    primitive_ids = []
    for left, right, first, count in bvh.nodes:
        if count:
            assert left == -1
            assert right == -1
            primitive_ids.extend(bvh.ordered_primitives[first : first + count].tolist())
        else:
            assert left >= 0
            assert right >= 0
    return primitive_ids


def test_bvh_tree_partitions_primitives_and_encloses_children():
    bounds_min = np.array(
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]],
        dtype=np.float64,
    )
    bounds_max = bounds_min + 0.5

    bvh = BVH(bounds_min, bounds_max)

    assert bvh.n_nodes == 3
    assert bvh.nodes.dtype == np.int32
    assert bvh.ordered_primitives.dtype == np.uint32
    assert sorted(_leaf_primitives(bvh)) == list(range(len(bounds_min)))
    np.testing.assert_array_equal(bvh.bounds_min[0, :3], bounds_min.min(axis=0))
    np.testing.assert_array_equal(bvh.bounds_max[0, :3], bounds_max.max(axis=0))

    for node_id, (left, right, _, count) in enumerate(bvh.nodes):
        if count == 0:
            for child in (left, right):
                assert np.all(bvh.bounds_min[node_id, :3] <= bvh.bounds_min[child, :3])
                assert np.all(bvh.bounds_max[node_id, :3] >= bvh.bounds_max[child, :3])


def test_bvh_keeps_small_primitive_set_in_one_leaf():
    bvh = BVH(np.zeros((4, 3)), np.ones((4, 3)))

    assert bvh.n_nodes == 1
    assert bvh.nodes[0, 3] == 4
    assert sorted(_leaf_primitives(bvh)) == [0, 1, 2, 3]


def test_bvh_validates_bounds_and_leaf_size():
    with pytest.raises(ValueError, match="at least one"):
        BVH(np.empty((0, 3)), np.empty((0, 3)))
    with pytest.raises(ValueError, match="same shape"):
        BVH(np.zeros((1, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="finite"):
        BVH(np.array([[np.nan, 0, 0]]), np.ones((1, 3)))
    with pytest.raises(ValueError, match="minimum must be"):
        BVH(np.ones((1, 3)), np.zeros((1, 3)))
    with pytest.raises(ValueError, match="positive integer"):
        BVH(np.zeros((1, 3)), np.ones((1, 3)), leaf_size=0)


def test_triangle_bvh_builds_bounds_and_supplies_opencl_source():
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 2]], dtype=np.float64
    )
    triangles = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int32)

    bvh = TriangleBVH(vertices, triangles)

    assert '#include "acceleration/triangle_bvh.cl"' in bvh.get_source()
    assert bvh.n_nodes == 1
    np.testing.assert_array_equal(bvh.bounds_min[0, :3], [0, 0, 0])
    np.testing.assert_array_equal(bvh.bounds_max[0, :3], [1, 1, 2])
    assert sorted(_leaf_primitives(bvh)) == [0, 1]


def test_triangle_bvh_validates_triangle_indices():
    with pytest.raises(ValueError, match="at least one triangle"):
        TriangleBVH(np.zeros((3, 3)), np.empty((0, 3), dtype=np.int32))
    with pytest.raises(TypeError, match="integer"):
        TriangleBVH(np.zeros((3, 3)), np.array([[0.0, 1.0, 2.0]]))
    with pytest.raises(ValueError, match="out-of-range"):
        TriangleBVH(np.zeros((3, 3)), np.array([[0, 1, 3]], dtype=np.int32))


def test_tetrahedron_bvh_builds_bounds_and_supplies_opencl_source():
    bounds_min = np.array(
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]],
        dtype=np.float64,
    )
    bounds_max = bounds_min + 0.5

    bvh = TetrahedronBVH(bounds_min, bounds_max)

    assert '#include "acceleration/tetrahedron_bvh.cl"' in bvh.get_source()
    assert bvh.n_nodes == 3
    np.testing.assert_array_equal(bvh.bounds_min[0, :3], bounds_min.min(axis=0))
    np.testing.assert_array_equal(bvh.bounds_max[0, :3], bounds_max.max(axis=0))
    assert sorted(_leaf_primitives(bvh)) == list(range(len(bounds_min)))
