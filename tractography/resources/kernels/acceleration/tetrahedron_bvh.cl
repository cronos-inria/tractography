#ifndef __ACCELERATION_TETRAHEDRON_BVH__
#define __ACCELERATION_TETRAHEDRON_BVH__

// Tree data for point queries against tetrahedron bounds. This uses a
// separate type from the boundary triangle BVH included by every domain.
typedef struct {
    __global const float4* bounds_min;
    __global const float4* bounds_max;
    __global const int4* nodes;
    __global const uint* ordered_tetrahedra;
    uint n_nodes;
} TetrahedronBVH;

#define TETRAHEDRON_BVH_ARGS \
    __global const float4* domain_tetrahedron_bvh_bounds_min, \
    __global const float4* domain_tetrahedron_bvh_bounds_max, \
    __global const int4* domain_tetrahedron_bvh_nodes, \
    __global const uint* domain_tetrahedron_bvh_ordered, \
    uint domain_n_tetrahedron_bvh_nodes

#define TETRAHEDRON_BVH_BUILD(name) \
    TetrahedronBVH name = { \
        domain_tetrahedron_bvh_bounds_min, \
        domain_tetrahedron_bvh_bounds_max, \
        domain_tetrahedron_bvh_nodes, \
        domain_tetrahedron_bvh_ordered, \
        domain_n_tetrahedron_bvh_nodes \
    };

inline bool tetrahedron_bvh_contains_point(
    TetrahedronBVH bvh,
    uint node_id,
    float3 pos,
    float tolerance)
{
    const float3 minimum = bvh.bounds_min[node_id].xyz - tolerance;
    const float3 maximum = bvh.bounds_max[node_id].xyz + tolerance;
    return all(pos >= minimum) && all(pos <= maximum);
}

#endif