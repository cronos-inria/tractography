#ifndef __UTILS_CORE__
#define __UTILS_CORE__

#define PI 3.14159265359f

/**
 * MODEL_VALUE_T
 * A struct to hold the value of a local model (DTI, Spherical Harmonics, etc.) and its
 * derivatives with respect to theta and phi.
 *
 * IMPORTANT: The derivative with respect to phi must be pre-divided by sin(theta).
**/
typedef struct {
    float value;
    float dtheta;
    float dphi;
} model_value_t;

// ATOMIC_ADD_GLOBAL_FLOAT
// Adds two values and atomically store the result in the
// first value. This is needed because OpenCL does
// not natively provide atomic operations on floats.
//
// left: The left operand. The result will be store here.
// right: The right operand.
//
inline void atomic_add_global_float(__global float *left, float right)
{
	// A union is used to safely convert the float's bit pattern 
    // to an unsigned int for use with atomic_cmpxchg.
    union {
        unsigned int iv;
        float fv;
    } old, newval;

    do {
		// Read the current value from global memory and compute
		// the desired new value.
        old.fv = *left;
        newval.fv = old.fv + right;

		// Attempt to write the new value IF the address still holds the old value.
        // If the return value is not equal to old.iv, it means another work-item 
        // changed the value.
    } while (atomic_cmpxchg((__global volatile unsigned int *)left, old.iv, newval.iv) != old.iv);
}

float4 exps2(float4 p, float4 x, float t) {
    float n = length(x);
    if (n <= 0.0f)
        return p;

	float c;
    float s = sincos(t * n, &c);
    return c * p + x * (s / n);
}

float softplus(float x, float k) {
    const float scaled_x = k * x;
    return fmax(x, 0.0f) + log1p(exp(-fabs(scaled_x))) / k;
}


float dsoftplus(float x, float k) {
    const float scaled_x = k * x;
    if (scaled_x >= 0.0f) {
        return 1.0f / (1.0f + exp(-scaled_x));
    }
    const float exp_x = exp(scaled_x);
    return exp_x / (1.0f + exp_x);
}

inline float modulus(float a, float b) {
	return a - b * floor(a / b);
}

inline void wrap(float* azimuth, float* colatitude) {
	*colatitude = modulus(*colatitude, 2.0f * PI);
	if (*colatitude >= PI) {
		*colatitude = PI - modulus(*colatitude, PI);
		*azimuth = *azimuth + PI;
	}
	*azimuth = modulus(*azimuth, 2.0f * PI);
}

inline float4 sph2cart(float azimuth, float colatitude) {
	float sc, sa, ca, cc;
	sc = sincos(colatitude, &cc);
	sa = sincos(azimuth, &ca);
	return (float4) (sc * ca, sc * sa, cc, 0);
}

inline float2 cart2sph(float4 cart) {
    float radius = length(cart.xyz);
    if (radius <= 0.0f) {
        return (float2) (0.0f, 0.0f);
    }
    float azimuth = atan2(cart.y, cart.x);
    if (azimuth < 0.0f) {
        azimuth += 2.0f * PI;
    }
    float colatitude = acos(clamp(cart.z / radius, -1.0f, 1.0f));
    return (float2) (azimuth, colatitude);
}

// Applies the affine transport to a point in homogeneous coordinates.
inline float4 apply_affine(const float4 affine[4], float4 point) {
	float4 new_point;
    for (size_t i = 0; i < 4; i++) {
        new_point[i] = dot(affine[i], point);
    }
	return new_point;
}

inline uint3 to_index(float3 voxel) {
	return (uint3) {round(voxel.x), round(voxel.y), round(voxel.z)};
}

inline uint MWC64X(uint2 *state)
{
    enum {A=4294883355U};
    uint x=(*state).x, c=(*state).y;  // Unpack the state
    uint res=x^c;                     // Calculate the result
    uint hi=mul_hi(x,A);              // Step the RNG
    x=x*A+c;
    c=hi+(x<c);
    *state=(uint2)(x,c);              // Pack the state back up
    return res;                       // Return the next result
}

inline ulong randu64(uint2 *state)
{
    return ((ulong)MWC64X(state) << 32) | (ulong)MWC64X(state);
}

// Mix a host-provided seed and work-item ID into a per-work-item MWC64X state.
inline uint rng_mix32(uint value)
{
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    value ^= value >> 16;
    return value;
}

inline uint2 rng_init(uint seed, uint stream_id)
{
    const uint x = max(rng_mix32(seed ^ (stream_id + 0x9e3779b9U)), 1U);
    const uint c = rng_mix32(seed + stream_id * 0x85ebca6bU) % 4294883355U;
    return (uint2)(x, c);
}

// Returns a float in the range [0, 1) with uniform distribution.
//
inline float randu(uint2 *state) {
	return (MWC64X(state) >> 8) * 0x1p-24f;
}

inline float randexp(uint2 *state) {
    return -log(max(randu(state), 0x1p-24f));
}

// Returns an integer in the range [0, max - 1] with uniform distribution.
//
inline uint randi(uint2 *state, uint max) {
	return (uint) (randu(state) * max);
}

inline float randn(uint2 *state) {
	float n = randu(state);
	while (n <= 0.0f)
		n = randu(state);
	return sqrt(-2.0f * log(n)) * cos(2 * PI * randu(state));
}

#endif
