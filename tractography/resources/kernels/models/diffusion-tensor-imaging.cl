#ifndef __DIFFUSION_TENSOR_IMAGING__
#define __DIFFUSION_TENSOR_IMAGING__

#include "utils/core.cl"

/**
 * NEAREST NEIGHBOR DIFFUSION TENSOR IMAGING
 * This local model represents a symmetric fiber orientation distribution as a 3x3 tensor,
 * the original DWI model
 *
 *      f(u) = u^t Du.
 *
 * The interpolation is piecewise constant, that is nearest-neighbor.
 *
**/

/**
 * EVALUATE_INTERPOLATED_MODEL
 * Evaluates an interpolated spherical harmonics model that no longer depends on
 * location.
**/
model_value_t evaluate_interpolated_model(const float *interpolated_model, uint model_shape, float4 orientation) {
   
    // Reconstruct the diffusion tensor.
    float4 tensor[4] = {0}; 
    tensor[0][0] = interpolated_model[0];
    tensor[1][1] = interpolated_model[1];
    tensor[2][2] = interpolated_model[2];
    tensor[0][1] = interpolated_model[3];
    tensor[1][0] = tensor[0][1];
    tensor[0][2] = interpolated_model[4];
    tensor[2][0] = tensor[0][2];
    tensor[1][2] = interpolated_model[5];
    tensor[2][1] = tensor[1][2];

    // Evaluate the DTI model.
    float4 tensor_dot_u = {0.0f, 0.0f, 0.0f, 0.0f};
    tensor_dot_u.x = dot(tensor[0], orientation);
    tensor_dot_u.y = dot(tensor[1], orientation);
    tensor_dot_u.z = dot(tensor[2], orientation);

    float u_dot_tensor_dot_u = dot(orientation, tensor_dot_u);

    float2 angles = cart2sph(orientation);
	float phi = angles.x;
	float theta = angles.y;

	float st, ct, sp, cp;
	st = sincos(theta, &ct);
	sp = sincos(phi, &cp);

    // IMPORTANT: The u_phi is pre-divided by sin(theta). See the comment in the
    // definition of model_value_t for details.
    float4 u_phi = {-sp, cp, 0.0f, 0.0f};
    float4 u_theta = {ct * cp, ct * sp, -st, 0.0f};

    model_value_t evaluated_model = (model_value_t) {0.0f, 0.0f, 0.0f};
    evaluated_model.value = u_dot_tensor_dot_u;
    evaluated_model.dphi = 2.0f * dot(tensor_dot_u, u_phi);
    evaluated_model.dtheta = 2.0f * dot(tensor_dot_u, u_theta);

	return evaluated_model;
}

#endif