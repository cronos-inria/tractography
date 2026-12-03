#ifndef __SYMMETRIC_REAL_SPHERICAL_HARMONICS__
#define __SYMMETRIC_REAL_SPHERICAL_HARMONICS__

#include "utils/core.cl"
#include "utils/spharm.cl"

#define SOFTPLUS_SCALE 100.0f

/**
 * NEAREST NEIGHBOR SYMMETRIC REAL SPHERICAL HARMONICS
 * This local model represents a symmetric fiber orientation distribution as linear combination of
 * real spherical harmonics. It is the model used by MRtrix3, see [1]. The interpolation is
 * piecewise constant, that is nearest-neighbor.
 *
 * [1] https://mrtrix.readthedocs.io/en/latest/concepts/spherical_harmonics.html.
 *
**/

/**
 * EVALUATE_INTERPOLATED_MODEL
 * Evaluates an interpolated spherical harmonics model that no longer depends on
 * location.
**/
model_value_t evaluate_interpolated_model(const float *interpolated_model, uint model_shape, float4 orientation) {
    
    float ylm[45];
	float ylm_dt[45];
	float ylm_dp[45]; 

	// Pre-compute the spherical harmonics at the point of interest.
	float2 angles = cart2sph(orientation);
	evaluate_sh_dphi_over_sin_theta(angles.x, angles.y, ylm, ylm_dp, ylm_dt);

	model_value_t evaluated_model = (model_value_t) {0.0f, 0.0f, 0.0f};
    
	// Evaluate the FOD and its derivatives.
    for (uint i = 0; i < model_shape; i++) {
        const float c = interpolated_model[i];
        evaluated_model.value += c * ylm[i];
        evaluated_model.dtheta += c * ylm_dt[i];
        evaluated_model.dphi += c * ylm_dp[i];
    }

	// Apply the smooth positive softplus transform to the FOD.
    const float d = dsoftplus(evaluated_model.value, SOFTPLUS_SCALE);
	evaluated_model.value = softplus(evaluated_model.value, SOFTPLUS_SCALE);
    evaluated_model.dtheta = evaluated_model.dtheta * d;
    evaluated_model.dphi = evaluated_model.dphi * d;

	return evaluated_model;
}


#endif