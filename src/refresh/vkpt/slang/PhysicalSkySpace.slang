/*
Copyright (C) 2019, NVIDIA CORPORATION. All rights reserved.

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License along
with this program; if not, write to the Free Software Foundation, Inc.,
51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
*/

// Renders the environment cube map of the maps in space: the stars, the sun and
// the planet.

import Q2Scene;
#include "../shader/constants.h"
#include "Q2SceneNames.h"
#include "Lib/Utils.h"
#include "PhysicalSkyBindings.h"

// Helper Structs

struct SunInfo {
    float3 direction;
    float3 color;
    float intensity;
};

struct PlanetInfo {
    float3  position;
	float outerRadius;
    float atmosphericRadius;
	float radiusRatio;
	float rotation;
	float atmosphereBrightness;
	float atmosphereAlpha;
	uint  albedoMap;
	uint  normalMap;
};

PlanetInfo default_planet()
{
	PlanetInfo planet;
	planet.position = float3(-1.0, 0.0, 0.0);
	planet.outerRadius = 0.4;
	planet.atmosphericRadius = 0.01;
	planet.radiusRatio = 0.945;
	planet.rotation = 0;
	planet.atmosphereBrightness = 0.2;
	planet.atmosphereAlpha = 0.2;
	planet.albedoMap = 0;
	planet.normalMap = 0;
	return planet;
}

//

bool intersectSphere(in float3 org, in float3 dir, in float dist2org2, in float r2, out float2 result) {

    result = float2(0.0);

    float b = 2.0 * dot(org, dir);
	if (b>0) {
	    return false;
	}

	float c = dist2org2 - r2;
	float fDet = b*b - 4.0*c;
	if (fDet<0.0) {
		return false;
	}

	float fDetSqrt = sqrt(fDet);
	float fNear = 0.5 * (-b - fDetSqrt);
	float fFar = 0.5 * (-b + fDetSqrt);

	result = float2(fNear, fFar);
    return true;
}

float scaled_depth(const float fCos, const float fScaleDepth) {
	float x = 1.0 - fCos;
    // TODO: only valid for an atmospheric radius 2.5% larger than the surface radius.
    // A lookup table can be computed offline for several ratios and sampled here.
	return fScaleDepth * exp(-0.00287 + x*(0.459 + x*(3.83 + x*(-6.80 + x*3.25))));
}

float MiePhase(const float fCos, const float g) {
	const float f = 3.0 / 2.0;
	const float g2 = g * g;
	return f * ((1.0 - g2) / (2.0 + g2)) * (1.0 + fCos*fCos) / pow(1.0 + g2 - 2.0 * g * fCos, f);
}

float RayleighPhase(const float fCos) {
	return (3.0 / 2.0) * (1.0 / 2.0) * (1.0 + fCos*fCos); // "g = 0" for Rayleigh scatering
}


float3 phaseColor(const float fCos, const float3 RayleighColor, const float3 MieColor) {
	const float g = -0.990; // in ]-1, 1[ TODO: Set through ConstantBuffer
	const float fMiePhase = MiePhase(fCos, g);
    // not using a phase function for the Rayleigh color.
	return RayleighColor + MieColor * fMiePhase;
}

float3 planetSurfaceColor(SunInfo sun, PlanetInfo planet, float3 v, float3 n) {

	float rotation = 0;
	float2 uv = float2((atan2(n.y, -n.x) * (1.0 / M_PI) + float(n.y < 0)) + rotation , acos(n.z)* (1.0 / M_PI));

	// read textures
	float4 tex = float4(1.0, 0.0, 1.0, 0.0);
	if (planet.albedoMap>0) {
		tex = global_textureLod(planet.albedoMap, uv, 0);
	}
	float3 albedo = 0.1 * tex.rgb;
	float3 city_lights = 0.09 * float3(0.98, 0.85, 0.5) * tex.a;
	
	if (planet.normalMap>0) {
		tex = global_textureLod(planet.normalMap, uv, 0);
	}
	float3 bump = tex.rgb;

	float oceanAlpha = tex.a;

	float ndotl = dot(n, sun.direction);

	// tangent space

	float3 up = float3(0.0, 1.0, 0.0);
	float3 right = normalize(cross(up, n));
	bump.xy *= 0.75 * min(1.0, ndotl+0.2);
	float3 normal = (right*bump.x + up*bump.y + bump.z*n);

	// ocean
	float3 oceanAlbedo = 0.001 * float3(0.0, 0.01, 0.3);
	albedo = lerp(albedo, oceanAlbedo, oceanAlpha);
	normal = lerp(normal, n, oceanAlpha);

	// lighting

	float3 ggx = float3(0);
	if (oceanAlpha > 0) {
		float3 F;
	    ggx = GGX_times_NdotL(v, sun.direction, normal, 0.4, float3(0.02), 0, 1.0, F);
	}

	float3 diff = (max(0, dot(normal, sun.direction) + 0.3*ndotl) * sun.color * sun.intensity  ) * albedo;
	float3 spec = oceanAlpha * ggx * sun.color;
	float3 emit = (1.0-smoothstep(-0.3, 0.1, ndotl)) * city_lights;
    
	float3 surfColor = diff + spec + emit;

	return float3(surfColor);
}

float4 integratePlanet(SunInfo sun, PlanetInfo planet, float3 dirView) {

    const float3 v3CameraPos = -planet.position;                   // The camera's current position (with planet at the center)
    const float3 v3LightPos = sun.direction;                       // The direction vector to the light source
    const float3 v3InvWavelength = float3(5.6020, 9.4733, 19.6438);  // [1/.650 1/.570 1/.475].^4
    const float fCameraHeight2 = dot(v3CameraPos, v3CameraPos);	  // fCameraHeight^2
    const float fCameraHeight = sqrt(fCameraHeight2);			  // The camera's current height
    const float fOuterRadius = planet.outerRadius;	              // The outer (atmosphere) radius
    const float fOuterRadius2 = fOuterRadius * fOuterRadius;	  // fOuterRadius^2
    const float fInnerRadius = fOuterRadius * planet.radiusRatio; // The inner (planetary) radius
    const float fInnerRadius2 = fInnerRadius * fInnerRadius;	  // fInnerRadius^2
    const float fKr = 0.0025;									  // Rayleigh scattering constant
	const float fKm = 0.001;									  // Mie scattering constant
	const float fESun = 20.0;
    const float3 fKrESun = float3(fKr * fESun);					  // Kr * ESun
    const float3 fKmESun = float3(fKm * fESun);				      // Km * ESun
    const float PIx4 = M_PI * 4.0;
	const float fKr4PI = fKr * PIx4;							  // Kr * 4 * PI
	const float fKm4PI = fKm * PIx4;							  // Km * 4 * PI
    const float fScale = 1.0 / (fOuterRadius - fInnerRadius);
    const float fScaleDepth = 0.25;                               // The scale depth (i.e. the altitude at which the atmosphere's average density is found)
    const float fScaleOverScaleDepth = fScale / fScaleDepth;

	// Calculate v3Pos, the far point on the backside of the atmosphere
    const float3 v3Ray = dirView;

    float2 fPlanetNearFar; 
    float2 fAtmosphereNearFar;

    bool bPlanetIntersection = intersectSphere(v3CameraPos, v3Ray, fCameraHeight2, fInnerRadius2, fPlanetNearFar);
    bool bAtmosphereIntersection = intersectSphere(v3CameraPos, v3Ray, fCameraHeight2, fOuterRadius2, fAtmosphereNearFar);

    if (bPlanetIntersection) {

	    const float fFar = fPlanetNearFar.x;
		const float fNear = fAtmosphereNearFar.x;
		const float3 v3Pos = v3CameraPos + v3Ray * fFar;

		const float3 n = normalize(v3Pos);
		float3 surfaceColor = planetSurfaceColor(sun, planet, dirView, n);

        if (planet.radiusRatio < 1.0) {

            // Calculate the ray's starting position, then calculate its scattering offset
            const float3 v3Start = v3CameraPos + v3Ray * fNear;
            const float fDepth = exp((fInnerRadius - fOuterRadius) / fScaleDepth);
            const float fCameraAngle = dot(-v3Ray, v3Pos) / length(v3Pos);
            const float fLightAngle = dot(v3LightPos, v3Pos) / length(v3Pos);
            const float fCameraScale = scaled_depth(fCameraAngle, fScaleDepth);
            const float fLightScale = scaled_depth(fLightAngle, fScaleDepth);
            const float fCameraOffset = fDepth * fCameraScale;
            const float fTemp = (fLightScale + fCameraScale);

            // Initialize the scattering loop variables
            const uint nSamples = 2;
            const float fSampleDepth = fFar - fNear;
            const float fSampleLength = fSampleDepth / float(nSamples);
            const float fScaledLength = fSampleLength * fScale;
            const float3 v3SampleRay = v3Ray * fSampleLength;
            float3 v3SamplePoint = v3Start + v3SampleRay * 0.5;

            // Now loop through the sample rays
            float3 v3FrontColor = float3(0.0, 0.0, 0.0);
            float3 v3Attenuate;
            for (uint i = 0; i != nSamples; ++i) {
                const float fHeight = length(v3SamplePoint);
                const float fDepth = exp(fScaleOverScaleDepth * (fInnerRadius - fHeight));
                const float fScatter = fDepth * fTemp - fCameraOffset;
                v3Attenuate = exp(-fScatter * (v3InvWavelength * fKr4PI + fKm4PI));
                v3FrontColor += v3Attenuate * (fDepth * fScaledLength);
                v3SamplePoint += v3SampleRay;
            }

            const float3 rayleighColor = v3FrontColor * (v3InvWavelength * fKrESun + fKmESun);
            // Calculate the attenuation factor for the ground
            float4 color = float4(rayleighColor + 0.25 * v3Attenuate, 1.0);
            color.rgb *= planet.atmosphereBrightness * sun.color;

            float atmosphericAlpha = 1.0 - exp((fNear - fFar) * planet.atmosphereAlpha);

            color.rgb = lerp(surfaceColor.rgb, color.rgb, atmosphericAlpha);

			return color;
        } else {
		    return float4(surfaceColor, 1.0);
        }
    } else if (bAtmosphereIntersection) {

		// Calculate the closest intersection of the ray with the outer atmosphere (which is the near point of the ray passing through the atmosphere)

		// Calculate the ray's starting position, then calculate its scattering offset
		const float3 v3Start = v3CameraPos + v3Ray * fAtmosphereNearFar.x;
		const float fStartAngle = dot(v3Ray, v3Start) / fOuterRadius;
		const float fStartDepth = exp(-1.0 / fScaleDepth);
		const float fStartOffset = fStartDepth * scaled_depth(fStartAngle, fScaleDepth);

		// Initialize the scattering loop variables
		const uint  nSamples = 2;
		const float fSampleDepth = fAtmosphereNearFar.y - fAtmosphereNearFar.x;
		const float fSampleLength = fSampleDepth / float(nSamples);
		const float fScaledLength = fSampleLength * fScale;
		const float3 v3SampleRay = v3Ray * fSampleLength;
		float3 v3SamplePoint = v3Start + v3SampleRay * 0.5;

		// Now loop through the sample rays
		float3 v3FrontColor = float3(0.0, 0.0, 0.0);
		for (uint i = 0; i != nSamples; ++i) {
			const float fHeight = length(v3SamplePoint);
			const float fDepth = exp(fScaleOverScaleDepth * (fInnerRadius - fHeight));
			const float fLightAngle = dot(v3LightPos, v3SamplePoint) / fHeight;
			const float fCameraAngle = dot(v3Ray, v3SamplePoint) / fHeight;
			const float fScatter = (fStartOffset + fDepth * (scaled_depth(fLightAngle, fScaleDepth) - scaled_depth(fCameraAngle, fScaleDepth)));
			const float3 v3Attenuate = exp(-fScatter * (v3InvWavelength * fKr4PI + fKm4PI));
			v3FrontColor += v3Attenuate * (fDepth * fScaledLength);
			v3SamplePoint += v3SampleRay;
		}

		// Finally, scale the Mie and Rayleigh colors and set up the varying variables for the pixel shader
		const float3 rayleighColor = v3FrontColor * (v3InvWavelength * fKrESun);
		const float3 mieColor = v3FrontColor * fKmESun;

		const float fCos = dot(-v3Ray, sun.direction);
		float3 color = phaseColor(fCos, rayleighColor, mieColor);
		color.rgb *= planet.atmosphereBrightness * sun.color;

		float atmosphericAlpha = 1.0 - exp((fAtmosphereNearFar.x - fAtmosphereNearFar.y) * planet.atmosphereAlpha);

		return float4(color, atmosphericAlpha);
	}
	return float4(0.0, 0.0, 0.0, 0.0);
}


[shader("compute")]
[numthreads(16, 16, 1)]
void physicalSkySpace(uint3 dispatchID : SV_DispatchThreadID) {
 
    const int res = 1024;
    const int hres = res / 2;

    float4 out_color = float4(0,0,0,1);

    int3 ipos = int3(dispatchID);

    if(any(ipos >= int3(res, res, 6)))
        return;
    
    float3 fpos = float3(ipos.x-hres+0.5, ipos.y-hres+0.5, ipos.z);

    float3 eyeVec;
         if (ipos.z==0) { eyeVec = float3(  hres,  fpos.y, -fpos.x); out_color = float4(1.0, 0.0, 0.0, 1); }
    else if (ipos.z==1) { eyeVec = float3( -hres,  fpos.y,  fpos.x); out_color = float4(0.2, 0.0, 0.0, 1); }
    else if (ipos.z==2) { eyeVec = float3( fpos.x,  -hres,  fpos.y); out_color = float4(0.0, 1.0, 0.0, 1); }
    else if (ipos.z==3) { eyeVec = float3( fpos.x,   hres, -fpos.y); out_color = float4(0.0, 0.2, 0.0, 1); }
    else if (ipos.z==4) { eyeVec = float3( fpos.x, fpos.y,    hres); out_color = float4(0.0, 0.0, 1.0, 1); }
    else if (ipos.z==5) { eyeVec = float3(-fpos.x, fpos.y,   -hres); out_color = float4(0.0, 0.0, 0.2, 1); }

    eyeVec = normalize(eyeVec);
    eyeVec = float3(eyeVec.x, eyeVec.z, -eyeVec.y);

    SunInfo sun;
    sun.direction   = normalize(global_ubo.sun_direction_envmap);
    sun.color       = global_ubo.sun_color;
    sun.intensity   = 1.0;

	bool is_direct_sunlight = true;

	float3 radiance = float3(0);

	// compute background

	float3 skybox = q2_sample_envmap(eyeVec.xzy).rgb;

	radiance = 0.1 * pow(skybox, float3(2.2));

	// sun disk
	float3 sun_direct_radiance = global_ubo.sun_color;
    sun_direct_radiance *= pow(clamp((dot(eyeVec, sun.direction) - global_ubo.sun_cos_half_angle) * 1000 + 0.5, 0, 1), 10) / global_ubo.sun_solid_angle;

	radiance += sun_direct_radiance;

	// planet
	PlanetInfo planet = default_planet();
	planet.albedoMap = global_ubo.planet_albedo_map;
	planet.normalMap = global_ubo.planet_normal_map;
	
	float4 planet_color = integratePlanet(sun, planet, eyeVec);
	radiance = lerp(radiance, planet_color.rgb, planet_color.a);

	// export sun radiance

    if(luminance(sun_direct_radiance) > 0) {
        float pixel_solid_angle = 1.0 / float(hres * hres);
        float2 frac_pos = fpos.xy / hres;
        pixel_solid_angle /= sqrt((1 + frac_pos.x * frac_pos.x) * (1 + frac_pos.y * frac_pos.y));

        InterlockedAdd(gSunColor[SUN_COLOR_ACCUM_SUN + 0], int(radiance.r * pixel_solid_angle * SUN_COLOR_ACCUMULATOR_FIXED_POINT_SCALE));
        InterlockedAdd(gSunColor[SUN_COLOR_ACCUM_SUN + 1], int(radiance.g * pixel_solid_angle * SUN_COLOR_ACCUMULATOR_FIXED_POINT_SCALE));
        InterlockedAdd(gSunColor[SUN_COLOR_ACCUM_SUN + 2], int(radiance.b * pixel_solid_angle * SUN_COLOR_ACCUMULATOR_FIXED_POINT_SCALE));

        is_direct_sunlight = true;
    }
	
	out_color = float4(radiance, 1);

    if(!is_direct_sunlight && (ipos.x & 31) == 15 && (ipos.y & 31) == 15)
    {
        InterlockedAdd(gSunColor[SUN_COLOR_ACCUM_SKY + 0], int(out_color.r * SKY_COLOR_ACCUMULATOR_FIXED_POINT_SCALE));
        InterlockedAdd(gSunColor[SUN_COLOR_ACCUM_SKY + 1], int(out_color.g * SKY_COLOR_ACCUMULATOR_FIXED_POINT_SCALE));
        InterlockedAdd(gSunColor[SUN_COLOR_ACCUM_SKY + 2], int(out_color.b * SKY_COLOR_ACCUMULATOR_FIXED_POINT_SCALE));
        InterlockedAdd(gSunColor[SUN_COLOR_ACCUM_SKY + 3], 1);
    }    

    gPhysicalSkyOut.Store(ipos, out_color);
}
