/*
Copyright (C) 2021, NVIDIA CORPORATION. All rights reserved.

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

import Q2Scene;
#include "Q2SceneNames.h"

[shader("compute")]
[numthreads(16, 16, 1)]
void bloomDownscale(uint3 dispatchID : SV_DispatchThreadID)
{
    int2 ipos = int2(dispatchID.xy);

    float4 result = float4(0);
    int count = 0;

    for (int yy = 0; yy < 4; yy++)
    {
        for (int xx = 0; xx < 4; xx++)
        {
            int2 input_pos = ipos * 4 + int2(xx, yy);

            if (input_pos.x < global_ubo.taa_output_width && input_pos.y < global_ubo.taa_output_height)
            {
                result += TEX_TAA_OUTPUT.Load(int3(input_pos, 0));
                count += 1;
            }
        }
    }

    if (count > 0)
    {
        result /= float(count);
    }

    IMG_BLOOM_VBLUR.Store(ipos, result);
}
