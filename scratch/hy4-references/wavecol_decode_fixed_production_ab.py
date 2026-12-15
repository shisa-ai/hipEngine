"""Compare registered six-block Hy4 decode with the dynamic scalar-header loop."""
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import (
    gguf_q4_k_selected_wavecol_uniform_fixed_gemv_f32_f32_out,
    gguf_q4_k_selected_wavecol_uniform_gemv_f32_f32_out,
)
from wavecol_decode_fixed_ab import ARMS, ENGINE
from wavecol_decode_header_production_ab import main


if __name__ == '__main__':
    main(engine=ENGINE, arms=ARMS, registered_uniform=gguf_q4_k_selected_wavecol_uniform_fixed_gemv_f32_f32_out,
         control_launch=gguf_q4_k_selected_wavecol_uniform_gemv_f32_f32_out)
