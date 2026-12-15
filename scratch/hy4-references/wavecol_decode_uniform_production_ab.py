"""Compare the registered Hy4 scalar decode route with aligned vector loads."""
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import (
    gguf_q4_k_selected_wavecol_uniform_gemv_f32_f32_out,
)
from wavecol_decode_header_production_ab import main
from wavecol_decode_uniform_ab import ARMS, ENGINE


if __name__ == '__main__':
    main(engine=ENGINE, arms=ARMS, registered_uniform=gguf_q4_k_selected_wavecol_uniform_gemv_f32_f32_out)
