"""Compare the registered shared header base against per-block lane reads."""
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import (
    gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_f32,
    gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_hoist_f32,
)
from wavecol_header_production_ab import main
from wavecol_pair_hoist_ab import ARMS, ENGINE


if __name__ == '__main__':
    main(engine=ENGINE, arms=ARMS, registered_pair=gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_hoist_f32,
         control_pair=gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_f32)
