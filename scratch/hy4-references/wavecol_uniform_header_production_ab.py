"""Compare the registered wave-uniform Hy4 prefill path against vector headers."""
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import gguf_q4_k_selected_wavecol_pairrows_uniform_f32
from wavecol_header_production_ab import main
from wavecol_uniform_header_ab import ARMS, ENGINE


if __name__ == '__main__':
    main(engine=ENGINE, arms=ARMS, registered_pair=gguf_q4_k_selected_wavecol_pairrows_uniform_f32)
