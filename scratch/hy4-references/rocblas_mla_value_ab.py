"""Compare value-only rocBLAS and host attention through public Hy4 generation."""
from unittest.mock import patch

import rocblas_mla_ab as harness
from rocblas_mla_value_screen import candidate

ENGINE = 'hy4-rocblas-mla-value-ab'


if __name__ == '__main__':
    with patch.object(harness, 'ENGINE', ENGINE), patch.object(harness, 'candidate', candidate):
        harness.main()
