"""Check the value-only Hy4 attention route on fixed teacher continuations."""
from unittest.mock import patch

import rocblas_mla_quality as harness
from rocblas_mla_value_ab import ENGINE
from rocblas_mla_value_screen import candidate


if __name__ == '__main__':
    with patch.object(harness, 'ENGINE', ENGINE), patch.object(harness, 'candidate', candidate):
        harness.main()
