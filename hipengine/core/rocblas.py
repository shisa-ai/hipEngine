"""Lazy ctypes wrappers for the small rocBLAS surface hipEngine uses.

The module is intentionally torch-free and does not load ``librocblas`` at import
time. Callers opt in to these helpers for diagnostic/prototype bulk GEMM paths.
"""

from __future__ import annotations

import ctypes

from hipengine.core.hip import capture_stream as _capture_stream
from dataclasses import dataclass

ROCBLAS_SUCCESS = 0
ROCBLAS_OPERATION_NONE = 111
ROCBLAS_OPERATION_TRANSPOSE = 112
ROCBLAS_DATATYPE_F16_R = 150
ROCBLAS_DATATYPE_F32_R = 151
ROCBLAS_GEMM_ALGO_STANDARD = 0
ROCBLAS_GEMM_ALGO_SOLUTION_INDEX = 1
DEFAULT_ROCBLAS_LIBRARY = "librocblas.so"


class RocblasError(RuntimeError):
    """Raised when a rocBLAS API call returns a non-success status."""

    def __init__(self, code: int, message: str = "rocBLAS call failed") -> None:
        self.code = int(code)
        super().__init__(f"rocBLAS error {self.code}: {message}")


@dataclass
class Rocblas:
    library: ctypes.CDLL
    handle: int

    @classmethod
    def load(cls, path: str = DEFAULT_ROCBLAS_LIBRARY) -> "Rocblas":
        library = ctypes.CDLL(path)
        _configure(library)
        handle = ctypes.c_void_p()
        _check(library.rocblas_create_handle(ctypes.byref(handle)), "rocblas_create_handle")
        return cls(library=library, handle=0 if handle.value is None else int(handle.value))

    def close(self) -> None:
        if self.handle:
            _check(self.library.rocblas_destroy_handle(ctypes.c_void_p(self.handle)), "rocblas_destroy_handle")
            self.handle = 0
        self._solution_cache = {}
        self._tuning_identity = False

    def version_string(self) -> str:
        """Return the loaded rocBLAS build identity."""

        size = ctypes.c_size_t()
        _check(
            self.library.rocblas_get_version_string_size(ctypes.byref(size)),
            "rocblas_get_version_string_size",
        )
        if size.value <= 1:
            raise RocblasError(-1, "rocBLAS returned an empty version string")
        buffer = ctypes.create_string_buffer(size.value)
        _check(
            self.library.rocblas_get_version_string(buffer, size),
            "rocblas_get_version_string",
        )
        return buffer.value.decode("utf-8")

    def tuning_identity(self) -> tuple[str, int, str] | None:
        """Return ``(gfx_arch, compute_units, rocblas_version)`` or ``None``.

        The identity is cached for the lifetime of this handle.  Callers that
        cannot resolve a device or version get ``None`` and keep the standard
        rocBLAS dispatch; a table lookup never performs host timing.
        """

        cached = getattr(self, "_tuning_identity", False)
        if cached is not False:
            return cached  # type: ignore[return-value]
        identity: tuple[str, int, str] | None = None
        try:
            from hipengine.core.hip import get_hip_runtime
            from hipengine.core.hipblaslt_tuning import default_host_identity

            host = default_host_identity(get_hip_runtime().current_device())
            if host is not None:
                identity = (host[0], host[1], self.version_string())
        except Exception:
            identity = None
        self._tuning_identity = identity
        return identity

    def set_stream(self, stream: int) -> None:
        _check(
            self.library.rocblas_set_stream(ctypes.c_void_p(self.handle), ctypes.c_void_p(stream)),
            "rocblas_set_stream",
        )

    def set_workspace(self, workspace_ptr: int, workspace_nbytes: int) -> None:
        """Use caller-owned workspace and release rocBLAS-managed residency.

        A null, zero-sized workspace is valid for GEMM algorithms that require
        no auxiliary storage. This also prevents the handle from retaining its
        default device allocation outside hipEngine's tracked ownership.
        """

        ptr = int(workspace_ptr)
        nbytes = int(workspace_nbytes)
        if ptr < 0 or nbytes < 0 or (nbytes > 0 and ptr == 0):
            raise ValueError("rocBLAS workspace pointer/size must be valid")
        _check(
            self.library.rocblas_set_workspace(
                ctypes.c_void_p(self.handle),
                ctypes.c_void_p(ptr),
                ctypes.c_size_t(nbytes),
            ),
            "rocblas_set_workspace",
        )

    def hgemm_rowmajor_nt(
        self,
        x_ptr: int,
        weight_ptr: int,
        out_ptr: int,
        *,
        rows: int,
        in_features: int,
        out_features: int,
        stream: int = 0,
    ) -> None:
        """Compute ``out[rows,out_features] = x[rows,in] @ weight[out,in].T``.

        All tensors are contiguous row-major FP16 device buffers. rocBLAS is
        column-major, so the call computes the transposed view:
        ``C_col[out_features, rows] = weight @ x.T``.
        """

        _check_shape(rows=rows, in_features=in_features, out_features=out_features)
        self.set_stream(_capture_stream() if not stream else stream)
        alpha = ctypes.c_uint16(0x3C00)  # IEEE FP16 1.0
        beta = ctypes.c_uint16(0x0000)  # IEEE FP16 0.0
        _check(
            self.library.rocblas_hgemm(
                ctypes.c_void_p(self.handle),
                ctypes.c_int(ROCBLAS_OPERATION_TRANSPOSE),
                ctypes.c_int(ROCBLAS_OPERATION_NONE),
                ctypes.c_int(out_features),
                ctypes.c_int(rows),
                ctypes.c_int(in_features),
                ctypes.byref(alpha),
                ctypes.c_void_p(weight_ptr),
                ctypes.c_int(in_features),
                ctypes.c_void_p(x_ptr),
                ctypes.c_int(in_features),
                ctypes.byref(beta),
                ctypes.c_void_p(out_ptr),
                ctypes.c_int(out_features),
            ),
            "rocblas_hgemm",
        )

    def sgemm_rowmajor_nt(
        self,
        x_ptr: int,
        weight_ptr: int,
        out_ptr: int,
        *,
        rows: int,
        in_features: int,
        out_features: int,
        stream: int = 0,
    ) -> None:
        """Compute row-major F32 ``x @ weight.T`` through column-major SGEMM."""

        _check_shape(
            rows=rows, in_features=in_features, out_features=out_features
        )
        self.set_stream(_capture_stream() if not stream else stream)
        alpha = ctypes.c_float(1.0)
        beta = ctypes.c_float(0.0)
        _check(
            self.library.rocblas_sgemm(
                ctypes.c_void_p(self.handle),
                ctypes.c_int(ROCBLAS_OPERATION_TRANSPOSE),
                ctypes.c_int(ROCBLAS_OPERATION_NONE),
                ctypes.c_int(out_features),
                ctypes.c_int(rows),
                ctypes.c_int(in_features),
                ctypes.byref(alpha),
                ctypes.c_void_p(weight_ptr),
                ctypes.c_int(in_features),
                ctypes.c_void_p(x_ptr),
                ctypes.c_int(in_features),
                ctypes.byref(beta),
                ctypes.c_void_p(out_ptr),
                ctypes.c_int(out_features),
            ),
            "rocblas_sgemm",
        )

    def sgemm_rowmajor_nn(
        self,
        x_ptr: int,
        weight_ptr: int,
        out_ptr: int,
        *,
        rows: int,
        in_features: int,
        out_features: int,
        stream: int = 0,
    ) -> None:
        """Compute row-major F32 ``out[rows,out] = x[rows,in] @ weight[in,out]``.

        ``weight`` is row-major ``[in_features, out_features]``. rocBLAS is
        column-major, so the transposed view computes ``C_col = B^T @ A^T``.
        """

        _check_shape(
            rows=rows, in_features=in_features, out_features=out_features
        )
        self.set_stream(_capture_stream() if not stream else stream)
        alpha = ctypes.c_float(1.0)
        beta = ctypes.c_float(0.0)
        _check(
            self.library.rocblas_sgemm(
                ctypes.c_void_p(self.handle),
                ctypes.c_int(ROCBLAS_OPERATION_NONE),
                ctypes.c_int(ROCBLAS_OPERATION_NONE),
                ctypes.c_int(out_features),
                ctypes.c_int(rows),
                ctypes.c_int(in_features),
                ctypes.byref(alpha),
                ctypes.c_void_p(weight_ptr),
                ctypes.c_int(out_features),
                ctypes.c_void_p(x_ptr),
                ctypes.c_int(in_features),
                ctypes.byref(beta),
                ctypes.c_void_p(out_ptr),
                ctypes.c_int(out_features),
            ),
            "rocblas_sgemm",
        )

    def sgemv_rowmajor_nt(
        self,
        x_ptr: int,
        weight_ptr: int,
        out_ptr: int,
        *,
        in_features: int,
        out_features: int,
        stream: int = 0,
    ) -> None:
        """Single-vector F32 ``out[out_features] = weight[out,in] @ x[in]``.

        The ``rows == 1`` case of :meth:`sgemm_rowmajor_nt`. rocBLAS SGEMM is
        tuned for a wide ``n``, and with ``n == 1`` it runs far below memory
        bandwidth; SGEMV reads the same weight bytes several times faster
        (measured 2.5x on a 3185x1152 fp32 weight on gfx1151).

        Column-major, so the call computes the transposed view: ``y`` has
        ``out_features`` entries and ``x`` has ``in_features``.
        """

        if in_features <= 0 or out_features <= 0:
            _check_shape(rows=1, in_features=in_features, out_features=out_features)
        self.set_stream(_capture_stream() if not stream else stream)
        alpha = ctypes.c_float(1.0)
        beta = ctypes.c_float(0.0)
        _check(
            self.library.rocblas_sgemv(
                ctypes.c_void_p(self.handle),
                ctypes.c_int(ROCBLAS_OPERATION_TRANSPOSE),
                ctypes.c_int(in_features),
                ctypes.c_int(out_features),
                ctypes.byref(alpha),
                ctypes.c_void_p(weight_ptr),
                ctypes.c_int(in_features),
                ctypes.c_void_p(x_ptr),
                ctypes.c_int(1),
                ctypes.byref(beta),
                ctypes.c_void_p(out_ptr),
                ctypes.c_int(1),
            ),
            "rocblas_sgemv",
        )

    def sgemm_strided_batched(
        self,
        a_ptr: int,
        b_ptr: int,
        c_ptr: int,
        *,
        m: int,
        n: int,
        k: int,
        lda: int,
        ldb: int,
        ldc: int,
        stride_a: int,
        stride_b: int,
        stride_c: int,
        batch: int,
        trans_a: bool,
        trans_b: bool,
        stream: int = 0,
    ) -> None:
        """rocBLAS ``sgemm_strided_batched`` with column-major semantics.

        Callers express the desired row-major layout through the transpose
        flags, leading dimensions, and batch strides (in elements).
        """

        if m <= 0 or n <= 0 or k <= 0 or batch <= 0:
            raise ValueError("sgemm_strided_batched dimensions must be positive")
        self.set_stream(_capture_stream() if not stream else stream)
        alpha = ctypes.c_float(1.0)
        beta = ctypes.c_float(0.0)
        _check(
            self.library.rocblas_sgemm_strided_batched(
                ctypes.c_void_p(self.handle),
                ctypes.c_int(ROCBLAS_OPERATION_TRANSPOSE if trans_a else ROCBLAS_OPERATION_NONE),
                ctypes.c_int(ROCBLAS_OPERATION_TRANSPOSE if trans_b else ROCBLAS_OPERATION_NONE),
                ctypes.c_int(m),
                ctypes.c_int(n),
                ctypes.c_int(k),
                ctypes.byref(alpha),
                ctypes.c_void_p(a_ptr),
                ctypes.c_int(lda),
                ctypes.c_longlong(stride_a),
                ctypes.c_void_p(b_ptr),
                ctypes.c_int(ldb),
                ctypes.c_longlong(stride_b),
                ctypes.byref(beta),
                ctypes.c_void_p(c_ptr),
                ctypes.c_int(ldc),
                ctypes.c_longlong(stride_c),
                ctypes.c_int(batch),
            ),
            "rocblas_sgemm_strided_batched",
        )


    def sgemv_strided_batched(
        self,
        a_ptr: int,
        x_ptr: int,
        y_ptr: int,
        *,
        m: int,
        n: int,
        lda: int,
        stride_a: int,
        stride_x: int,
        stride_y: int,
        trans_a: bool,
        batch: int,
        stream: int = 0,
    ) -> None:
        """rocBLAS ``sgemv_strided_batched`` with column-major semantics.

        ``y = op(A) @ x`` per batch entry; A, x, and y are float32 device
        buffers. ``incx``/``incy`` are fixed at 1.
        """
        if m <= 0 or n <= 0 or batch <= 0:
            raise ValueError("sgemv_strided_batched dimensions must be positive")
        self.set_stream(stream)
        alpha = ctypes.c_float(1.0)
        beta = ctypes.c_float(0.0)
        _check(
            self.library.rocblas_sgemv_strided_batched(
                ctypes.c_void_p(self.handle),
                ctypes.c_int(ROCBLAS_OPERATION_TRANSPOSE if trans_a else ROCBLAS_OPERATION_NONE),
                ctypes.c_int(m),
                ctypes.c_int(n),
                ctypes.byref(alpha),
                ctypes.c_void_p(a_ptr),
                ctypes.c_int(lda),
                ctypes.c_longlong(stride_a),
                ctypes.c_void_p(x_ptr),
                ctypes.c_int(1),
                ctypes.c_longlong(stride_x),
                ctypes.byref(beta),
                ctypes.c_void_p(y_ptr),
                ctypes.c_int(1),
                ctypes.c_longlong(stride_y),
                ctypes.c_int(batch),
            ),
            "rocblas_sgemv_strided_batched",
        )

    def sgemm_batched(
        self,
        a_array_ptr: int,
        b_array_ptr: int,
        c_array_ptr: int,
        *,
        batch: int,
        m: int,
        n: int,
        k: int,
        lda: int,
        ldb: int,
        ldc: int,
        trans_a: bool,
        trans_b: bool,
        stream: int = 0,
    ) -> None:
        """rocBLAS ``sgemm_batched`` over device-resident pointer arrays.

        For layouts whose batch strides are not uniform (for example GQA
        head repeats). ``a_array_ptr``/``b_array_ptr``/``c_array_ptr`` are
        device addresses of int64 pointer arrays; ``lda``/``ldb``/``ldc``
        are shared by every batch entry.
        """

        if batch <= 0:
            raise ValueError("sgemm_batched needs a positive batch count")
        if m <= 0 or n <= 0 or k <= 0:
            raise ValueError("sgemm_batched dimensions must be positive")
        self.set_stream(_capture_stream() if not stream else stream)
        alpha = ctypes.c_float(1.0)
        beta = ctypes.c_float(0.0)
        _check(
            self.library.rocblas_sgemm_batched(
                ctypes.c_void_p(self.handle),
                ctypes.c_int(ROCBLAS_OPERATION_TRANSPOSE if trans_a else ROCBLAS_OPERATION_NONE),
                ctypes.c_int(ROCBLAS_OPERATION_TRANSPOSE if trans_b else ROCBLAS_OPERATION_NONE),
                ctypes.c_int(m),
                ctypes.c_int(n),
                ctypes.c_int(k),
                ctypes.byref(alpha),
                ctypes.c_void_p(a_array_ptr),
                ctypes.c_int(lda),
                ctypes.c_void_p(b_array_ptr),
                ctypes.c_int(ldb),
                ctypes.byref(beta),
                ctypes.c_void_p(c_array_ptr),
                ctypes.c_int(ldc),
                ctypes.c_int(batch),
            ),
            "rocblas_sgemm_batched",
        )

    def gemm_ex_rowmajor_nt_fp16_compute_f16(
        self,
        x_ptr: int,
        weight_ptr: int,
        out_ptr: int,
        *,
        rows: int,
        in_features: int,
        out_features: int,
        stream: int = 0,
        solution_index: int | None = None,
    ) -> None:
        """FP16 row-major NT GEMM with FP16 accumulation and output.

        ``solution_index=None`` preserves rocBLAS's standard shape dispatch.
        Callers may pass a backend-qualified zero-workspace solution selected
        through ``rocblas_gemm_ex_get_solutions`` for an exact GEMM shape.
        """

        self._gemm_ex_rowmajor_nt_fp16(
            x_ptr,
            weight_ptr,
            out_ptr,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            output_datatype=ROCBLAS_DATATYPE_F16_R,
            compute_datatype=ROCBLAS_DATATYPE_F16_R,
            stream=stream,
            solution_index=solution_index,
        )

    def gemm_ex_rowmajor_nt_fp16_compute_f32(
        self,
        x_ptr: int,
        weight_ptr: int,
        out_ptr: int,
        *,
        rows: int,
        in_features: int,
        out_features: int,
        stream: int = 0,
        solution_index: int | None = None,
    ) -> None:
        """FP16 row-major NT GEMM with FP32 accumulation and FP16 output."""

        self._gemm_ex_rowmajor_nt_fp16(
            x_ptr,
            weight_ptr,
            out_ptr,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            output_datatype=ROCBLAS_DATATYPE_F16_R,
            compute_datatype=ROCBLAS_DATATYPE_F32_R,
            stream=stream,
            solution_index=solution_index,
        )

    def gemm_ex_rowmajor_nt_fp16_solutions_f32(
        self,
        *,
        rows: int,
        in_features: int,
        out_features: int,
        max_solutions: int = 64,
    ) -> list[int]:
        """Enumerate rocBLAS solution indices for a row-major NT FP16/F32 GEMM.

        Mirrors the argument order of ``_gemm_ex_rowmajor_nt_fp16`` (column-
        major NT with m=out_features, n=rows, k=in_features).  Returns the
        raw solution indices usable as ``solution_index``.
        """

        return self.gemm_ex_rowmajor_nt_fp16_solutions(
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            compute_datatype=ROCBLAS_DATATYPE_F32_R,
            output_datatype=ROCBLAS_DATATYPE_F16_R,
            max_solutions=max_solutions,
        )

    def gemm_ex_rowmajor_nt_fp16_solutions(
        self,
        *,
        rows: int,
        in_features: int,
        out_features: int,
        compute_datatype: int = ROCBLAS_DATATYPE_F32_R,
        output_datatype: int = ROCBLAS_DATATYPE_F16_R,
        max_solutions: int = 256,
    ) -> list[int]:
        """Enumerate accepted rocBLAS solutions for one row-major NT shape.

        The result is cached per handle and shape/dtype key because a tuned
        lookup validates its stored solution index once and the hot path then
        launches directly.  A missing symbol, unsupported descriptor or empty
        catalogue returns ``[]``; callers fall back to standard dispatch.
        """

        _check_shape(rows=rows, in_features=in_features, out_features=out_features)
        if output_datatype not in {ROCBLAS_DATATYPE_F16_R, ROCBLAS_DATATYPE_F32_R}:
            raise ValueError("rocBLAS FP16 GEMM output must be FP16 or FP32")
        if compute_datatype not in {ROCBLAS_DATATYPE_F16_R, ROCBLAS_DATATYPE_F32_R}:
            raise ValueError("rocBLAS FP16 GEMM compute must be FP16 or FP32")
        limit = int(max_solutions)
        if limit <= 0:
            raise ValueError("max_solutions must be positive")
        cache = getattr(self, "_solution_cache", None)
        if cache is None:
            cache = {}
            self._solution_cache = cache
        key = (
            int(rows),
            int(in_features),
            int(out_features),
            int(compute_datatype),
            int(output_datatype),
            limit,
        )
        if key in cache:
            return list(cache[key])
        fn = getattr(self.library, "rocblas_gemm_ex_get_solutions", None)
        if fn is None:
            cache[key] = ()
            return []
        if not hasattr(self, "_get_solutions_ffi"):
            fn.restype = ctypes.c_int
            fn.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ]
            self._get_solutions_ffi = fn
        fn = self._get_solutions_ffi
        if compute_datatype == ROCBLAS_DATATYPE_F16_R:
            alpha: ctypes.c_uint16 | ctypes.c_float = ctypes.c_uint16(0x3C00)
            beta: ctypes.c_uint16 | ctypes.c_float = ctypes.c_uint16(0x0000)
        else:
            alpha = ctypes.c_float(1.0)
            beta = ctypes.c_float(0.0)
        count = ctypes.c_int(0)
        status = fn(
            ctypes.c_void_p(self.handle),
            ROCBLAS_OPERATION_TRANSPOSE,
            ROCBLAS_OPERATION_NONE,
            out_features, rows, in_features,
            ctypes.byref(alpha),
            None, ROCBLAS_DATATYPE_F16_R, in_features,
            None, ROCBLAS_DATATYPE_F16_R, in_features,
            ctypes.byref(beta),
            None, output_datatype, out_features,
            None, output_datatype, out_features,
            compute_datatype,
            ROCBLAS_GEMM_ALGO_SOLUTION_INDEX, 0,
            None, ctypes.byref(count),
        )
        n = min(count.value, limit)
        if status != 0 or n <= 0:
            cache[key] = ()
            return []
        sols = (ctypes.c_int * n)()
        size = ctypes.c_int(n)
        status = fn(
            ctypes.c_void_p(self.handle),
            ROCBLAS_OPERATION_TRANSPOSE,
            ROCBLAS_OPERATION_NONE,
            out_features, rows, in_features,
            ctypes.byref(alpha),
            None, ROCBLAS_DATATYPE_F16_R, in_features,
            None, ROCBLAS_DATATYPE_F16_R, in_features,
            ctypes.byref(beta),
            None, output_datatype, out_features,
            None, output_datatype, out_features,
            compute_datatype,
            ROCBLAS_GEMM_ALGO_SOLUTION_INDEX, 0,
            sols, ctypes.byref(size),
        )
        if status != 0:
            cache[key] = ()
            return []
        values = tuple(sols[: size.value])
        cache[key] = values
        return list(values)

    def gemm_ex_strided_batched_f16_f32acc(
        self,
        a_ptr: int,
        b_ptr: int,
        c_ptr: int,
        *,
        m: int,
        n: int,
        k: int,
        lda: int,
        ldb: int,
        ldc: int,
        stride_a: int,
        stride_b: int,
        stride_c: int,
        batch: int,
        trans_a: bool,
        trans_b: bool,
        stream: int = 0,
    ) -> None:
        """rocBLAS ``gemm_strided_batched_ex`` (FP16 storage / FP32 accumulate).

        Column-major semantics of rocBLAS apply; callers express their desired
        layout through the transpose flags and leading dimensions.
        """

        if m <= 0 or n <= 0 or k <= 0 or batch <= 0:
            raise ValueError("gemm_strided_batched_ex dimensions must be positive")
        self.set_stream(_capture_stream() if not stream else stream)
        alpha = ctypes.c_float(1.0)
        beta = ctypes.c_float(0.0)
        _check(
            self.library.rocblas_gemm_strided_batched_ex(
                ctypes.c_void_p(self.handle),
                ctypes.c_int(ROCBLAS_OPERATION_TRANSPOSE if trans_a else ROCBLAS_OPERATION_NONE),
                ctypes.c_int(ROCBLAS_OPERATION_TRANSPOSE if trans_b else ROCBLAS_OPERATION_NONE),
                ctypes.c_int(m),
                ctypes.c_int(n),
                ctypes.c_int(k),
                ctypes.byref(alpha),
                ctypes.c_void_p(a_ptr),
                ctypes.c_int(ROCBLAS_DATATYPE_F16_R),
                ctypes.c_int(lda),
                ctypes.c_longlong(stride_a),
                ctypes.c_void_p(b_ptr),
                ctypes.c_int(ROCBLAS_DATATYPE_F16_R),
                ctypes.c_int(ldb),
                ctypes.c_longlong(stride_b),
                ctypes.byref(beta),
                ctypes.c_void_p(c_ptr),
                ctypes.c_int(ROCBLAS_DATATYPE_F16_R),
                ctypes.c_int(ldc),
                ctypes.c_longlong(stride_c),
                ctypes.c_void_p(c_ptr),
                ctypes.c_int(ROCBLAS_DATATYPE_F16_R),
                ctypes.c_int(ldc),
                ctypes.c_longlong(stride_c),
                ctypes.c_int(batch),
                ctypes.c_int(ROCBLAS_DATATYPE_F32_R),
                ctypes.c_int(ROCBLAS_GEMM_ALGO_STANDARD),
                ctypes.c_int(0),  # solution_index
                ctypes.c_uint32(0),  # flags
            ),
            "rocblas_gemm_strided_batched_ex",
        )

    def gemm_ex_rowmajor_nt_fp16_f32_out(
        self,
        x_ptr: int,
        weight_ptr: int,
        out_ptr: int,
        *,
        rows: int,
        in_features: int,
        out_features: int,
        stream: int = 0,
    ) -> None:
        """FP16 row-major NT GEMM with FP32 accumulation and FP32 output."""

        self._gemm_ex_rowmajor_nt_fp16(
            x_ptr,
            weight_ptr,
            out_ptr,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            output_datatype=ROCBLAS_DATATYPE_F32_R,
            compute_datatype=ROCBLAS_DATATYPE_F32_R,
            stream=stream,
        )

    def _gemm_ex_rowmajor_nt_fp16(
        self,
        x_ptr: int,
        weight_ptr: int,
        out_ptr: int,
        *,
        rows: int,
        in_features: int,
        out_features: int,
        output_datatype: int,
        compute_datatype: int,
        stream: int,
        solution_index: int | None = None,
        use_tuned: bool = True,
    ) -> None:
        _check_shape(rows=rows, in_features=in_features, out_features=out_features)
        if output_datatype not in {ROCBLAS_DATATYPE_F16_R, ROCBLAS_DATATYPE_F32_R}:
            raise ValueError("rocBLAS FP16 GEMM output must be FP16 or FP32")
        if compute_datatype not in {ROCBLAS_DATATYPE_F16_R, ROCBLAS_DATATYPE_F32_R}:
            raise ValueError("rocBLAS FP16 GEMM compute must be FP16 or FP32")
        if solution_index is None and use_tuned:
            from hipengine.core.rocblas_tuning import lookup_tuned_solution

            solution_index = lookup_tuned_solution(
                self,
                rows=rows,
                in_features=in_features,
                out_features=out_features,
                compute_datatype=compute_datatype,
                output_datatype=output_datatype,
            )
        self.set_stream(_capture_stream() if not stream else stream)
        if solution_index is not None and not -(1 << 31) <= int(solution_index) < (1 << 31):
            raise ValueError("rocBLAS solution_index must fit int32")
        algorithm = (
            ROCBLAS_GEMM_ALGO_STANDARD
            if solution_index is None
            else ROCBLAS_GEMM_ALGO_SOLUTION_INDEX
        )
        selected_solution = 0 if solution_index is None else int(solution_index)
        if compute_datatype == ROCBLAS_DATATYPE_F16_R:
            alpha: ctypes.c_uint16 | ctypes.c_float = ctypes.c_uint16(0x3C00)
            beta: ctypes.c_uint16 | ctypes.c_float = ctypes.c_uint16(0x0000)
        else:
            alpha = ctypes.c_float(1.0)
            beta = ctypes.c_float(0.0)
        _check(
            self.library.rocblas_gemm_ex(
                ctypes.c_void_p(self.handle),
                ctypes.c_int(ROCBLAS_OPERATION_TRANSPOSE),
                ctypes.c_int(ROCBLAS_OPERATION_NONE),
                ctypes.c_int(out_features),
                ctypes.c_int(rows),
                ctypes.c_int(in_features),
                ctypes.byref(alpha),
                ctypes.c_void_p(weight_ptr),
                ctypes.c_int(ROCBLAS_DATATYPE_F16_R),
                ctypes.c_int(in_features),
                ctypes.c_void_p(x_ptr),
                ctypes.c_int(ROCBLAS_DATATYPE_F16_R),
                ctypes.c_int(in_features),
                ctypes.byref(beta),
                ctypes.c_void_p(out_ptr),
                ctypes.c_int(output_datatype),
                ctypes.c_int(out_features),
                ctypes.c_void_p(out_ptr),
                ctypes.c_int(output_datatype),
                ctypes.c_int(out_features),
                ctypes.c_int(compute_datatype),
                ctypes.c_int(algorithm),
                ctypes.c_int32(selected_solution),
                ctypes.c_uint32(0),
            ),
            "rocblas_gemm_ex",
        )


_DEFAULT_ROCBLAS: Rocblas | None = None


def get_rocblas(path: str = DEFAULT_ROCBLAS_LIBRARY) -> Rocblas:
    global _DEFAULT_ROCBLAS
    if _DEFAULT_ROCBLAS is None:
        _DEFAULT_ROCBLAS = Rocblas.load(path)
    return _DEFAULT_ROCBLAS


def reset_default_rocblas_for_tests() -> None:
    global _DEFAULT_ROCBLAS
    if _DEFAULT_ROCBLAS is not None:
        _DEFAULT_ROCBLAS.close()
    _DEFAULT_ROCBLAS = None


def rocblas_hgemm_rowmajor_nt_fp16(
    x_ptr: int,
    weight_ptr: int,
    out_ptr: int,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    stream: int = 0,
    handle: Rocblas | None = None,
) -> None:
    blas = handle or get_rocblas()
    blas.hgemm_rowmajor_nt(
        x_ptr,
        weight_ptr,
        out_ptr,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        stream=stream,
    )


def rocblas_sgemm_rowmajor_nt_f32(
    x_ptr: int,
    weight_ptr: int,
    out_ptr: int,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    stream: int = 0,
    handle: Rocblas | None = None,
) -> None:
    blas = handle or get_rocblas()
    blas.sgemm_rowmajor_nt(
        x_ptr,
        weight_ptr,
        out_ptr,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        stream=stream,
    )


def rocblas_gemm_ex_rowmajor_nt_fp16_compute_f16(
    x_ptr: int,
    weight_ptr: int,
    out_ptr: int,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    stream: int = 0,
    handle: Rocblas | None = None,
) -> None:
    blas = handle or get_rocblas()
    blas.gemm_ex_rowmajor_nt_fp16_compute_f16(
        x_ptr,
        weight_ptr,
        out_ptr,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        stream=stream,
    )


def rocblas_gemm_ex_rowmajor_nt_fp16_compute_f32(
    x_ptr: int,
    weight_ptr: int,
    out_ptr: int,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    stream: int = 0,
    handle: Rocblas | None = None,
) -> None:
    blas = handle or get_rocblas()
    blas.gemm_ex_rowmajor_nt_fp16_compute_f32(
        x_ptr,
        weight_ptr,
        out_ptr,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        stream=stream,
    )


def rocblas_gemm_ex_rowmajor_nt_fp16_f32_out(
    x_ptr: int,
    weight_ptr: int,
    out_ptr: int,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    stream: int = 0,
    handle: Rocblas | None = None,
) -> None:
    blas = handle or get_rocblas()
    blas.gemm_ex_rowmajor_nt_fp16_f32_out(
        x_ptr,
        weight_ptr,
        out_ptr,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        stream=stream,
    )


def _configure(library: ctypes.CDLL) -> None:
    library.rocblas_create_handle.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    library.rocblas_create_handle.restype = ctypes.c_int
    library.rocblas_destroy_handle.argtypes = [ctypes.c_void_p]
    library.rocblas_destroy_handle.restype = ctypes.c_int
    library.rocblas_get_version_string_size.argtypes = [
        ctypes.POINTER(ctypes.c_size_t)
    ]
    library.rocblas_get_version_string_size.restype = ctypes.c_int
    library.rocblas_get_version_string.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    library.rocblas_get_version_string.restype = ctypes.c_int
    library.rocblas_set_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    library.rocblas_set_stream.restype = ctypes.c_int
    library.rocblas_set_workspace.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    library.rocblas_set_workspace.restype = ctypes.c_int
    library.rocblas_hgemm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    library.rocblas_hgemm.restype = ctypes.c_int
    library.rocblas_sgemm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    library.rocblas_sgemm.restype = ctypes.c_int
    library.rocblas_sgemv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    library.rocblas_sgemv.restype = ctypes.c_int
    library.rocblas_sgemm_strided_batched.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_int,
    ]
    library.rocblas_sgemm_strided_batched.restype = ctypes.c_int
    library.rocblas_sgemv_strided_batched.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_int,
    ]
    library.rocblas_sgemv_strided_batched.restype = ctypes.c_int
    library.rocblas_sgemm_batched.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    library.rocblas_sgemm_batched.restype = ctypes.c_int
    library.rocblas_gemm_strided_batched_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,  # solution_index is signed, independent of flags
        ctypes.c_uint32,
    ]
    library.rocblas_gemm_strided_batched_ex.restype = ctypes.c_int
    library.rocblas_gemm_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_uint32,
    ]
    library.rocblas_gemm_ex.restype = ctypes.c_int


def _check(code: int, message: str) -> None:
    if int(code) != ROCBLAS_SUCCESS:
        raise RocblasError(int(code), message)


def _check_shape(*, rows: int, in_features: int, out_features: int) -> None:
    if rows <= 0:
        raise ValueError("rows must be positive")
    if in_features <= 0:
        raise ValueError("in_features must be positive")
    if out_features <= 0:
        raise ValueError("out_features must be positive")
