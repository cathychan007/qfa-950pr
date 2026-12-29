from __future__ import annotations
import math
import torch
import torch_npu
MXFP_KV_SCALE_GROUP_SIZE = 64
MXFP_KV_SCALE_VALUES_PER_GROUP = 2
MXFP_KV_NZ_DIM_FRAG = 32
MXFP_K_SCALE_NZ_TOKEN_FRAG = 16
MXFP_V_SCALE_NZ_DIM_FRAG = 16
# Unified per-block scale bytes: num_kv_heads * block_size * head_dim / MXFP8_GROUP_SIZE (K and V).
MXFP8_GROUP_SIZE = 32
# E8M0 scale elements are always 1 byte in KV cache budgeting.
MXFP_SCALE_DTYPE_SIZE = 1


def validate_mxfp_k_scale_head_dim(head_dim: int) -> None:
    if head_dim % MXFP_KV_SCALE_GROUP_SIZE != 0:
        raise ValueError(
            f"C8_MXFP K scale cache requires head_dim divisible by {MXFP_KV_SCALE_GROUP_SIZE}, got {head_dim}."
        )


def validate_mxfp_v_scale_block_size(block_size: int) -> None:
    if block_size % MXFP_KV_SCALE_GROUP_SIZE != 0:
        raise ValueError(
            f"C8_MXFP V scale cache requires block_size divisible by {MXFP_KV_SCALE_GROUP_SIZE}, got {block_size}."
        )


def validate_mxfp_v_scale_head_dim(head_dim: int) -> None:
    if head_dim <= 0 or head_dim % MXFP_KV_NZ_DIM_FRAG:
        raise ValueError(f"MXFP V head_dim must be a positive multiple of 32, got {head_dim}.")


def mxfp_kv_scale_groups(head_dim: int) -> int:
    validate_mxfp_k_scale_head_dim(head_dim)
    return head_dim // MXFP_KV_SCALE_GROUP_SIZE


def mxfp_kv_block_scale_groups(block_size: int) -> int:
    validate_mxfp_v_scale_block_size(block_size)
    return block_size // MXFP_KV_SCALE_GROUP_SIZE


def mxfp_k_scale_page_bytes(num_kv_heads: int, block_size: int, head_dim: int) -> int:
    """Bytes per block for k_scale cache."""
    validate_mxfp_k_scale_head_dim(head_dim)
    return num_kv_heads * block_size * head_dim // MXFP8_GROUP_SIZE


def mxfp_v_scale_page_bytes(num_kv_heads: int, block_size: int, head_dim: int) -> int:
    """Bytes per block for v_scale cache."""
    validate_mxfp_v_scale_block_size(block_size)
    return num_kv_heads * block_size * head_dim // MXFP8_GROUP_SIZE


def mxfp_k_scale_cache_shape(
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[int, int, int, int, int, int]:
    return (
        num_blocks,
        num_kv_heads,
        block_size // MXFP_K_SCALE_NZ_TOKEN_FRAG,
        mxfp_kv_scale_groups(head_dim),
        MXFP_K_SCALE_NZ_TOKEN_FRAG,
        MXFP_KV_SCALE_VALUES_PER_GROUP,
    )


def mxfp_v_scale_cache_shape(
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[int, int, int, int, int, int]:
    validate_mxfp_v_scale_head_dim(head_dim)
    return (
        num_blocks,
        num_kv_heads,
        head_dim // MXFP_V_SCALE_NZ_DIM_FRAG,
        mxfp_kv_block_scale_groups(block_size),
        MXFP_V_SCALE_NZ_DIM_FRAG,
        MXFP_KV_SCALE_VALUES_PER_GROUP,
    )


def mxfp_kv_page_size_bytes(
    block_size: int,
    num_kv_heads: int,
    k_dim: int,
    v_dim: int,
    kv_dtype_size: int,
) -> int:
    """Bytes per KV cache page for C8_MXFP (FP8 K/V tensors + E8M0 scale caches)."""
    kv_bytes = block_size * num_kv_heads * (k_dim + v_dim) * kv_dtype_size
    scale_bytes = (
        mxfp_k_scale_page_bytes(num_kv_heads, block_size, k_dim)
        + mxfp_v_scale_page_bytes(num_kv_heads, block_size, v_dim)
    ) * MXFP_SCALE_DTYPE_SIZE
    return kv_bytes + scale_bytes


def mxfp_packet_section_sizes(num_kv_heads: int, block_size: int, k_dim: int, v_dim: int) -> tuple[int, int, int, int]:
    """Byte sizes in packet order (K, K_scale, V, V_scale)."""
    if num_kv_heads <= 0:
        raise ValueError("MXFP cache requires at least one KV head.")
    mxfp_v_scale_cache_shape(1, block_size, num_kv_heads, v_dim)
    return (
        num_kv_heads * block_size * k_dim,
        mxfp_k_scale_page_bytes(num_kv_heads, block_size, k_dim),
        num_kv_heads * block_size * v_dim,
        mxfp_v_scale_page_bytes(num_kv_heads, block_size, v_dim),
    )


def mxfp_packet_size_bytes(num_kv_heads: int, block_size: int, k_dim: int, v_dim: int) -> int:
    return sum(mxfp_packet_section_sizes(num_kv_heads, block_size, k_dim, v_dim))


def mxfp_packet_shapes_and_dtypes(
    num_kernel_blocks: int,
    num_kv_heads: int,
    k_dim: int,
    v_dim: int,
    block_size: int,
) -> tuple[KVCacheRuntimeShapes, tuple[torch.dtype, ...]]:
    """Describe PA_NZ components in physical packet order (K, K_scale, V, V_scale)."""
    prefix = (num_kernel_blocks, num_kv_heads)
    shapes = (
        (*prefix, k_dim // MXFP_KV_NZ_DIM_FRAG, block_size, MXFP_KV_NZ_DIM_FRAG),
        mxfp_k_scale_cache_shape(num_kernel_blocks, block_size, num_kv_heads, k_dim),
        (*prefix, v_dim // MXFP_KV_NZ_DIM_FRAG, block_size, MXFP_KV_NZ_DIM_FRAG),
        mxfp_v_scale_cache_shape(num_kernel_blocks, block_size, num_kv_heads, v_dim),
    )
    return shapes, (torch.float8_e4m3fn, torch.uint8, torch.float8_e4m3fn, torch.uint8)


def mxfp_cache_spec(spec: "AttentionSpec") -> "AttentionSpec":
    """Budget scales through upstream state_content_bytes, preserving real D."""
    k_dim, v_dim = spec.head_size, spec.head_size_v
    if spec.tokens_per_state != 1 or spec.num_heads != spec.num_kv_heads:
        raise ValueError("MXFP cache requires one stored state per token and one slot per KV head.")
    if spec.num_kv_heads <= 0:
        raise ValueError("MXFP cache requires at least one KV head.")
    validate_mxfp_k_scale_head_dim(k_dim)
    validate_mxfp_v_scale_head_dim(v_dim)
    # Hybrid page planning first computes the per-token cost with block_size=1.
    # PA_NZ block dimensions are validated when creating the runtime shapes.
    result = replace(
        spec, dtype=torch.float8_e4m3fn, state_content_bytes=k_dim + v_dim + (k_dim + v_dim) // MXFP8_GROUP_SIZE
    )
    if result.page_size_padded is not None and result.page_size_padded < result.unpadded_page_size_bytes:
        raise ValueError("MXFP padded page is smaller than its K/V and scale payload.")
    return result


def mxfp_paged_cache_views(
    raw_tensor: torch.Tensor,
    num_kernel_blocks: int,
    num_kv_heads: int,
    k_dim: int,
    v_dim: int,
    block_size: int,
    *,
    page_stride_bytes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expose the four PA_NZ views in physical packet order without copying."""
    if raw_tensor.ndim != 1 or raw_tensor.dtype != torch.int8 or raw_tensor.stride(0) != 1:
        raise ValueError("MXFP raw cache must be a contiguous 1-D int8 view.")
    if num_kernel_blocks <= 0:
        raise ValueError("MXFP cache requires at least one kernel block.")
    k_bytes, ks_bytes, v_bytes, vs_bytes = mxfp_packet_section_sizes(num_kv_heads, block_size, k_dim, v_dim)
    payload_bytes = k_bytes + ks_bytes + v_bytes + vs_bytes
    pitch = payload_bytes if page_stride_bytes is None else page_stride_bytes
    if pitch < payload_bytes or raw_tensor.numel() < num_kernel_blocks * pitch:
        raise ValueError("MXFP raw cache or physical page pitch is smaller than the payload.")
    shapes, dtypes = mxfp_packet_shapes_and_dtypes(num_kernel_blocks, num_kv_heads, k_dim, v_dim, block_size)
    offsets = (0, k_bytes, k_bytes + ks_bytes, k_bytes + ks_bytes + v_bytes)
    views = []
    for shape, offset, dtype in zip(shapes, offsets, dtypes, strict=True):
        # All elements are one byte. as_strided uses an absolute storage offset,
        # even when raw_tensor is a slice of an aligned/shared allocation.
        strides = (pitch, *(math.prod(shape[i + 1 :]) for i in range(1, len(shape))))
        views.append(
            torch.as_strided(
                raw_tensor.view(dtype), shape, strides, storage_offset=raw_tensor.storage_offset() + offset
            )
        )
    return tuple(views)


def mxfp_cache_views_for_spec(raw_tensor: torch.Tensor, spec: "AttentionSpec", kernel_block_size: int):
    """Translate scheduler pages (including padding) into kernel block views."""
    if kernel_block_size <= 0 or spec.block_size % kernel_block_size:
        raise ValueError("MXFP scheduler block must contain a whole number of kernel blocks.")
    ratio = spec.block_size // kernel_block_size
    page_bytes = spec.page_size_bytes
    if page_bytes % ratio or raw_tensor.numel() % page_bytes:
        raise ValueError("MXFP raw allocation and physical pitch must contain whole pages.")
    return mxfp_paged_cache_views(
        raw_tensor,
        raw_tensor.numel() // page_bytes * ratio,
        spec.num_kv_heads,
        spec.head_size,
        spec.head_size_v,
        kernel_block_size,
        page_stride_bytes=page_bytes // ratio,
    )


def scatter_mxfp_pa_nz_kv_cache(
    quant_key: torch.Tensor,
    quant_value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Scatter quantized K/V into the packet-packed paged caches (QFA PA_NZ).

    ``key_cache``/``value_cache`` are the 5-D PA_NZ strided views built by
    :func:`mxfp_paged_cache_views`: ``(kernel_blocks, num_head, head_size//32,
    block_size, 32)`` with dim0 stride equal to the packet size. The
    operator's tiling reads that dim0 stride as the block stride
    (ScatterPaKvCache scenario 1), so it writes each kernel block's K/V into
    the right packet section.

    Scenario 1 of the ScatterPaKvCache contract::

        key/value   [batch * seq_len, num_head, head_size]
        key/valueCache
                    [num_blocks, num_head, head_size // last_dim, block_size, last_dim]
        slotMapping [batch * seq_len]
        cacheMode   "PA_NZ"
        last_dim = 32 / sizeof(dtype)     -> 32 for any 1-byte dtype
        (head_size * sizeof(dtype)) % 32 == 0

    A scheduler slot maps to a kernel block by ``slot // kernel_block_size``
    (a hybrid scheduler block of 4096 tokens spans exactly 8 kernel blocks,
    so the division lands on the right kernel-block row). Both sides go
    through int8 views: the operator accepts FLOAT8_E4M3FN only on
    950PR/950DT, while INT8 is accepted everywhere and writes identical
    bytes. Negative slots (PAD_SLOT_ID) are skipped by the operator itself,
    keeping the shapes static for graph capture.
    """
    if slot_mapping.numel() == 0:
        return

    def _as_bytes(t: torch.Tensor) -> torch.Tensor:
        # Bitcast for scatter only: FP8 values are not requantized to INT8.
        # Same-itemsize dtype views are legal on strided tensors.
        return t if t.dtype == torch.int8 else t.view(torch.int8)

    torch_npu.npu_scatter_pa_kv_cache(
        key=_as_bytes(quant_key),
        value=_as_bytes(quant_value),
        key_cache=_as_bytes(key_cache),
        value_cache=_as_bytes(value_cache),
        slot_mapping=slot_mapping,
        cache_mode="PA_NZ",
    )


def mxfp_k_scale_slot_index(
    slot_mapping: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose slots into the index tensors the K-scale scatter indexes with.

    Returns ``(block_ids, seg_ids, frag_ids)`` for the PA_NZ K-scale cache,
    where a token at in-block offset ``o`` lands at
    ``[block, n, o // 16, :, o % 16, :]``. Derived once per step and shared
    across layers (capture-safe for the same reason as the other per-step
    quantities; see ``_qfa_k_scale_slot_index``).

    Padded rows (slot -1) are clamped to slot 0, keeping the shapes static
    for graph capture; slot 0 is the null block's, see
    scatter_mxfp_k_scale_cache.
    """
    safe_slots = slot_mapping.to(torch.long).clamp(min=0)
    block_ids = safe_slots // block_size
    offsets = safe_slots % block_size
    return block_ids, offsets // MXFP_K_SCALE_NZ_TOKEN_FRAG, offsets % MXFP_K_SCALE_NZ_TOKEN_FRAG


def scatter_mxfp_k_scale_cache(
    key_scale: torch.Tensor,
    key_scale_cache: torch.Tensor,
    slot_index: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """Scatter per-token K scales into the paged K-scale cache.

    ``key_scale`` shape: ``[num_tokens, num_kv_heads, head_dim // 64, 2]``
    (any 1-byte dtype; callers pass a uint8 view of the E8M0 scale).
    ``key_scale_cache`` shape (PA_NZ): ``[num_blocks, num_kv_heads,
    block_size // 16, head_dim // 64, 16, 2]``.

    ``slot_index`` comes from :func:`mxfp_k_scale_slot_index` and is shared
    across the step's layers; only the write below is per-layer. Capture
    safe: no host-device sync and no data-dependent shapes.

    Padded rows arrive clamped to slot 0 and are simply written there: slot 0
    belongs to block 0, the null block BlockPool never hands to a request, so
    only dummy padding requests (whose output is discarded) read it back.
    """
    if slot_index[0].numel() == 0:
        return

    # NPU IndexPut can copy back this strided view, overwriting asynchronous
    # KV transfers to other requests' cache pages. Write only addressed bytes.
    from mxfp_k_scale import scatter_k_scales

    scatter_k_scales(key_scale, key_scale_cache, slot_index)
