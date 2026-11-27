"""Masked loads/stores are lowered to SPV_INTEL_predicated_io by default, except on Xe3 (PTL), where IGC miscompiles
some of these kernels (#8003, #8004); there they are lowered as a branch on the mask."""
import pytest
import torch

import triton
import triton.language as tl
from triton._internal_testing import is_xpu
from triton.backends.compiler import GPUTarget
from triton.language.extra import libdevice


def _target(**overrides):
    target = triton.runtime.driver.active.get_current_target()
    return GPUTarget(target.backend, {**target.arch, **overrides}, target.warp_size)


@pytest.mark.parametrize("device_arch, predicated", [("ptl_h", False), ("ptl_u", False), ("bmg", True), ("lnl", True)])
@pytest.mark.skipif(not is_xpu(), reason="Predicated I/O is specific to the XPU backend")
def test_predicated_io_default(device_arch, predicated, monkeypatch):
    """The arch is forced, so any XPU can run this."""
    from triton.backends.intel.compiler import XPUBackend
    monkeypatch.setattr(XPUBackend, "arch_to_impl", {})
    monkeypatch.setenv("TRITON_INTEL_DEVICE_ARCH", device_arch)
    backend = XPUBackend(_target())
    assert backend.properties["has_predicated_io"] == (predicated and not backend.properties["is_lts"])


@pytest.mark.skipif(not is_xpu(), reason="Predicated I/O is specific to the XPU backend")
def test_predicated_io_target_property_wins(monkeypatch):
    """A target that reports the property explicitly overrides the PTL default."""
    from triton.backends.intel.compiler import XPUBackend
    monkeypatch.setattr(XPUBackend, "arch_to_impl", {})
    monkeypatch.setenv("TRITON_INTEL_DEVICE_ARCH", "ptl_h")
    assert XPUBackend(_target(has_predicated_io=True)).properties["has_predicated_io"]


@triton.jit
def _concat_bias_silu(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK: tl.constexpr):
    """Channels last, 384 channels: out[:, :256] = in_ptr0, out[:, 256:] = silu(in_ptr1 + in_ptr2).
    Reduced from an Inductor kernel (YOLO11, torch.compile without freezing). The masked loads index before the start
    of in_ptr1 and in_ptr2 on the lanes they mask off."""
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)
    xmask = xindex < xnumel
    x0 = xindex % 384
    x1 = xindex // 384
    lo = x0 < 128
    mid = (x0 >= 128) & (x0 < 256)
    hi = x0 >= 256
    a_lo = tl.load(in_ptr0 + (256 * x1 + x0), lo & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    a_mid = tl.load(in_ptr0 + (128 + 256 * x1 + ((-128) + x0)), mid & xmask, eviction_policy='evict_last',
                    other=0.0).to(tl.float32)
    b = tl.load(in_ptr1 + (128 * x1 + ((-256) + x0)), hi & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    bias = tl.load(in_ptr2 + ((-256) + x0), hi & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    x = (b + bias).to(tl.float32)
    silu = (x / (libdevice.exp(-x) + tl.full([1], 1.0, tl.float32))).to(tl.float32)
    silu = tl.where(hi, silu, tl.full(silu.shape, 0.0, silu.dtype))
    tl.store(out_ptr0 + xindex, tl.where(lo, a_lo, tl.where(mid, a_mid, silu)), xmask)


@pytest.mark.skipif(not is_xpu(), reason="Predicated I/O is specific to the XPU backend")
def test_masked_loads_with_exp_repeated(device):
    """On PTL with predicated I/O this returned wrong results and then reset the engine within 1000 launches
    (5 of 5 runs on a Core Ultra 7 355); it passes with the branch-on-mask lowering."""
    torch.manual_seed(0)
    a = torch.randn(400 * 256, device=device, dtype=torch.float16)
    b = torch.randn(400 * 128, device=device, dtype=torch.float16)
    bias = torch.randn(128, device=device, dtype=torch.float16)
    out = torch.empty(400 * 384, device=device, dtype=torch.float16)
    ref = torch.cat([a.view(400, 256).float(), torch.nn.functional.silu(b.view(400, 128).float() + bias.float())],
                    1).reshape(-1)
    for _ in range(1000):
        _concat_bias_silu[(triton.cdiv(out.numel(), 1024), )](a, b, bias, out, out.numel(), XBLOCK=1024, num_warps=4)
        # One launch at a time, as Inductor's autotuner runs it; queued back to back it did not fault.
        torch.xpu.synchronize()
    torch.testing.assert_close(out.float(), ref, atol=2e-3, rtol=2e-3)
