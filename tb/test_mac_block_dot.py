"""cocotb test: mac_block_dot vs a Python reference of the GGML Q4_0 x Q8_0 integer block dot.
Run: python tb/test_mac_block_dot.py   (needs env.ps1 tools on PATH)
"""
import random
from collections import deque
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

LATENCY = 2


def ref_block_dot(wbytes, xq):
    """GGML packing: byte j low nibble -> element j, high nibble -> element j+16; value = q - 8."""
    w = [0] * 32
    for j, b in enumerate(wbytes):
        w[j], w[j + 16] = (b & 0xF) - 8, (b >> 4) - 8
    return sum(a * b for a, b in zip(w, xq))


def pack(wbytes, xq):
    return (int.from_bytes(bytes(wbytes), "little"),
            int.from_bytes(bytes(v & 0xFF for v in xq), "little"))


def vectors(rng, n):
    edge = [([0x00] * 16, [-127] * 32),   # all weights -8, x = -127: max positive
            ([0x00] * 16, [127] * 32),    # max negative
            ([0xFF] * 16, [127] * 32),    # all weights +7
            ([0x88] * 16, [rng.randint(-127, 127) for _ in range(32)])]  # all weights 0
    return edge + [([rng.randrange(256) for _ in range(16)], [rng.randint(-127, 127) for _ in range(32)])
                   for _ in range(n)]


@cocotb.test()
async def random_and_edge_blocks(dut):
    cocotb.start_soon(Clock(dut.clk, 4, unit="ns").start())
    dut.rst_n.value = 0; dut.in_valid.value = 0
    await RisingEdge(dut.clk); await RisingEdge(dut.clk)
    dut.rst_n.value = 1

    rng, expected, checked = random.Random(1), deque(), 0
    stim = vectors(rng, 2000)
    for i in range(len(stim) + LATENCY + 1):
        if i < len(stim):
            w, x = stim[i]
            dut.w_q4.value, dut.x_q8.value = pack(w, x)
            valid = rng.random() < 0.9 or i == 0   # bubbles exercise the valid pipe
            dut.in_valid.value = int(valid)
            if valid: expected.append(ref_block_dot(w, x))
        else:
            dut.in_valid.value = 0
        await RisingEdge(dut.clk)
        await cocotb.triggers.ReadOnly()
        if dut.out_valid.value:
            got = dut.sum.value.to_signed()
            want = expected.popleft()
            assert got == want, f"block {checked}: got {got}, want {want}"
            checked += 1
        await cocotb.triggers.NextTimeStep()
    assert not expected and checked > 1500, f"checked {checked}, left {len(expected)}"
    dut._log.info(f"{checked} blocks matched the reference exactly")


def test_mac_block_dot():
    from cocotb_tools.runner import get_runner
    root = Path(__file__).resolve().parent.parent
    runner = get_runner("icarus")
    runner.build(sources=[root / "rtl" / "mac_block_dot.sv"], hdl_toplevel="mac_block_dot",
                 build_dir=root / "build" / "mac_block_dot", timescale=("1ns", "1ps"), always=True)
    runner.test(hdl_toplevel="mac_block_dot", test_module="test_mac_block_dot", test_dir=Path(__file__).parent)


if __name__ == "__main__":
    test_mac_block_dot()
