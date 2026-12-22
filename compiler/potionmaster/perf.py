"""snape-perf: cycle-level performance model of Snape running a compiled image.

Executes the real per-token program (same decoder as the reference machine, registers and control flow only,
no arithmetic) and charges each instruction its cycles on a configurable machine: memory bytes over the port it
uses, first-access latency, MAC-array rate, VPU width and pipeline depth, issue cost, per-layer sync. With
`overlap=True` units run concurrently under a scratchpad scoreboard (256-word pages), in program order.

All hardware numbers are parameters. ZCU102 values are datasheet-level until Phase 0 measures them; chip values
follow sim/mpu_fit.py "conservative" (8 dies x 16 TB/s, sync 0.25 us x 2 + 0.10 us per layer).
"""
from dataclasses import dataclass, replace

import numpy as np

from .formats import QK, cdiv, row_bytes, kv_stride, W4, W8, W16, FP32
from .isa import Op, decode, sext32
from .build import KV_BASE
R_EXP = 11   # decoder.R_EXP: expert base register (data-dependent address)

MASK64 = (1 << 64) - 1
PAGE = 256


@dataclass(frozen=True)
class HW:
    name: str
    f_hz: float                # core clock
    w_bw: float                # bytes/s, weight memory (PS DDR via HP0-3 on ZCU102)
    kv_bw: float               # bytes/s, KV/state memory (PL DDR on ZCU102)
    mac_bpc: float             # weight bytes/cycle the MAC array can consume
    vpu_lanes: int = 16
    vpu_lat: int = 12          # VPU pipeline depth (cycles from issue to result)
    red_lat: int = 4           # extra cycles for a reduction tree
    mem_lat: int = 150         # cycles to first beat of a DRAM stream
    issue: int = 1             # sequencer cycles per instruction
    prefetch: bool = True      # back-to-back stream ops hide the next one's DRAM latency
    overlap: bool = False      # stream engine and VPU run concurrently (scoreboard)
    decoupled: bool = False    # run-ahead stream engine: every address not computed from data (all weights, KV,
                               # state) is prefetched into staging SRAM; only data-dependent fetches (MoE experts,
                               # known after top-k) pay DRAM latency, once per routing decision (k experts in parallel)
    layer_sync_s: float = 0.0  # seconds charged at each layer MARK (multi-die all-reduce + layer overhead)


ZCU102 = HW('ZCU102 (250 MHz, PS DDR 16 GB/s x0.85, PL DDR 4.8 GB/s x0.8)', f_hz=250e6, w_bw=16e9 * 0.85,
            kv_bw=4.8e9 * 0.8, mac_bpc=64, vpu_lanes=16, vpu_lat=12, mem_lat=150)
# FPGA targets for planning. The RTL is vendor-neutral SystemVerilog (Xilinx primitives only behind `ifdef SYNTHESIS`
# in the shell); clocks and DDR figures are modelled from datasheet-level numbers, not measured. key -> HW
FPGAS = {
    'zynqmp': replace(ZCU102, name='Zynq UltraScale+ (AMD Vivado) 250 MHz, DDR4 16 GB/s'),
    'versal': HW('Versal AI Edge (AMD Vivado) 400 MHz, LPDDR4 34 GB/s', f_hz=400e6, w_bw=34e9 * 0.8, kv_bw=34e9 * 0.8 * .25, mac_bpc=64, mem_lat=180),
    'kintex7': HW('Kintex-7 (AMD Vivado) 200 MHz, DDR3 12.8 GB/s', f_hz=200e6, w_bw=12.8e9 * 0.8, kv_bw=12.8e9 * 0.8 * .25, mac_bpc=64, mem_lat=150),
    'artix7': HW('Artix-7 (AMD Vivado, free) 150 MHz, DDR3 3.2 GB/s', f_hz=150e6, w_bw=3.2e9 * 0.8, kv_bw=3.2e9 * 0.8 * .25, mac_bpc=64, mem_lat=120),
    'agilex7': HW('Agilex 7 (Intel Quartus) 400 MHz, DDR4 25.6 GB/s', f_hz=400e6, w_bw=25.6e9 * 0.8, kv_bw=25.6e9 * 0.8 * .25, mac_bpc=64, mem_lat=180),
    'cyclone10': HW('Cyclone 10 GX (Intel Quartus) 200 MHz, DDR3 6.4 GB/s', f_hz=200e6, w_bw=6.4e9 * 0.8, kv_bw=6.4e9 * 0.8 * .25, mac_bpc=64, mem_lat=140),
    'ecp5': HW('Lattice ECP5 (open: Yosys + nextpnr) 80 MHz, DDR3 1.6 GB/s', f_hz=80e6, w_bw=1.6e9 * 0.8, kv_bw=1.6e9 * 0.8 * .25, mac_bpc=64, mem_lat=100),
    'gowin': HW('Gowin GW5A (open: Yosys + nextpnr) 100 MHz, DDR3 3.2 GB/s', f_hz=100e6, w_bw=3.2e9 * 0.8, kv_bw=3.2e9 * 0.8 * .25, mac_bpc=64, mem_lat=110),
}
# shortcut: single-DDR boards share one memory between weights and KV; modelled as 1/4 of it for KV, refine per board

CHIP = HW('Snape chip (1 GHz, 8 dies x 16 TB/s x0.8, conservative)', f_hz=1e9, w_bw=128e12 * 0.8,
          kv_bw=128e12 * 0.8, mac_bpc=128e12 / 1e9, vpu_lanes=4096, vpu_lat=12, mem_lat=60,
          layer_sync_s=2 * 0.25e-6)   # 2 all-reduces/layer; mpu_fit's +0.10 us "layer overhead" is now modelled per op
CHIP_AGGR = replace(CHIP, name='Snape chip (1 GHz, 8 dies x 32 TB/s x0.8, aggressive)', w_bw=256e12 * 0.8,
                    kv_bw=256e12 * 0.8, mac_bpc=256e12 / 1e9, layer_sync_s=2 * 0.10e-6)

UNIT = {}
for o in Op:
    UNIT[o] = 'S' if Op.GEMV <= o <= Op.STSCAN else 'V' if o >= Op.VADD else 'C'


def program(image):
    """Decode the program words from the image's weight region."""
    base, blob = image.regions[0]
    off = image.prog_base - base
    n = image.meta['n_instr']
    return [decode(blob[off + 16 * i: off + 16 * i + 16]) for i in range(n)]


def token_cycles(image, hw, pos, prog=None):
    """Cycles for one token at position `pos`, with a per-class breakdown {name: cycles on the critical path}."""
    prog = prog or program(image)
    r = [0] * 16
    for k, v in image.regs.items():
        r[k] = v & MASK64
    r[1], r[2] = pos, 0
    R = lambda i: 0 if i == 0 else r[i]
    unit_free = {'S': 0.0, 'V': 0.0, 'C': 0.0}
    wr = np.zeros(1 << 18 >> 8, np.float64)      # page -> time its last write completes
    rd = np.zeros_like(wr)                       # page -> time its last read completes
    t_issue, last_stream_end, routing_pending = 0.0, -1.0, False
    busy = {}
    pc = 0
    f = hw.f_hz
    while True:
        i = prog[pc]
        pc += 1
        op = i.op
        if op == Op.HALT:
            break
        fmt = (i.flags >> 2) & 3
        u = UNIT[op]
        reads, writes, cyc, cls = [], [], 0.0, op.name
        if op == Op.GEMV:
            rows, cols = (i.c if i.flags & 16 else R(i.ra) + i.c), i.aux * QK   # flags 16 = SCALE (ra = word addr)
            nbytes = rows * row_bytes(fmt, cols)
            cyc = max(nbytes / (hw.w_bw / f), nbytes / hw.mac_bpc) + cols / hw.vpu_lanes
            reads, writes = [(i.b, cols)], [(i.a, 2 if i.flags & 2 else rows)]
            cls = 'GEMV ' + {W4: 'W4', W8: 'W8', W16: 'W16'}[fmt]
        elif op in (Op.KVDOT, Op.KVAXPY):
            n, hd, g = R(i.ra) + i.c, (i.aux & 0xFF) * QK, ((i.aux >> 8) & 15) + 1
            ns = cdiv(n, 16) * 16
            cyc = n * kv_stride(hd, fmt) / (hw.kv_bw / f)          # one K/V read for all g heads
            reads = [(i.b, g * hd if op == Op.KVDOT else g * ns)]
            writes = [(i.a, g * ns if op == Op.KVDOT else g * hd)]
            cls = 'KV read'
        elif op == Op.STSCAN:   # one read + one write of every head's state
            rows, cols, heads = (i.aux & 0xFF) * 16, (i.aux >> 8) * 16, i.flags
            cyc = heads * rows * cols * 4 * 2 / (hw.kv_bw / f)
            reads, writes, cls = [(i.b, heads * rows), (i.c, 2 * cols)], [(i.a, heads * rows)], 'SSM state'
        elif op == Op.KVSTORE:
            cyc = kv_stride((i.aux & 0xFF) * QK, fmt) / (hw.kv_bw / f)
            reads, cls = [(i.b, i.aux * QK)], 'KV write'
        elif op in (Op.STDOT, Op.STUPD):
            rows, cols = (i.aux & 0xFF) * 16, (i.aux >> 8) * 16
            nbytes = rows * cols * 4 * (2 if op == Op.STUPD else 1)
            cyc = nbytes / (hw.kv_bw / f)
            reads = [(i.b, rows if op == Op.STUPD else cols)] + ([(i.c, cols), (i.a, 1)] if op == Op.STUPD else [])
            writes = [] if op == Op.STUPD else [(i.a, rows)]
            cls = 'SSM state'
        elif op in (Op.LOADROW, Op.STOREROW):
            n = R(i.ra) + i.c
            addr = R(i.rb) + i.imm
            nbytes = row_bytes(fmt if op == Op.LOADROW else FP32, n)
            cyc = nbytes / ((hw.kv_bw if addr >= KV_BASE else hw.w_bw) / f)
            (writes if op == Op.LOADROW else reads).append((i.a if op == Op.LOADROW else i.b, n))
            cls = 'row load/store'
        elif u == 'V' and op >= Op.VNORM:   # fused, row-batched: rows x passes over n, one pipeline fill
            n, rows = R(i.ra) + (i.imm & 0x3FFFF), max(i.aux, 1)
            passes = {Op.VNORM: 2, Op.VSOFTMAX: 3, Op.VROPE: 1, Op.VSWIGLU: 1, Op.VGEGLU: 1}[op]
            st = cdiv(n, 16) * 16 if op == Op.VSOFTMAX else n
            cyc = rows * passes * cdiv(max(n, 1), hw.vpu_lanes) + hw.vpu_lat + \
                (hw.red_lat * passes if op in (Op.VNORM, Op.VSOFTMAX) else 0)
            reads = [(i.b, rows * st)] + ([(i.c, n)] if op in (Op.VNORM, Op.VSWIGLU, Op.VGEGLU) else [])
            if op == Op.VROPE:
                reads = [(i.a, rows * n), (i.b, 2 * n)]
            writes, cls = [(i.a, rows * st)], 'VPU'
        elif u == 'V':
            n = R(i.ra) + (i.imm & 0x3FFFF)
            cyc = cdiv(max(n, 1), hw.vpu_lanes) + hw.vpu_lat
            if op in (Op.VSUM, Op.VMAX, Op.VTOPK):
                cyc += hw.red_lat
            reads = [(i.b, n)] + ([(i.c, n)] if op in (Op.VADD, Op.VMUL, Op.VGATHER) else
                                  [(i.c, 2)] if op == Op.VCLAMP else [(i.c, 1)] if op == Op.VSCALE else [])
            outn = 1 if op in (Op.VSUM, Op.VMAX) else 2 * i.aux if op == Op.VTOPK else n
            writes = [(i.a, outn)]
            cls = 'VPU'
        else:   # scalar / control
            sx = sext32(i.imm)
            set_ = lambda v: r.__setitem__(i.ra, v & MASK64) if i.ra else None
            if op == Op.LI: set_(sx)
            elif op == Op.ADDI: set_(R(i.rb) + sx)
            elif op == Op.ADD: set_(R(i.rb) + R(i.c & 15))
            elif op == Op.MUL: set_(R(i.rb) * R(i.c & 15))
            elif op == Op.SHL: set_(R(i.rb) << (i.imm & 63))
            elif op == Op.ANDI: set_(R(i.rb) & (sx & MASK64))
            elif op == Op.MINI: set_(min(R(i.rb), sx & MASK64))
            elif op == Op.LDS: set_(0); reads = [(i.a, 1)]     # expert ids: every expert costs the same
            elif op == Op.LOOP:
                set_(R(i.ra) - 1)
                if R(i.ra):
                    pc = i.imm
            elif op == Op.BNZ and R(i.ra):
                pc = i.imm
            elif op == Op.MARK and hw.layer_sync_s:
                cyc, cls = hw.layer_sync_s * f, 'layer sync'
            cyc = max(cyc, 1)
            cls = cls if cls == 'layer sync' else 'scalar'
        # ---- schedule
        pages = lambda rng: slice(rng[0] // PAGE, (rng[0] + max(rng[1], 1) - 1) // PAGE + 1)
        ready = t_issue
        for rg in reads:
            ready = max(ready, wr[pages(rg)].max())
        for rg in writes:
            ready = max(ready, wr[pages(rg)].max(), rd[pages(rg)].max())
        if op == Op.VTOPK:
            routing_pending = True
        if u == 'S':
            if hw.decoupled:
                if i.rb == R_EXP and routing_pending:   # first fetch after routing: all k experts in flight
                    cyc += hw.mem_lat
                    routing_pending = False
            elif not (hw.prefetch and abs(unit_free['S'] - ready) < 1 and last_stream_end >= 0):
                cyc += hw.mem_lat                    # DRAM latency not hidden by a back-to-back stream
        barrier = cls == 'layer sync'   # a die-to-die all-reduce: nothing proceeds until it completes
        start = max(ready, unit_free[u]) if hw.overlap and not barrier else max(ready, *unit_free.values())
        end = start + cyc
        unit_free[u] = end
        if barrier:
            unit_free = dict.fromkeys(unit_free, end)
            wr[:] = np.maximum(wr, end)
        if u == 'S':
            last_stream_end = end
        for rg in reads:
            s = pages(rg); rd[s] = np.maximum(rd[s], end)
        for rg in writes:
            wr[pages(rg)] = end
        if barrier or not hw.overlap:
            t_issue = end
        elif hw.decoupled:   # per-unit instruction queues: dispatch never waits for a stalled unit (deep queues)
            t_issue += hw.issue
        else:                # single in-order issue: a stalled instruction blocks everything behind it
            t_issue = start + hw.issue
        busy[cls] = busy.get(cls, 0.0) + cyc
    total = max(unit_free.values())
    return total, busy


def report(image, hws, positions=(0, 255, 1023), label=''):
    prog = program(image)
    out = []
    for hw in hws:
        for pos in positions:
            if pos >= image.meta['ctx']:
                continue
            cyc, busy = token_cycles(image, hw, pos, prog)
            out.append((hw, pos, cyc, busy))
            tops = sorted(busy.items(), key=lambda kv: -kv[1])[:5]
            print(f'{label:<22} {hw.name[:48]:<48} pos {pos:>5}: {hw.f_hz / cyc:>9,.0f} tok/s  '
                  + '  '.join(f'{k} {100 * v / sum(busy.values()):.0f}%' for k, v in tops))
    return out
