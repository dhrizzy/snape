"""Simulator choice for every cocotb test: Verilator by default (compiled, much faster), Icarus with SIM=icarus.

    runner = sim_runner()      # drop-in for cocotb_tools.runner.get_runner(...)
"""
import os
from cocotb_tools.runner import get_runner

SIM = os.environ.get('SIM', 'verilator')
# lint is the job of the RTL review, not the testbench build; --timing for the cocotb-driven clocks
VERILATOR_ARGS = ['--timing', '-Wno-fatal', '-Wno-lint', '-Wno-style', '-Wno-MULTIDRIVEN', '-Wno-UNOPTFLAT', '-O3',
                  '--x-assign', 'unique', '--x-initial', 'unique']


class _Runner:
    def __init__(self):
        self.r = get_runner(SIM)

    def build(self, **kw):
        if SIM == 'verilator':
            kw['build_args'] = list(kw.get('build_args', [])) + VERILATOR_ARGS
            kw['build_dir'] = str(kw.get('build_dir', 'sim_build')) + '_vl'
        return self.r.build(**kw)

    def test(self, **kw):
        return self.r.test(**kw)


def sim_runner():
    return _Runner()
