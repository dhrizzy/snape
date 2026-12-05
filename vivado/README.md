# Vivado (ZCU102 / XCZU9EG-2FFVB1156E)

Everything Vivado needs lives here; shared RTL stays in `../rtl` and is referenced, not copied.

| Folder | Contents |
|---|---|
| `src/` | FPGA-only HDL: top level, AXI wrappers, clocking, PS/PL glue |
| `constraints/` | `.xdc` pin, clock and timing constraints |
| `tb/` | Vivado xsim testbenches (system-level; unit tests are cocotb in `../tb`) |
| `scripts/` | Tcl to create the project, block design and run synth/impl in batch mode |
| `ip/` | Generated IP configurations (`.xci`) kept under version control |
| `build/` | Generated Vivado project, runs, bitstreams, reports (**gitignored**) |

Vivado runs on a workstation (not this PC): 2026.1 at `[local path]` (part xczu9eg-ffvb1156-2-e and ZCU102 board files 3.3/3.4 present). Builds run in batch mode from `scripts/`.
