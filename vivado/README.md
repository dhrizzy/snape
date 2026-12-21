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

Needs Vivado 2026.1 with the xczu9eg-ffvb1156-2-e part and ZCU102 board files; the full build wants ~10 GB free RAM. Builds run in batch mode from `scripts/`.
