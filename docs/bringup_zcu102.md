# ZCU102 bring-up: real tokens on the board

Goal: run a compiled model on the FPGA, check every generated token against the bit-exact reference, and measure
cycles and tokens/s. Everything up to "on the board" runs on the laptop / PC; the board steps need someone at the
board (UART console + Ethernet).

## 1. Bitstream (laptop, Vivado 2026.1)

```
powershell vivado/scripts/preflight.ps1            # needs ~10 GB free RAM and no other Vivado
vivado -mode batch -source vivado/scripts/build_zcu102.tcl          # SNAPE_MHZ=<clock> to override 150 MHz
```

Outputs in `build/vivado/`: `snape_zcu102.xsa` (bitstream inside), `timing.rpt`, `utilization.rpt`, and the log lines
`SNAPE_SEG ... snape/s_axil/... <offset>` (the AXI-Lite register base, normally `0xA0000000`) and
`SNAPE_BUILD_DONE ... WNS <ns>`. WNS must be >= 0; otherwise rebuild with a lower `SNAPE_MHZ`.

Bitstream for Linux FPGA manager (`fpgautil`): `.bit.bin`, made with bootgen (ships with Vivado):

```
echo all: { build/vivado/snape_zcu102.runs/impl_1/snape_wrapper.bit } > build/vivado/snape.bif
bootgen -arch zynqmp -process_bitstream bin -image build/vivado/snape.bif -w
```

## 2. Model image (PC)

```
python compiler/pm_cli.py compile Qwen/Qwen3-0.6B --fmt w8 --ctx 512       # or the Potionmaster app
python spinner/spinner.py build/images/Qwen_Qwen3-0.6B_w8_ctx512.snp.npz --export qwen06
python -c "from transformers import AutoTokenizer as T; print(','.join(map(str, T.from_pretrained('Qwen/Qwen3-0.6B')('The capital of France is').input_ids)))"
```

Reference tokens for the same prompt (what the board must reproduce exactly):

```
python spinner/spinner.py build/images/Qwen_Qwen3-0.6B_w8_ctx512.snp.npz --tokens <ids> --n 16
```

## 3. Board

DDR layout: the ZCU102 has 2 GB at `0x0` and 2 GB at `0x8_0000_0000`. Boot Linux with `mem=2G` on the kernel
command line so it only uses the low 2 GB; the image goes to `0x8_0000_0000`, the KV cache to `0x8_6000_0000`.

**Path A (robust): our own boot files.** Build FSBL + PMU firmware from `snape_zcu102.xsa` (Vitis: new platform from
the XSA, "generate boot components"), then `bootgen` a BOOT.BIN with FSBL, PMUFW, the bitstream, ATF (`bl31.elf`) and
U-Boot from the ZCU102 BSP prebuilt images; use the BSP's `image.ub` / rootfs. The FSBL configures the PS-PL ports
and the PL clock for this design; no `--ps-setup` needed.

**Path B (quick): any ZCU102 Linux with FPGA manager** (e.g. the PetaLinux BSP prebuilt SD image):

```
scp -r snape.bit.bin qwen06 spinner/board.py root@<board>:/home/root/
# on the board
fpgautil -b snape.bit.bin
python3 board.py qwen06 --regs 0xA0000000 --img 0x800000000 --kv 0x860000000 \
        --tokens <ids> --n 16 --ps-setup --fclk <clock the build met>
```

`--ps-setup` sets the HP0-3 / HPC0 / HPM0_FPD port widths to 128-bit (the boot firmware of a generic image was built
for another design) and `--fclk` sets PL clock 0 from IOPLL. `board.py` needs only Python 3 (no numpy).

## 4. Pass criteria

- The token ids printed by `board.py` equal the reference tokens from step 2, position by position.
- Report: cycles/token and stall cycles (from the shell's counters), tok/s = fclk / cycles.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `TimeoutError ... status 0x2` | core still busy: clock not running (`--fclk`), bad PROG base, or an AXI port width mismatch (`--ps-setup`) |
| Bus error on `--regs` | wrong AXI-Lite base: use the `SNAPE_SEG` offset from the build log |
| Tokens differ from the reference | image not fully written (check the load size), KV window overlapping Linux memory (`mem=2G`), or timing (WNS < 0): rebuild slower |
