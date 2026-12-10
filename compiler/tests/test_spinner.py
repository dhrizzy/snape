"""Spinner: .snp image round-trip and the greedy token loop on the reference device."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'spinner'))
from spinner import save_image, load_image, generate, RefDev   # noqa: E402
from potionmaster.decoder import compile_decoder               # noqa: E402
from potionmaster.ref import Machine                           # noqa: E402
from test_decoder import CFG, random_weights                    # noqa: E402


def test_snp_roundtrip_and_generate(tmp_path):
    img = compile_decoder(CFG, random_weights(CFG), 16, lm_argmax=True)
    p = tmp_path / 'm.snp.npz'
    save_image(img, p)
    back = load_image(p)
    assert back.prog_base == img.prog_base and back.regs == img.regs
    assert [(b, bytes(d)) for b, d in back.regions] == [(b, bytes(d)) for b, d in img.regions]
    prompt = [17, 404, 999]
    out, _ = generate(RefDev(), back, prompt, 4)
    m, want, t = Machine(img), [], None
    for pos in range(len(prompt) + 3):          # same loop by hand on the original image
        t = m.run(prompt[pos] if pos < len(prompt) else t, pos)[0]
        if pos >= len(prompt) - 1:
            want.append(int(t))
    assert out == want
