// SNAPE shared runtime for every app and the site: CRT effects, boot sequence, 8-bit sounds, pixel sprites,
// sparks, toasts and the Tauri bridge. No dependencies; load after crt.css.
const CRT = (() => {
  const store = {
    get: (k, d) => { try { const v = localStorage.getItem('snape.' + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
    set: (k, v) => { try { localStorage.setItem('snape.' + k, JSON.stringify(v)); } catch {} },
  };
  const $ = (s, el = document) => el.querySelector(s);
  const h = (tag, attrs = {}, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) k.startsWith('on') ? e.addEventListener(k.slice(2), v) : k === 'class' ? e.className = v : e.setAttribute(k, v);
    for (const k of kids.flat()) e.append(k instanceof Node ? k : document.createTextNode(k));
    return e;
  };
  const sleep = ms => new Promise(r => setTimeout(r, ms));

  // ---------------- 8-bit sound: square/triangle/noise voices from WebAudio, no files
  let ac = null, muted = store.get('mute', false);
  const audio = () => (ac = ac || new (window.AudioContext || window.webkitAudioContext)());
  function tone(f, dur = .06, type = 'square', vol = .05, when = 0, slide = 0) {
    if (muted) return;
    try {
      const a = audio(), t = a.currentTime + when, o = a.createOscillator(), g = a.createGain();
      o.type = type; o.frequency.setValueAtTime(f, t);
      if (slide) o.frequency.exponentialRampToValueAtTime(Math.max(30, f + slide), t + dur);
      g.gain.setValueAtTime(vol, t); g.gain.exponentialRampToValueAtTime(.0001, t + dur);
      o.connect(g).connect(a.destination); o.start(t); o.stop(t + dur + .02);
    } catch {}
  }
  function noise(dur = .08, vol = .04, when = 0) {
    if (muted) return;
    try {
      const a = audio(), n = Math.floor(a.sampleRate * dur), b = a.createBuffer(1, n, a.sampleRate), d = b.getChannelData(0);
      for (let i = 0; i < n; i++) d[i] = (Math.random() * 2 - 1) * (1 - i / n);
      const s = a.createBufferSource(), g = a.createGain(); s.buffer = b; g.gain.value = vol;
      s.connect(g).connect(a.destination); s.start(a.currentTime + when);
    } catch {}
  }
  const sfx = {
    hover: () => tone(1800, .015, 'square', .012),
    click: () => { tone(660, .035, 'square', .04); tone(990, .03, 'square', .025, .03); },
    key: () => tone(220 + Math.random() * 90, .012, 'square', .02),
    ok: () => [523, 659, 784, 1047].forEach((f, i) => tone(f, .09, 'square', .045, i * .075)),
    bad: () => { tone(160, .18, 'sawtooth', .05, 0, -60); tone(120, .2, 'square', .03, .12, -40); },
    boot: () => { noise(.35, .05); [262, 330, 392, 523, 659].forEach((f, i) => tone(f, .12, 'triangle', .06, .25 + i * .08)); },
    blip: () => tone(1320, .03, 'triangle', .04),
    bubble: () => tone(300 + Math.random() * 500, .05, 'sine', .03, 0, 300),
    off: () => tone(880, .35, 'sine', .05, 0, -840),
  };

  // ---------------- pixel sprites from art.json; mode 'green' maps every colour to a phosphor shade by brightness
  let ART = null;
  const GREENS = ['#0a3016', '#11602a', '#22c24c', '#39ff6a', '#d8ffe2'];
  async function art() { return ART || (ART = await (await fetch('shared/art.json')).json()); }
  function shade(hex) {
    const n = parseInt(hex.slice(1), 16), l = (.3 * (n >> 16) + .59 * (n >> 8 & 255) + .11 * (n & 255)) / 255;
    return GREENS[Math.min(4, Math.floor(l * 5.2))];
  }
  async function sprite(name, scale = 6, mode = 'color', extra = {}) {
    const s = (await art())[name], rows = s.rows, w = Math.max(...rows.map(r => r.length)), H = rows.length;
    const c = h('canvas', { class: 'px', width: w * scale, height: H * scale, 'aria-hidden': 'true' });
    const ctx = c.getContext('2d'), pal = { ...s.palette, ...extra };
    const cells = [];
    rows.forEach((r, y) => [...r].forEach((ch, x) => ch !== '.' && cells.push([x, y, mode === 'green' ? shade(pal[ch]) : pal[ch]])));
    c.paint = (n = cells.length) => { ctx.clearRect(0, 0, c.width, c.height); for (let i = 0; i < n; i++) { const [x, y, col] = cells[i]; ctx.fillStyle = col; ctx.fillRect(x * scale, y * scale, scale, scale); } };
    c.reveal = async (ms = 900) => {         // pixels land in random (dithered) order
      for (let i = cells.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [cells[i], cells[j]] = [cells[j], cells[i]]; }
      const t0 = performance.now();
      await new Promise(done => { const step = t => { const k = Math.min(1, (t - t0) / ms); c.paint(Math.floor(k * cells.length)); k < 1 ? requestAnimationFrame(step) : done(); }; requestAnimationFrame(step); });
    };
    c.paint();
    return c;
  }

  // ---------------- sparks: pixel particles bursting from an element (compile done, message sent, ...)
  let sparkCv, sparks = [];
  function sparkLoop() {
    const ctx = sparkCv.getContext('2d'); ctx.clearRect(0, 0, sparkCv.width, sparkCv.height);
    sparks = sparks.filter(p => (p.life -= 1) > 0);
    for (const p of sparks) { p.x += p.vx; p.y += p.vy; p.vy += .12; ctx.fillStyle = p.c; ctx.globalAlpha = Math.min(1, p.life / 30); ctx.fillRect(Math.round(p.x / 3) * 3, Math.round(p.y / 3) * 3, p.s, p.s); }
    ctx.globalAlpha = 1;
    if (sparks.length) requestAnimationFrame(sparkLoop);
  }
  function burst(el, n = 40) {
    if (store.get('fx', true) === false || !sparkCv) return;
    const r = el.getBoundingClientRect(), live = sparks.length;
    for (let i = 0; i < n; i++) sparks.push({ x: r.left + r.width / 2, y: r.top + r.height / 2, vx: (Math.random() - .5) * 7, vy: -Math.random() * 6 - 1,
                                              life: 40 + Math.random() * 40, s: Math.random() < .3 ? 6 : 3, c: GREENS[2 + Math.floor(Math.random() * 3)] });
    if (!live) requestAnimationFrame(sparkLoop);
  }

  // ---------------- text: typewriter and scramble-in
  async function type(el, text, ms = 18, sound = true) {
    el.textContent = '';
    for (const ch of text) { el.textContent += ch; if (sound && ch !== ' ' && Math.random() < .5) sfx.key(); await sleep(ch === '\n' ? ms * 6 : ms); }
  }
  function scramble(el, text, ms = 400) {
    const glyphs = '#%&@$*+=<>/\\|01', t0 = performance.now();
    const step = t => {
      const k = Math.min(1, (t - t0) / ms), n = Math.floor(k * text.length);
      el.textContent = text.slice(0, n) + [...text.slice(n)].map(c => c === ' ' ? ' ' : glyphs[Math.floor(Math.random() * glyphs.length)]).join('');
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  function toast(msg, bad = false) {
    const t = h('div', { class: 'toast' + (bad ? ' bad' : ''), role: bad ? 'alert' : 'status' }, (bad ? '! ' : '> ') + msg);
    $('#toasts').append(t); (bad ? sfx.bad : sfx.blip)();
    setTimeout(() => t.remove(), bad ? 9000 : 4000);
  }

  // ---------------- boot sequence: BIOS lines, logo pixel reveal, then the app; any key or click skips
  async function boot(lines, logoName, title) {
    const b = h('div', { id: 'boot', role: 'presentation' }), pre = h('pre', { style: 'margin:0;font:inherit;white-space:pre-wrap' }), skip = h('div', { class: 'skip' }, 'press any key');
    b.append(pre, skip); document.body.append(b);
    let skipped = false;
    const end = () => { skipped = true; };
    addEventListener('keydown', end, { once: true }); b.addEventListener('click', end, { once: true });
    sfx.boot();
    const logo = await sprite(logoName, 10, 'green'); logo.className = 'px logo'; logo.paint(0); b.append(logo);
    for (const l of lines) { if (skipped) break; const s = h('div'); pre.append(s); await type(s, l, 9, true); await sleep(60); }
    if (!skipped) await logo.reveal(800); else logo.paint();
    if (!skipped) { const t = h('div', { class: 'big t', style: 'margin-top:18px;animation:pulse 1.6s infinite' }); pre.append(t); scramble(t, title, 500); await sleep(900); }
    b.classList.add('gone'); sfx.ok(); await sleep(400); b.remove();
  }

  // ---------------- page chrome: fx overlays, toggles, sounds on every button
  async function init({ title, logo, bootLines, onClose }) {
    document.documentElement.dataset.fx = store.get('fx', true) ? 'on' : 'off';
    document.body.append(h('div', { class: 'fx flick' }), h('div', { class: 'fx roll' }), h('div', { class: 'fx scan' }), h('div', { class: 'fx mask' }), h('div', { class: 'fx vig' }),
                         sparkCv = h('canvas', { id: 'sparks' }), h('div', { id: 'toasts', 'aria-live': 'polite' }));
    const fit = () => { sparkCv.width = innerWidth; sparkCv.height = innerHeight; }; fit(); addEventListener('resize', fit);
    document.addEventListener('pointerover', e => e.target.closest?.('.btn,.chip') && !e.target.closest('.btn,.chip').contains(e.relatedTarget) && sfx.hover());
    document.addEventListener('click', e => e.target.closest?.('.btn,.chip,.tog') && sfx.click());
    const fx = $('#tog-fx'), snd = $('#tog-snd');
    const paint = () => { fx && fx.classList.toggle('on', store.get('fx', true)); snd && snd.classList.toggle('on', !muted); };
    fx && fx.addEventListener('click', () => { store.set('fx', !store.get('fx', true)); document.documentElement.dataset.fx = store.get('fx', true) ? 'on' : 'off'; paint(); });
    snd && snd.addEventListener('click', () => { muted = !muted; store.set('mute', muted); paint(); });
    paint();
    if (logo && $('#logo')) $('#logo').replaceWith(Object.assign(await sprite(logo, 3, 'color'), { id: 'logo' }));
    let once = false; try { once = sessionStorage.getItem('snape.booted') === '1'; sessionStorage.setItem('snape.booted', '1'); } catch {}
    if (bootLines && !once && store.get('bootAnim', true)) await boot(bootLines, logo, title);
    if (onClose) addEventListener('beforeunload', onClose);
  }

  // ---------------- Tauri bridge (absent on the website)
  const tauri = window.__TAURI__;
  const invoke = (cmd, args) => tauri ? tauri.core.invoke(cmd, args) : Promise.reject(new Error('not running inside the app'));
  const listen = (ev, fn) => tauri ? tauri.event.listen(ev, e => fn(e.payload)) : Promise.resolve(() => {});
  async function powerOff() { sfx.off(); $('#screen')?.classList.add('off'); await sleep(450); }

  return { store, $, h, sleep, sfx, sprite, art, burst, type, scramble, toast, boot, init, invoke, listen, powerOff, GREENS, tauri };
})();
