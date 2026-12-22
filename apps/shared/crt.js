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
  function pal() {   // the active theme's five phosphor shades, dark to white-hot
    const cs = getComputedStyle(document.documentElement);
    const v = ['--g4', '--g3', '--g2', '--g', '--hi'].map(k => cs.getPropertyValue(k).trim());
    if (v.every(Boolean)) GREENS.splice(0, 5, ...v);
    return GREENS;
  }
  const ACCENTS = ['#ff5fd2', '#5fb8ff', '#ffd23a', '#b6ff3a', '#ff8a2a'];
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
                                              life: 40 + Math.random() * 40, s: Math.random() < .3 ? 6 : 3, c: Math.random() < .35 ? ACCENTS[Math.floor(Math.random() * 5)] : GREENS[2 + Math.floor(Math.random() * 3)] });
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

  // ---------------- interactive text: letters jump and change colour under the pointer; [data-scramble] re-scrambles on hover
  function letters(el) {
    if (el.dataset.lettered) return; el.dataset.lettered = '1';
    const text = el.textContent; el.textContent = '';
    const wrap = h('span', { class: 'letters', 'aria-label': text });
    for (const ch of text) { const s = h('span', { 'aria-hidden': 'true' }, ch === ' ' ? '\u00a0' : ch); wrap.append(s); }
    el.append(wrap);
    wrap.addEventListener('pointermove', e => {
      const t = e.target.closest('.letters > span'); if (!t || t.classList.contains('up')) return;
      t.classList.add('up'); t.style.color = ACCENTS[Math.floor(Math.random() * ACCENTS.length)]; sfx.key();
      setTimeout(() => { t.classList.remove('up'); t.style.color = ''; }, 260);
    });
  }
  function hoverScramble(el) {
    const text = el.textContent; let busy = false;
    el.addEventListener('pointerenter', () => { if (busy) return; busy = true; scramble(el, text, 260); setTimeout(() => busy = false, 300); });
  }
  // ---------------- pointer effects: spotlight, click ripple, 3D tilt, magnetic buttons
  function pointerFx() {
    const spot = h('div', { id: 'spot' }); document.body.prepend(spot);
    addEventListener('pointermove', e => {
      document.documentElement.style.setProperty('--mx', e.clientX + 'px'); document.documentElement.style.setProperty('--my', e.clientY + 'px');
      const t = e.target.closest?.('.tilt');
      if (t) { const r = t.getBoundingClientRect(); t.style.setProperty('--ry', ((e.clientX - r.left) / r.width - .5) * 10 + 'deg'); t.style.setProperty('--rx', -((e.clientY - r.top) / r.height - .5) * 10 + 'deg'); }
      const m = e.target.closest?.('.btn');
      if (m) { const r = m.getBoundingClientRect(); m.style.translate = `${((e.clientX - r.left) / r.width - .5) * 6}px ${((e.clientY - r.top) / r.height - .5) * 4}px`; }
    }, { passive: true });
    document.addEventListener('pointerout', e => {
      const t = e.target.closest?.('.tilt'); if (t && !t.contains(e.relatedTarget)) { t.style.setProperty('--rx', '0deg'); t.style.setProperty('--ry', '0deg'); }
      const m = e.target.closest?.('.btn'); if (m && !m.contains(e.relatedTarget)) m.style.translate = '';
    });
    addEventListener('pointerdown', e => {
      if (store.get('fx', true) === false) return;
      const r = h('div', { class: 'ripple', style: `left:${e.clientX}px;top:${e.clientY}px;border-color:${ACCENTS[Math.floor(Math.random() * 5)]}` });
      document.body.append(r); setTimeout(() => r.remove(), 400);
    });
  }
  // ---------------- focus: open any panel big over a blurred page (Esc or click outside closes)
  function focus(panel) {
    if ($('#focus')) return;
    const ph = document.createComment('focus'), ov = h('div', { id: 'focus', role: 'dialog', 'aria-modal': 'true' });
    panel.replaceWith(ph); ov.append(panel); document.body.append(ov); sfx.blip();
    const x = h('button', { class: 'tog on close', 'aria-label': 'close' }, 'ESC X'); panel.append(x);
    const close = () => { x.remove(); ph.replaceWith(panel); ov.remove(); removeEventListener('keydown', key); sfx.click(); };
    const key = e => e.key === 'Escape' && close();
    x.addEventListener('click', close); ov.addEventListener('click', e => e.target === ov && close()); addEventListener('keydown', key);
  }
  function zoomable(root = document) {
    for (const f of root.querySelectorAll('.frame[data-zoom]')) {
      if (f.querySelector(':scope > .expand')) continue;
      const b = h('button', { class: 'expand', title: 'open big' }, '[+]');
      b.addEventListener('click', e => { e.stopPropagation(); if (!f.closest('#focus')) focus(f); });
      f.append(b);
    }
  }
  // page switch origin: the wipe starts where you clicked
  function wipeFrom(e, page) { if (e && page) { page.style.setProperty('--ox', e.clientX + 'px'); page.style.setProperty('--oy', e.clientY - page.getBoundingClientRect().top + 'px'); } }

  // ---------------- page chrome: fx overlays, toggles, sounds on every button
  async function init({ title, logo, bootLines, onClose, theme }) {
    document.documentElement.dataset.fx = store.get('fx', true) ? 'on' : 'off';
    if (theme) document.documentElement.dataset.theme = theme;
    pal(); pointerFx();
    document.querySelectorAll('h1, h2.fxt, .fxt').forEach(letters);
    document.querySelectorAll('[data-scramble]').forEach(hoverScramble);
    zoomable();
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

  return { store, $, h, sleep, sfx, sprite, art, burst, type, scramble, toast, boot, init, invoke, listen, powerOff, GREENS, ACCENTS, pal, letters, hoverScramble, focus, zoomable, wipeFrom, tauri };
})();
