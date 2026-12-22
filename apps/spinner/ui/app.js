// Spinner UI: chat with a compiled SNAPE image. Backend: the spin crate (Rust engine) on a worker thread in src-tauri.
const { $, h, sfx, toast, invoke, listen, burst, store, sleep } = CRT;
const opt = { n: '128' };
let image = null, loaded = false, busy = false, live = null, times = [], mood = 'idle', mouth = 0, said = '';

// ---------------- animated Snape head: blink, look around while thinking, mouth moves while talking
const avatar = { cv: null, rows: null, pal: null, scale: 13 };
async function initAvatar() {
  const s = (await CRT.art()).snape;
  avatar.rows = s.rows; avatar.pal = s.palette;
  avatar.cv = h('canvas', { class: 'px', width: s.rows[0].length * avatar.scale, height: s.rows.length * avatar.scale, 'aria-hidden': 'true' });
  $('#avatar').append(avatar.cv);
  let t = 0;
  setInterval(() => { t++; drawAvatar(t); }, 90);
}
function drawAvatar(t) {
  const { cv, pal, scale } = avatar, c = cv.getContext('2d');
  let rows = avatar.rows.slice();
  // eyes are 'E' pixels, the mouth 'M': blink hides the eyes, thinking glances sideways, talking opens the mouth
  const blink = mood !== 'think' && t % 38 < 2, dx = mood === 'think' ? (Math.floor(t / 8) % 2 ? -1 : 1) : 0;
  rows = rows.map(r => {
    let o = blink ? r.replace(/E/g, 'S') : r;
    if (dx && !blink) { const a = [...o.replace(/E/g, 'S')]; [...r].forEach((ch, x) => { if (ch === 'E' && a[x + dx] === 'S') a[x + dx] = 'E'; }); o = a.join(''); }
    // each streamed token opens the mouth for a moment: 1 = small, 2 = wide
    return mood !== 'talk' || !mouth ? o : mouth === 1 ? o.replace(/M/g, 'B') : o.replace(/[Mm]/g, 'B');
  });
  c.clearRect(0, 0, cv.width, cv.height);
  rows.forEach((r, y) => [...r].forEach((ch, x) => { if (ch !== '.') { c.fillStyle = pal[ch] || '#000'; c.fillRect(x * scale, y * scale, scale, scale); } }));
}
const setMood = (m, label) => { mood = m; $('#mood').textContent = label; $('#said').classList.toggle('on', m === 'talk'); if (m !== 'talk') said = ''; };

// ---------------- chips
document.querySelectorAll('[data-group]').forEach(g => {
  g.querySelectorAll('.chip').forEach(x => x.classList.toggle('on', x.dataset.v === opt[g.dataset.group]));
  g.addEventListener('click', e => {
    const b = e.target.closest('.chip'); if (!b) return;
    g.querySelectorAll('.chip').forEach(x => x.classList.toggle('on', x === b)); opt[g.dataset.group] = b.dataset.v;
  });
});

// ---------------- images
function pick(path) {
  image = path;
  document.querySelectorAll('.img').forEach(b => b.classList.toggle('on', b.dataset.path === path));
  $('#load').disabled = false;
}
async function refresh() { send({ cmd: 'images' }); }
$('#refresh').addEventListener('click', refresh);
$('#browse').addEventListener('click', async () => { try { const p = await invoke('browse'); if (p) { pick(p); addImageButton(p); } } catch (e) { toast(String(e), true); } });
function addImageButton(path, mb) {
  if ([...document.querySelectorAll('.img')].some(b => b.dataset.path === path)) return;
  const name = path.split(/[\\/]/).pop().replace('.snp.npz', '');
  $('#images').append(h('button', { class: 'img', 'data-path': path, onclick: () => pick(path), title: path }, name + (mb ? `  (${mb} MB)` : '')));
}

// ---------------- backend events
const send = cmd => invoke('sp_send', { cmd }).catch(e => toast(String(e), true));
const logEl = () => $('#log');
function line(cls, text) { const d = h('div', { class: cls }, text); logEl().append(d); logEl().scrollTop = logEl().scrollHeight; return d; }
function enable() {
  $('#prompt').disabled = $('#send').disabled = !loaded || busy;
  $('#load').disabled = !image || busy;
  $('#pill').className = 'pill' + (loaded ? ' live' : ' dim');
}
function spark() {
  const cv = $('#spark'), c = cv.getContext('2d'), G = CRT.GREENS, W = cv.width, H = cv.height;
  c.clearRect(0, 0, W, H);
  const v = times.slice(-55), max = Math.max(...v, 1);
  v.forEach((ms, i) => { const hh = Math.max(2, Math.round((1 - ms / max) * (H - 4)) + 2); c.fillStyle = i === v.length - 1 ? G[4] : G[2]; c.fillRect(i * 4, H - hh, 3, hh); });
}
listen('sp', ev => {
  if (ev.images) { $('#images').replaceChildren(); ev.images.forEach(m => addImageButton(m.path, m.mb)); if (!ev.images.length) $('#images').append(h('div', { class: 'faint' }, 'no images: compile one in Potionmaster')); if (image) pick(image); }
  else if (ev.loaded) {
    loaded = true; busy = false; enable(); sfx.ok(); burst($('#avatar'), 60); setMood('idle', 'ready');
    $('#pill').textContent = `${ev.meta.hf || ev.loaded} | exact`; $('#ctx').textContent = `ctx 0 / ${ev.meta.ctx}`;
    line('sys', `* loaded ${ev.loaded} in ${ev.secs}s (${ev.meta.arch}, ${ev.meta.L} layers, bit-exact engine)`);
    $('#status').textContent = 'ready'; $('#prompt').focus();
  }
  else if (ev.tok !== undefined) {
    if (mood !== 'talk') setMood('talk', 'talking');
    mouth = ev.tok.trim() ? (mouth + 1) % 3 : 0;   // closed -> small -> wide, one step per token
    said = (said + ev.tok).replace(/\s+/g, ' ').slice(-48); $('#said').textContent = said;   // speech bubble: the words as he says them
    if (!live) live = line('bot live', '');
    live.append(h('span', { class: 'fresh', style: `--fc:${CRT.ACCENTS[ev.id % 5]}` }, ev.tok)); logEl().scrollTop = logEl().scrollHeight;   // each token lands hot, then cools
    const t = h('div', {}, h('b', {}, JSON.stringify(ev.tok).slice(1, -1) || ' '), h('span', { class: 'faint' }, `#${ev.id}`));
    $('#ticker').prepend(t); while ($('#ticker').children.length > 60) $('#ticker').lastChild.remove();
    if (Math.random() < .5) sfx.key();
  }
  else if (ev.xray) {   // what the MPU did for this reply: one bar per unit
    const x = ev.xray, gb = v => (v / 1e9).toFixed(2) + ' GB', k = v => v >= 1e6 ? (v / 1e6).toFixed(1) + 'M' : v >= 1e3 ? (v / 1e3).toFixed(1) + 'K' : String(v);
    const rows = [['instructions', x.instr, k(x.instr)], ['weights streamed', x.weight_bytes, gb(x.weight_bytes)], ['GEMV rows', x.gemv_rows, k(x.gemv_rows)],
                  ['VPU elements', x.vpu_elems, k(x.vpu_elems)], ['KV rows', x.kv_rows, k(x.kv_rows)], ['SSM state', x.state_bytes, gb(x.state_bytes)]];
    const max = Math.log10(Math.max(...rows.map(r => r[1]), 10));
    $('#xray').className = 'xray'; $('#xray').replaceChildren(h('div', { class: 'dim' }, `${x.tokens} tokens, ${x.layers} layer passes`),
      ...rows.map(([n, v, t], i) => h('div', { class: 'xr' }, h('span', {}, n), h('i', { style: `width:${v ? Math.max(4, 100 * Math.log10(v) / max) : 0}%;background:${CRT.ACCENTS[i % 5]}` }), h('b', {}, t))));
  }
  else if (ev.ms !== undefined) { times.push(ev.ms); $('#tps').textContent = (1000 / ev.ms).toFixed(1); spark(); }
  else if (ev.done !== undefined) {
    if (live) { live.classList.remove('live'); live = null; }
    line('meta', `  ${ev.tokens} tokens, ${ev.secs}s, ${ev.tok_s} tok/s`);
    $('#ctx').textContent = `ctx ${ev.pos} / ${$('#ctx').textContent.split('/ ')[1] || '?'}`;
    busy = false; enable(); setMood('idle', 'ready'); $('#status').textContent = 'ready'; $('#prompt').focus();
  }
  else if (ev.error) {
    if (live) { live.classList.remove('live'); live = null; }
    line('sys bad', '! ' + ev.error); toast(ev.error, true); busy = false; enable(); setMood('idle', 'hmm.'); $('#status').textContent = 'error';
    $('.log-frame').classList.add('glitch'); setTimeout(() => $('.log-frame').classList.remove('glitch'), 300);
  }
});
listen('open-image', p => { addImageButton(p); pick(p); toast('image from Potionmaster: press Load'); });

$('#load').addEventListener('click', () => {
  if (!image) return;
  busy = true; loaded = false; enable(); setMood('think', 'loading');
  $('#status').textContent = `loading ${image.split(/[\\/]/).pop()} ...`; line('sys', `* loading ${image.split(/[\\/]/).pop()} ...`);
  send({ cmd: 'load', image });
});
function go() {
  const text = $('#prompt').value; if (!text.trim() || !loaded || busy) return;
  busy = true; enable(); line('you', text); $('#prompt').value = ''; setMood('think', 'thinking');
  burst($('#send'), 25); $('#status').textContent = 'generating';
  send({ cmd: 'gen', text: (logEl().querySelector('.bot') ? '\n' : '') + text, n: Number(opt.n) });
}
$('#send').addEventListener('click', go);
$('#prompt').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); go(); } else if (e.key.length === 1) sfx.key(); });

(async () => {
  await CRT.init({ title: 'SPINNER', logo: 'spinner', theme: 'cyan', bootLines: [
    'SNAPE SPINNER v1.0', '', 'NPU ......... bit-exact reference machine, native Rust (board: soon)', 'KV CACHE .... cleared',
    'TOKENIZER ... standing by', 'ENGINE ...... spin (Rust)  OK', ''] });
  await initAvatar(); setMood('idle', 'zzz');
  refresh(); enable();
  try { const p = await invoke('startup_image'); if (p) { addImageButton(p); pick(p); } } catch {}
})();
