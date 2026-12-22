// Potionmaster UI. Backend: Tauri commands in src-tauri, which call the potion crate (the Rust compiler) directly.
const { $, h, sfx, toast, invoke, listen, burst, scramble, store, sleep } = CRT;
const opt = { fmt: 'w4', ctx: '8192', kv: 'bf16', fpga: store.get('fpga', 'zynqmp') };
let plan = null, compiling = false, paths = {};
const compares = store.get('compares', []);

// ---------------- the cauldron: the pixel sprite from art.json; fire and bubbles only while something brews
function cauldron(cv) {
  const c = cv.getContext('2d'), W = cv.width, H = cv.height;
  let heat = 0, bubbles = [], steam = [], t = 0, spr = null;
  CRT.art().then(a => spr = a.cauldron);
  const px = (x, y, col) => { c.fillStyle = col; c.fillRect(x | 0, y | 0, 1, 1); };
  function frame() {
    t++; c.clearRect(0, 0, W, H);
    const G = CRT.GREENS, A = CRT.ACCENTS, ox = 4, oy = 11;
    if (spr) spr.rows.forEach((r, y) => [...r].forEach((ch, x) => ch !== '.' && px(ox + x, oy + y, ch === 'L' && heat > .1 && (x + t / 3 | 0) % 7 === 0 ? spr.palette.l : spr.palette[ch])));
    if (heat > .05) {   // flames lick the pot's base (rows 27-29, right under the legs)
      for (let x = 10; x < 22; x++) if (Math.random() < heat * .8) { const hh = 1 + (Math.random() * 3 * heat | 0); for (let y = 0; y < hh; y++) px(x, H - 1 - y, y === hh - 1 ? A[2] : A[4]); }
      if (Math.random() < heat * .5) bubbles.push({ x: ox + 4 + (Math.random() * 16 | 0), y: oy + 2, c: Math.random() < .5 ? A[(Math.random() * 5) | 0] : spr?.palette.l || G[4] });
      if (Math.random() < heat * .15) steam.push({ x: ox + 6 + (Math.random() * 12 | 0), y: oy - 1, life: 24 });
    }
    bubbles = bubbles.filter(b => { b.y -= .5; if (b.y < oy - 1) { if (heat > .5 && Math.random() < .15) sfx.bubble(); return false; } px(b.x, b.y, b.c); return true; });
    steam = steam.filter(s => { s.y -= .25; s.x += Math.sin((s.life + t) / 4) * .3; s.life--; if (s.life % 2) px(s.x, s.y, s.life > 12 ? G[2] : G[1]); return s.life > 0 && s.y > 0; });
    requestAnimationFrame(frame);
  }
  frame();
  return { heat: v => heat = v };
}
const pots = [cauldron($('#cauldron')), cauldron($('#cauldron2'))];   // both start cold
const heat = v => pots.forEach(p => p.heat(v));

// ---------------- tabs and chip groups
function tab(name, e) {
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('on', t.dataset.tab === name));
  document.querySelectorAll('.page').forEach(p => { const on = (p.dataset.page || p.id) === name; if (on) CRT.wipeFrom(e, p); p.classList.toggle('on', on); });
  if (name === 'shelf') shelf();
  if (name === 'compare') drawCompare();
}
document.querySelectorAll('.tab').forEach(t => t.addEventListener('click', e => tab(t.dataset.tab, e)));
addEventListener('keydown', e => { if (e.altKey || e.ctrlKey || e.target.closest('input,textarea')) return; const n = '1234'.indexOf(e.key); if (n >= 0) tab(['lab', 'compare', 'cauldron', 'shelf'][n]); });
document.querySelectorAll('[data-group]').forEach(g => g.addEventListener('click', e => {
  const b = e.target.closest('.chip'); if (!b) return;
  g.querySelectorAll('.chip').forEach(x => x.classList.toggle('on', x === b)); opt[g.dataset.group] = b.dataset.v;
}));
const model = $('#model');
model.value = store.get('model', 'Qwen/Qwen3-0.6B');

// HuggingFace model search as you type (debounced); arrows + enter pick a suggestion
let st = 0, sel = -1;
model.addEventListener('input', () => {
  clearTimeout(st); const q = model.value.trim(); sel = -1;
  if (q.length < 3) return $('#suggest').classList.remove('on');
  st = setTimeout(async () => {
    try {
      const r = await (await fetch(`https://huggingface.co/api/models?search=${encodeURIComponent(q)}&pipeline_tag=text-generation&sort=downloads&limit=8`)).json();
      const box = $('#suggest'); box.replaceChildren(...r.map(m => h('div', { role: 'option', onclick: () => { model.value = m.id; box.classList.remove('on'); } }, m.id)));
      box.classList.toggle('on', r.length > 0);
    } catch {}
  }, 300);
});
model.addEventListener('keydown', e => {
  const items = [...$('#suggest').children]; if (!items.length || !$('#suggest').classList.contains('on')) { if (e.key === 'Enter') $('#plan').click(); return; }
  if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); sel = (sel + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length; items.forEach((x, i) => x.classList.toggle('sel', i === sel)); sfx.hover(); }
  if (e.key === 'Enter') { if (sel >= 0) { model.value = items[sel].textContent; $('#suggest').classList.remove('on'); } else $('#plan').click(); }
  if (e.key === 'Escape') $('#suggest').classList.remove('on');
});

// ---------------- plan
const status = s => { $('#status').textContent = s; };
function countUp(el, to, dec = 0) {
  const t0 = performance.now(), d = 700;
  const step = t => { const k = Math.min(1, (t - t0) / d); el.textContent = (to * (1 - Math.pow(1 - k, 3))).toLocaleString(undefined, { maximumFractionDigits: dec, minimumFractionDigits: dec }); if (k < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step);
}
const short = hw => !hw.startsWith('Snape chip') ? hw.split(' (')[0] : hw.includes('aggressive') ? 'Snape chip (aggr.)' : 'Snape chip';
function blocks(tok, n = 40) {
  const lit = Math.max(1, Math.round(Math.log10(Math.max(1, tok)) / 5 * n)), b = h('div', { class: 'blocks' });
  for (let i = 0; i < n; i++) b.append(h('i'));
  [...b.children].forEach((x, i) => i < lit && setTimeout(() => { x.classList.add('lit'); if (i % 6 === 0) sfx.key(); }, 300 + i * 22));
  return b;
}
function showPlan(p) {
  $('#stats').hidden = $('#speed').hidden = false;
  scramble($('#hero-title'), p.model.split('/').pop(), 500);
  $('#hero-sub').textContent = `${p.fmt.toUpperCase()} weights, ${Number(p.ctx).toLocaleString()} context, planned in ${p.secs}s.`;
  countUp($('#s-gb'), p.weight_gb, 2); countUp($('#s-instr'), p.instr); p.kv_mb == null ? $('#s-kv').textContent = '-' : countUp($('#s-kv'), p.kv_mb, 1);
  $('#s-fam').textContent = p.family; $('#s-shape').textContent = `${p.layers} layers x ${p.hidden}` + (p.experts ? `, ${p.experts} experts` : '');
  const rows = $('#speed-rows'); rows.replaceChildren();
  const byHw = {}; for (const r of p.perf) (byHw[r.hw] = byHw[r.hw] || []).push(r);
  for (const [hw, rs] of Object.entries(byHw)) {
    const first = rs[0], last = rs[rs.length - 1], val = h('div', { class: 'val' });
    rows.append(h('div', { class: 'hwrow' }, h('div', { class: 'name', title: hw }, short(hw)), blocks(first.tok_s), val),
                h('div', { class: 'busy' }, `pos ${first.pos}: ` + Object.entries(first.busy).map(([k, v]) => `${k} ${v}%`).join(' | ') +
                  (rs.length > 1 ? `   ->   ${last.tok_s.toLocaleString()} tok/s at pos ${last.pos}` : '')));
    countUp(val, first.tok_s, first.tok_s < 100 ? 1 : 0);
  }
  $('#tocompare').disabled = $('#tocompile').disabled = false;
  $('#browser').hidden = true; $('#hero-sub').append(' ', h('button', { class: 'chip', onclick: () => { $('#browser').hidden = false; } }, 'browse models'));
  burst($('#cauldron'), 50); sfx.ok();
}
$('#plan').addEventListener('click', async () => {
  const m = normModel(model.value); model.value = m; if (!m) return toast('type a model id, paste a link or pick a folder', true);
  store.set('model', m); $('#suggest').classList.remove('on');
  $('#plan').disabled = true; heat(.7); status(`planning ${m} ...`); $('#hero-title').textContent = 'Brewing...';
  try {
    plan = await invoke('pm', { args: ['plan', m, '--fmt', opt.fmt, '--ctx', opt.ctx, '--fpga', opt.fpga, ...(opt.kv === 'kv8' ? ['--kv8'] : [])] });
    showPlan(plan); status(`planned ${m}`);
  } catch (e) { $('#hero').classList.add('glitch'); setTimeout(() => $('#hero').classList.remove('glitch'), 300); $('#hero-title').textContent = 'The potion fizzled'; toast(String(e), true); status('error'); }
  finally { $('#plan').disabled = false; heat(compiling ? 1 : 0); }
});

// ---------------- compare
$('#tocompare').addEventListener('click', () => {
  if (!plan) return;
  compares.unshift(plan); compares.splice(8); store.set('compares', compares); toast(`added ${plan.model.split('/').pop()} to Compare`);
});
$('#cmp-clear').addEventListener('click', () => { compares.length = 0; store.set('compares', compares); drawCompare(); });
function drawCompare() {
  const box = $('#cmp'); box.replaceChildren();
  if (!compares.length) return box.append(h('div', { class: 'faint' }, 'nothing to compare yet: plan a model, then press + Compare'));
  for (const p of compares) {
    const bars = h('div', { class: 'bars' });
    for (const r of p.perf.filter(r => r.pos === 0)) {
      const fill = h('div', { class: 'fill ' + (!r.hw.startsWith('Snape chip') ? '' : r.hw.includes('aggr') ? 'sky' : 'pink') }); setTimeout(() => fill.style.width = `${Math.max(2, Math.log10(Math.max(1, r.tok_s)) / 5 * 100)}%`, 50);
      bars.append(h('div', { class: 'cmp-bar' }, h('span', { class: 'dim' }, short(r.hw)), h('div', {}, fill), h('span', { class: 'hot' }, `${r.tok_s.toLocaleString()} t/s`)));
    }
    box.append(h('div', { class: 'cmp-row' }, h('div', {}, h('div', { class: 'hot' }, p.model.split('/').pop()),
      h('div', { class: 'dim' }, `${p.fmt.toUpperCase()} | ${p.weight_gb} GB | ${p.instr} instr | ctx ${p.ctx}`)), bars));
  }
}

// ---------------- compile (the cauldron page)
$('#tocompile').addEventListener('click', () => { tab('cauldron'); $('#c-title').textContent = plan.model; $('#c-sub').textContent = `${plan.fmt.toUpperCase()} weights, chat context ${Math.min(Number(plan.ctx), 2048)}. The checkpoint downloads once (cached), then Potionmaster packs the image.`; $('#c-go').disabled = false; });
const log = s => { const l = $('#c-log'); l.textContent += s + '\n'; l.scrollTop = l.scrollHeight; };
listen('pm-progress', p => {
  const bar = $('#c-bar');
  if (p.progress === 'compiling') { bar.classList.add('busy'); log('> packing weights and writing the program ...'); return; }
  bar.classList.remove('busy'); bar.firstElementChild.style.width = p.total ? `${100 * p.done / p.total}%` : '50%';
  status(`downloading ${p.progress}: ${(p.done / 1e6).toFixed(0)} / ${(p.total / 1e6).toFixed(0)} MB`);
});
$('#c-go').addEventListener('click', async () => {
  if (!plan || compiling) return;
  compiling = true; $('#c-go').disabled = true; $('#c-spin').hidden = true; heat(1); $('#c-log').textContent = '';
  const ctx = Math.min(Number(plan.ctx), 2048);
  log(`> compile ${plan.model} ${plan.fmt} ctx=${ctx}`);
  try {   // shortcut: chat images capped at 2K context (KV memory on the reference machine); raise once the board runs
    const r = await invoke('pm', { args: ['compile', plan.model, '--fmt', plan.fmt, '--ctx', String(ctx)] });
    log(`> done: ${r.file} (${r.mb} MB, ${r.instr} instr/token, ${r.secs}s)`); $('#c-bar').firstElementChild.style.width = '100%';
    $('#c-title').textContent = 'Potion ready!'; burst($('#cauldron2'), 120); sfx.ok(); toast(`compiled ${r.file}`);
    $('#c-spin').hidden = false; $('#c-spin').onclick = () => invoke('open_spinner', { image: `${paths.images}/${r.file}` }).catch(e => toast(String(e), true));
    status('ready');
  } catch (e) { log('! ' + e); $('#c-title').textContent = 'The potion exploded'; toast(String(e), true); status('error'); }
  finally { compiling = false; $('#c-go').disabled = false; $('#c-bar').classList.remove('busy'); heat(0); }
});

// ---------------- shelf
const extraDirs = store.get('shelfDirs', []);
function drawDirs() {
  $('#shelf-dirs').replaceChildren(...[paths.images, ...extraDirs].map((d, i) => h('div', { class: 'dir-row' }, h('span', { title: d }, (i ? '+ ' : '* ') + d),
    h('button', { class: 'btn', onclick: () => invoke('open_path', { path: d }).catch(e => toast(String(e), true)) }, 'Open'),
    i ? h('button', { class: 'btn', onclick: () => { extraDirs.splice(i - 1, 1); store.set('shelfDirs', extraDirs); shelf(); } }, 'Remove') : h('span'))));
}
$('#shelf-add').addEventListener('click', async () => {
  try { const p = await invoke('pick_folder'); if (p && p !== paths.images && !extraDirs.includes(p)) { extraDirs.push(p); store.set('shelfDirs', extraDirs); shelf(); } } catch (e) { toast(String(e), true); }
});
async function shelf() {
  drawDirs();
  const list = $('#shelf-list'); list.replaceChildren(h('div', { class: 'faint cursor' }, 'reading the shelf'));
  try {
    const imgs = [];
    for (const d of [paths.images, ...extraDirs]) {
      try { imgs.push(...(await invoke('pm', { args: ['images', d] }))); } catch (e) { toast(`${d}: ${e}`, true); }
    }
    list.replaceChildren();
    if (!imgs.length) list.append(h('div', { class: 'faint' }, 'no images yet: compile one in the Cauldron, or add a folder that has some'));
    for (const [i, m] of imgs.entries()) {
      const row = h('div', { class: 'img-row', style: `animation:pagein 240ms steps(4) ${i * 50}ms both` },
        h('span', { class: 'hot' }, '[#]'), h('div', {}, h('div', {}, m.file), h('div', { class: 'faint' }, typeof m.when === 'number' ? new Date(m.when * 1000).toLocaleString() : m.when)), h('span', { class: 'dim' }, `${m.mb} MB`),
        h('div', { class: 'row' }, h('button', { class: 'btn', onclick: () => invoke('open_spinner', { image: m.path }).catch(e => toast(String(e), true)) }, 'Spin'),
          h('button', { class: 'btn', onclick: async () => { if (!confirm(`Delete ${m.file}?`)) return; await invoke('delete_image', { path: m.path }).catch(e => toast(String(e), true)); shelf(); } }, 'Del')));
      list.append(row);
    }
  } catch (e) { list.replaceChildren(h('div', { class: 'bad' }, String(e))); }
}
$('#shelf-refresh').addEventListener('click', shelf);

// ---------------- any model: HuggingFace browser, pasted links, local folders
const SUPPORTED = ['llama', 'qwen3', 'qwen3_moe', 'gemma3', 'gemma3_text', 'granite', 'granitemoe', 'granitemoehybrid'];
function normModel(v) {
  v = v.trim(); const m = v.match(/huggingface\.co\/([^/\s]+\/[^/\s?#]+)/); return m ? m[1] : v;
}
let bq = 0;
async function browse() {
  const sort = opt.sort || 'downloads', q = $('#q').value.trim(), my = ++bq, box = $('#cards');
  box.replaceChildren(h('div', { class: 'faint cursor' }, 'asking huggingface'));
  try {
    const r = await (await fetch(`https://huggingface.co/api/models?pipeline_tag=text-generation&library=safetensors&limit=40&sort=${sort === 'trending' ? 'trendingScore' : sort}&direction=-1${q ? '&search=' + encodeURIComponent(q) : ''}`)).json();
    if (my !== bq) return;
    const usable = r.filter(m => !/gguf|awq|gptq|exl2|mlx/i.test(m.id));   // safetensors checkpoints only
    box.replaceChildren(...usable.map((m, i) => {
      const fam = (m.tags || []).find(t => SUPPORTED.includes(t));
      return h('button', { class: 'mcard', style: `animation-delay:${i * 25}ms`, title: fam ? 'supported family' : 'family unknown until planned', onclick: () => { model.value = m.id; $('#plan').click(); } },
        h('div', { class: 'id' }, m.id), h('div', { class: 'meta' }, h('span', { class: 'fam' + (fam ? '' : ' no') }, fam || '?'),
          `${(m.downloads || 0).toLocaleString()} dl  \u2665 ${(m.likes || 0).toLocaleString()}`));
    }));
    if (!usable.length) box.replaceChildren(h('div', { class: 'faint' }, 'nothing found: type any id in the model box, it can still be planned'));
  } catch { box.replaceChildren(h('div', { class: 'faint' }, 'offline: type an id or open a local folder')); }
}
document.querySelector('[data-group=sort]').addEventListener('click', e => { const b = e.target.closest('.chip'); if (b) { opt.sort = b.dataset.v; browse(); } });
let qt = 0; $('#q').addEventListener('input', () => { clearTimeout(qt); qt = setTimeout(browse, 300); });
$('#folder').addEventListener('click', async () => { try { const p = await invoke('pick_folder'); if (p) { model.value = p; toast('local checkpoint: ' + p.split(/[\\/]/).pop()); } } catch (e) { toast(String(e), true); } });
async function fpgas() {
  let list = []; try { list = await invoke('pm', { args: ['fpgas'] }); } catch { list = [{ key: 'zynqmp', name: 'Zynq UltraScale+ (AMD Vivado)', open: false }]; }
  for (const f of list) {
    const b = h('button', { class: 'chip' + (f.key === opt.fpga ? ' on' : ''), 'data-v': f.key, title: f.name }, f.name.split(' (')[0]);
    (f.open ? $('#fpga-open') : $('#fpga-vendor')).append(b);
  }
  document.querySelectorAll('[data-group=fpga]').forEach(g => g.addEventListener('click', e => {
    const b = e.target.closest('.chip'); if (!b) return;
    document.querySelectorAll('[data-group=fpga] .chip').forEach(x => x.classList.toggle('on', x === b)); opt.fpga = b.dataset.v; store.set('fpga', opt.fpga);
  }));
}

// ---------------- start
(async () => {
  await CRT.init({ title: 'POTIONMASTER', logo: 'potionmaster', theme: 'amber', bootLines: [
    'SNAPE ALCHEMY BIOS v1.0   (c) the SNAPE project', '', 'CPU ........ host OK', 'MEMORY ..... 640K should be enough  OK',
    'COMPILER ... potion (Rust), no Python needed  OK', 'CAULDRON ... lit', 'LOADING SPELLBOOK: llama qwen3 gemma3 granite-moe granite-4-h', ''] });
  try { paths = await invoke('paths'); } catch (e) { toast(String(e), true); }
  fpgas(); browse();
  model.focus();
})();
