// Potionmaster UI. Backend: Tauri commands in src-tauri (pm = compiler/pm_cli.py in the bundled Python).
const { $, h, sfx, toast, invoke, listen, burst, scramble, store, sleep } = CRT;
const PRESETS = [
  ['Qwen3-0.6B', 'Qwen/Qwen3-0.6B'], ['SmolLM2-135M', 'HuggingFaceTB/SmolLM2-135M'], ['Llama-3.2-1B', 'unsloth/Llama-3.2-1B-Instruct'],
  ['Gemma-3-1B', 'unsloth/gemma-3-1b-it'], ['Granite MoE', 'ibm-granite/granite-3.1-1b-a400m-instruct'],
  ['Granite-4-H', 'ibm-granite/granite-4.0-h-1b'], ['Qwen3-30B MoE', 'Qwen/Qwen3-30B-A3B'],
];
const opt = { fmt: 'w4', ctx: '8192', kv: 'bf16' };
let plan = null, compiling = false, paths = {};
const compares = store.get('compares', []);

// ---------------- the cauldron: procedural pixel scene, heat 0 (idle) .. 1 (compiling)
function cauldron(cv) {
  const c = cv.getContext('2d'), W = cv.width, H = cv.height, G = CRT.GREENS;
  let heat = .15, bubbles = [], steam = [], t = 0;
  const px = (x, y, col, w = 1, hh = 1) => { c.fillStyle = col; c.fillRect(x | 0, y | 0, w, hh); };
  function frame() {
    t++;
    c.clearRect(0, 0, W, H);
    const cx = W / 2, top = 34, rim = 30;
    for (let i = 0; i < 26 * (.4 + heat); i++) {                         // fire tongues
      const x = cx - 22 + Math.random() * 44, hgt = 3 + Math.random() * 10 * (.5 + heat);
      for (let y = 0; y < hgt; y++) px(x, H - 4 - y, y > hgt * .6 ? G[2] : y > hgt * .3 ? G[3] : G[4]);
    }
    px(cx - 26, H - 4, G[1], 52, 2);                                     // logs
    for (let y = 0; y < 26; y++) {                                       // pot body (round bottom)
      const half = Math.round(Math.sqrt(Math.max(0, 1 - Math.pow((y - 4) / 24, 2))) * rim);
      px(cx - half, top + y, '#000', half * 2, 1); px(cx - half, top + y, G[1]); px(cx + half - 1, top + y, G[1]);
      if (y > 18) px(cx - half + 2, top + y, G[0], half * 2 - 4, 1);
    }
    px(cx - rim - 3, top - 2, G[2], (rim + 3) * 2, 3); px(cx - rim - 3, top - 2, G[4], (rim + 3) * 2, 1);   // rim
    for (let y = 2; y < 9; y++) { const half = Math.round(Math.sqrt(Math.max(0, 1 - Math.pow((y - 4) / 24, 2))) * rim) - 2; px(cx - half, top + y, y < 4 ? G[2] : G[1], half * 2, 1); }   // brew
    const wob = Math.sin(t / 8) * 1.2;                                   // liquid surface
    for (let x = -rim + 2; x < rim - 2; x++) px(cx + x, top + 1 + Math.round(Math.sin((x + t / 2) / 4) * .8 * (1 + heat) + wob * (x / rim)), G[3]);
    if (Math.random() < .12 + heat * .6) bubbles.push({ x: cx - rim + 6 + Math.random() * (rim * 2 - 12), y: top + 6, r: Math.random() < .3 ? 2 : 1, v: .3 + Math.random() * .5, c: Math.random() < .4 ? CRT.ACCENTS[(Math.random() * 5) | 0] : null });
    bubbles = bubbles.filter(b => {
      b.y -= b.v; b.x += Math.sin(b.y / 3) * .2;
      if (b.y < top - 1) { if (Math.random() < .5) { steam.push({ x: b.x, y: top - 4, life: 40 }); if (heat > .5 && Math.random() < .2) sfx.bubble(); } return false; }
      px(b.x, b.y, b.c || G[4], b.r, b.r); return true;
    });
    if (Math.random() < heat * .3) steam.push({ x: cx - 20 + Math.random() * 40, y: top - 4, life: 50 });
    steam = steam.filter(s => { s.y -= .35; s.x += Math.sin((s.life + t) / 6) * .3; s.life--; if (s.life % 2) px(s.x, s.y, s.life > 25 ? G[2] : G[1]); return s.life > 0; });
    requestAnimationFrame(frame);
  }
  frame();
  return { heat: v => heat = v };
}
const pots = [cauldron($('#cauldron')), cauldron($('#cauldron2'))];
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
for (const [label, id] of PRESETS) $('#presets').append(h('button', { class: 'chip', onclick: () => { model.value = id; $('#suggest').classList.remove('on'); } }, label));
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
const short = hw => hw.startsWith('ZCU102') ? 'ZCU102 FPGA' : hw.includes('aggressive') ? 'Snape chip (aggr.)' : 'Snape chip';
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
  burst($('#cauldron'), 50); sfx.ok();
}
$('#plan').addEventListener('click', async () => {
  const m = model.value.trim(); if (!m) return toast('type a model id first', true);
  store.set('model', m); $('#suggest').classList.remove('on');
  $('#plan').disabled = true; heat(.7); status(`planning ${m} ...`); $('#hero-title').textContent = 'Brewing...';
  try {
    plan = await invoke('pm', { args: ['plan', m, '--fmt', opt.fmt, '--ctx', opt.ctx, ...(opt.kv === 'kv8' ? ['--kv8'] : [])] });
    showPlan(plan); status(`planned ${m}`);
  } catch (e) { $('#hero').classList.add('glitch'); setTimeout(() => $('#hero').classList.remove('glitch'), 300); $('#hero-title').textContent = 'The potion fizzled'; toast(String(e), true); status('error'); }
  finally { $('#plan').disabled = false; heat(compiling ? 1 : .15); }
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
      const fill = h('div', { class: 'fill ' + (r.hw.startsWith('ZCU') ? '' : r.hw.includes('aggr') ? 'sky' : 'pink') }); setTimeout(() => fill.style.width = `${Math.max(2, Math.log10(Math.max(1, r.tok_s)) / 5 * 100)}%`, 50);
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
  finally { compiling = false; $('#c-go').disabled = false; $('#c-bar').classList.remove('busy'); heat(.15); }
});

// ---------------- shelf
async function shelf() {
  const list = $('#shelf-list'); list.replaceChildren(h('div', { class: 'faint cursor' }, 'reading the shelf'));
  try {
    const imgs = await invoke('pm', { args: ['images'] });
    list.replaceChildren();
    if (!imgs.length) list.append(h('div', { class: 'faint' }, 'no images yet: compile one in the Cauldron'));
    for (const [i, m] of imgs.entries()) {
      const row = h('div', { class: 'img-row', style: `animation:pagein 240ms steps(4) ${i * 50}ms both` },
        h('span', { class: 'hot' }, '[#]'), h('div', {}, h('div', {}, m.file), h('div', { class: 'faint' }, m.when)), h('span', { class: 'dim' }, `${m.mb} MB`),
        h('div', { class: 'row' }, h('button', { class: 'btn', onclick: () => invoke('open_spinner', { image: `${paths.images}/${m.file}` }).catch(e => toast(String(e), true)) }, 'Spin'),
          h('button', { class: 'btn', onclick: async () => { if (!confirm(`Delete ${m.file}?`)) return; await invoke('delete_image', { file: m.file }).catch(e => toast(String(e), true)); shelf(); } }, 'Del')));
      list.append(row);
    }
  } catch (e) { list.replaceChildren(h('div', { class: 'bad' }, String(e))); }
}
$('#shelf-refresh').addEventListener('click', shelf);
$('#shelf-open').addEventListener('click', () => invoke('open_path', { path: paths.images }).catch(e => toast(String(e), true)));

// ---------------- start
(async () => {
  await CRT.init({ title: 'POTIONMASTER', logo: 'potionmaster', theme: 'amber', bootLines: [
    'SNAPE ALCHEMY BIOS v1.0   (c) the SNAPE project', '', 'CPU ........ host OK', 'MEMORY ..... 640K should be enough  OK',
    'PYTHON ..... private env, not your global one  OK', 'CAULDRON ... lit', 'LOADING SPELLBOOK: llama qwen3 gemma3 granite-moe granite-4-h', ''] });
  try { paths = await invoke('paths'); $('#shelf-dir').textContent = paths.images; } catch (e) { $('#shelf-dir').textContent = String(e); }
  model.focus();
})();
