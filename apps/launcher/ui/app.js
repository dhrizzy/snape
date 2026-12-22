// SNAPE launcher UI: one card per app (install / update / start / remove), from the latest GitHub Release.
const { $, h, sfx, toast, invoke, listen, burst, type, sleep } = CRT;
const ABOUT = {
  Potionmaster: ['potionmaster', 'Brews HuggingFace models into SNAPE images: pick a model, see its speed on the FPGA and the chip, compare, compile.'],
  Spinner: ['spinner', 'Chats with compiled images on the bit-exact SNAPE reference machine or in fast mode (and on the ZCU102 board, soon).'],
};
let rel = null, st = null, working = {};

async function cards() {
  st = await invoke('status');
  const box = $('#cards'); box.replaceChildren();
  for (const a of st.apps) {
    const [logo, what] = ABOUT[a.name], r = rel?.apps.find(x => x.name === a.name);
    const newer = r?.url && a.installed && a.version !== rel.tag && a.version !== 'local';
    const bar = h('div', { class: 'bar', hidden: '' }, h('i'));
    const btns = h('div', { class: 'row' });
    const busy = working[a.name];
    if (a.installed) {
      btns.append(h('button', { class: 'btn main', disabled: busy ? '' : null, onclick: () => start(a.name) }, '\u25B6 Start'));
      if (newer) btns.append(h('button', { class: 'btn', onclick: () => install(a.name, r, bar) }, '\u21BB Update'));
      btns.append(h('button', { class: 'btn', onclick: () => remove(a.name) }, 'Remove'));
    } else {
      btns.append(h('button', { class: 'btn main', disabled: !r?.url || busy ? '' : null, onclick: () => install(a.name, r, bar) }, r?.size ? `\u2193 Install (${(r.size / 1e6).toFixed(0)} MB)` : '\u2193 Install'));
      btns.append(h('button', { class: 'btn', onclick: () => local(a.name) }, 'From file...'));
    }
    [...btns.querySelectorAll('[disabled]')].forEach(b => { if (b.getAttribute('disabled') === 'null') b.removeAttribute('disabled'); });
    const art = await CRT.sprite(logo, 6, 'color');
    box.append(h('div', { class: 'frame card tilt' + (a.installed ? ' hot rainbow' : '') }, h('span', { class: 'label' }, a.installed ? 'installed' : 'not installed'), art,
      h('div', { class: 'col', style: 'gap:0' }, h('h2', {}, a.name), h('div', { class: 'what' }, what),
        h('div', { class: 'ver faint' }, a.installed ? `version ${a.version || '?'}${newer ? `  ->  ${rel.tag} available` : ''}` : rel?.tag ? `latest ${rel.tag}` : 'no release found'),
        bar, btns)));
  }
}
listen('progress', p => {
  const card = [...document.querySelectorAll('.card')].find(c => c.querySelector('h2').textContent === p.app); if (!card) return;
  const bar = card.querySelector('.bar'); bar.hidden = false;
  if (p.phase === 'installing') { bar.classList.add('busy'); $('#status').textContent = `installing ${p.app} ...`; return; }
  bar.firstElementChild.style.width = p.total ? `${100 * p.done / p.total}%` : '40%';
  $('#status').textContent = `downloading ${p.app}: ${(p.done / 1e6).toFixed(0)} / ${(p.total / 1e6).toFixed(0)} MB`;
});
async function install(name, r, bar) {
  working[name] = true; bar.hidden = false; sfx.click();
  try { await invoke('install', { product: name, url: r.url, file: r.file, version: rel.tag }); sfx.ok(); toast(`${name} installed`); $('#status').textContent = `${name} installed`; }
  catch (e) { toast(String(e), true); $('#status').textContent = 'error'; }
  working[name] = false; await cards();
  const c = [...document.querySelectorAll('.card')].find(c => c.querySelector('h2').textContent === name); if (c) burst(c.querySelector('canvas'), 80);
}
async function local(name) {
  working[name] = true;
  try { if (await invoke('install_local', { product: name })) { sfx.ok(); toast(`${name} installed from file`); } } catch (e) { toast(String(e), true); }
  working[name] = false; cards();
}
async function start(name) {
  try { await invoke('launch', { product: name }); toast(`starting ${name}`); } catch (e) { toast(String(e), true); }
}
async function remove(name) {
  if (!confirm(`Remove ${name}? Your compiled images and model cache stay.`)) return;
  try { await invoke('uninstall', { product: name }); toast(`${name} removed`); } catch (e) { toast(String(e), true); }
  cards();
}

(async () => {
  await CRT.init({ title: 'SNAPE', logo: 'snape', theme: 'green', bootLines: [
    'SNAPE LAUNCHER v1.0', '', 'open NPU decode engine: RTL, compiler, quantiser, runtime', 'PROBING RELEASES ... ', ''] });
  type($('#intro'), 'pick an app. each one installs for you only, with its own private Python.', 16, false);
  await cards().catch(e => toast(String(e), true));
  try {
    rel = await invoke('latest');
    $('#rel').textContent = `latest release ${rel.tag}`; $('#notes').textContent = (rel.notes || '').trim() || '-';
  } catch (e) { $('#rel').textContent = 'offline / no release'; $('#notes').textContent = String(e); }
  cards();
})();
