// Website behaviour shared by every page: page-expanding app cards, scroll reveals, count-ups, pointer trail,
// screenshot zoom, konami party mode. Each page then adds its own demo (see the bottom of each .html).
const SITE = (() => {
  const { $, h, sfx, burst, sleep } = CRT;

  function trail() {   // pixel trail behind the pointer, in the accent colours
    const cv = h('canvas', { id: 'trail' }); document.body.append(cv);
    const c = cv.getContext('2d'); let pts = [];
    const fit = () => { cv.width = innerWidth; cv.height = innerHeight; }; fit(); addEventListener('resize', fit);
    addEventListener('pointermove', e => { if (CRT.store.get('fx', true)) pts.push({ x: e.clientX, y: e.clientY, l: 18, c: CRT.ACCENTS[(Math.random() * 5) | 0] }); }, { passive: true });
    (function loop() {
      c.clearRect(0, 0, cv.width, cv.height);
      pts = pts.filter(p => --p.l > 0);
      for (const p of pts) { c.globalAlpha = p.l / 18; c.fillStyle = p.c; const s = p.l > 9 ? 4 : 2; c.fillRect((p.x >> 2) << 2, ((p.y + (18 - p.l)) >> 2) << 2, s, s); }
      c.globalAlpha = 1; requestAnimationFrame(loop);
    })();
  }

  function reveals() {
    const io = new IntersectionObserver(es => es.forEach(e => {
      if (!e.isIntersecting) return; io.unobserve(e.target); e.target.classList.add('in');
      e.target.querySelectorAll('[data-n]').forEach(countUp);
    }), { threshold: .15 });
    document.querySelectorAll('.reveal').forEach((el, i) => { el.style.transitionDelay = `${(i % 4) * 60}ms`; io.observe(el); });
  }
  function countUp(el) {
    const to = +el.dataset.n, dec = +(el.dataset.dec || 0), t0 = performance.now();
    const step = t => { const k = Math.min(1, (t - t0) / 900); el.textContent = (to * (1 - Math.pow(1 - k, 3))).toFixed(dec); if (k < 1) requestAnimationFrame(step); else el.textContent = to.toFixed(dec); };
    requestAnimationFrame(step);
  }

  // clicking an app card grows it into the next page while the rest of the site blurs away
  function expanders() {
    document.querySelectorAll('a[data-go]').forEach(a => a.addEventListener('click', async e => {
      if (e.metaKey || e.ctrlKey || e.shiftKey) return;
      e.preventDefault(); sfx.click();
      const r = a.getBoundingClientRect(), col = getComputedStyle(a).getPropertyValue('--g') || '#39ff6a';
      const x = h('div', { id: 'expander', style: `left:${r.left}px;top:${r.top}px;width:${r.width}px;height:${r.height}px;border-color:${col}` });
      document.body.append(x); document.body.classList.add('leaving'); burst(a, 40);
      requestAnimationFrame(() => Object.assign(x.style, { left: '0px', top: '0px', width: innerWidth + 'px', height: innerHeight + 'px' }));
      await sleep(270); location.href = a.href;
    }));
    addEventListener('pageshow', () => { document.body.classList.remove('leaving'); $('#expander')?.remove(); });
  }

  function shots() {
    document.querySelectorAll('img.shot').forEach(img => img.addEventListener('click', () => {
      const f = h('div', { class: 'frame' }, h('span', { class: 'label' }, img.alt), h('img', { src: img.src, alt: img.alt, style: 'width:100%;display:block' }));
      CRT.focus(f);
    }));
  }

  function konami() {
    const k = ['ArrowUp', 'ArrowUp', 'ArrowDown', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'ArrowLeft', 'ArrowRight', 'b', 'a']; let i = 0;
    addEventListener('keydown', e => { i = e.key === k[i] ? i + 1 : e.key === k[0] ? 1 : 0; if (i === k.length) { i = 0; document.body.classList.toggle('party'); sfx.ok(); CRT.toast('party mode ' + (document.body.classList.contains('party') ? 'on' : 'off')); } });
  }

  async function init(opts) {
    await CRT.init(opts);
    const here = location.pathname.split('/').pop() || 'index.html';
    document.querySelectorAll('nav.site .links a').forEach(a => a.getAttribute('href') === here && a.classList.add('on'));
    trail(); reveals(); expanders(); shots(); konami();
    for (const c of document.querySelectorAll('canvas[data-art]')) {
      const s = await CRT.sprite(c.dataset.art, +(c.dataset.scale || 6), 'color'); s.className = c.className; c.replaceWith(s);
    }
  }
  // the latest release's installers, this OS first
  async function downloads(box, prefix, note) {
    const os = /Win/.test(navigator.platform) ? 'win' : /Mac/.test(navigator.platform) ? 'mac' : 'linux';
    const kind = n => n.endsWith('-setup.exe') ? 'win' : n.endsWith('.dmg') ? 'mac' : n.endsWith('.AppImage') || n.endsWith('.deb') ? 'linux' : '';
    try {
      const r = await (await fetch('https://api.github.com/repos/dhrizzy/snape/releases/latest')).json();
      const list = (r.assets || []).filter(a => a.name.startsWith(prefix + '_') && kind(a.name)).sort((a, b) => (kind(b.name) === os) - (kind(a.name) === os));
      if (!list.length) throw 0;
      if (note) note.textContent = `release ${r.tag_name}`;
      for (const a of list) box.append(h('a', { class: 'btn' + (kind(a.name) === os ? ' main' : ''), href: a.browser_download_url },
        `${{ win: 'Windows', mac: 'macOS', linux: 'Linux' }[kind(a.name)]} .${a.name.split('.').pop()}  ${(a.size / 1e6).toFixed(0)} MB`));
    } catch { box.append(h('a', { class: 'btn main', href: 'https://github.com/dhrizzy/snape/releases/latest' }, 'All releases')); }
  }
  return { init, downloads, countUp };
})();
