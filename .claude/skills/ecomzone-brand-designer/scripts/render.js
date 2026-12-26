#!/usr/bin/env node
// Renders ECOM ZONE posts, carousels and reel covers from a JSON file.
const fs = require('fs'), path = require('path');
const { chromium } = require('playwright');

const [, , input, outDir = 'out'] = process.argv;
if (!input) { console.error('Usage: node render.js <content.json> [out-folder]'); process.exit(1); }

const A = path.join(__dirname, '..', 'assets');
const doc = JSON.parse(fs.readFileSync(input, 'utf8'));
const reel = doc.format === 'reel';
const W = 1080, H = reel ? 1920 : 1440;
const SAFE = { x: 80, top: reel ? 320 : 80, bottom: reel ? 1556 : 1316 };

const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])).replace(/\$\d[\d,.]*/g, m => `<bdi dir="ltr">${m}</bdi>`).replace(/\n/g, '<br>');
const font = (w, s) => `@font-face{font-family:Plex;font-weight:${w};src:url(data:font/woff2;base64,${fs.readFileSync(path.join(A, 'fonts', `ibm-plex-sans-arabic-${s}-${w}-normal.woff2`)).toString('base64')});unicode-range:${s === 'arabic' ? 'U+0600-06FF,U+0750-077F,U+FB50-FDFF,U+FE70-FEFF' : 'U+0000-02FF,U+2000-206F,U+20AC'}}`;
const FONTS = [500, 700].flatMap(w => ['arabic', 'latin'].map(s => font(w, s))).join('');
const EZ = fs.readFileSync(path.join(A, 'ez.path'), 'utf8');
const mark = (attrs = '') => `<svg viewBox="243 260 682 403" fill-rule="evenodd" ${attrs}><path d="${EZ}"/></svg>`;
const THEMES = {
  light: { bg: '#FFFFFF', fg: '#000000' },
  dark: { bg: '#000000', fg: '#FFFFFF' },
};
const ICONS = {doc:'<path d="M6 3h8l4 4v14H6zM14 3v4h4M9 12h6M9 16h6"/>',id:'<rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="8.500" cy="11" r="2"/><path d="M5.500 16q3-3.500 6 0M14.500 10h4M14.500 14h4"/>',pin:'<path d="M12 21s7-6.500 7-11.500a7 7 0 0 0-14 0C5 14.500 12 21 12 21z"/><circle cx="12" cy="9.500" r="2.500"/>',card:'<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 10h18M7 15h4"/>',wal:'<path d="M4 7h15v13H4zM4 7l11-4v4M19 11.500h-4.500v4H19"/>',bank:'<path d="M3 9l9-5 9 5zM5 9v9M10 9v9M14 9v9M19 9v9M3 20h18"/>',pass:'<rect x="5" y="3" width="14" height="18" rx="2"/><circle cx="12" cy="10" r="3.200"/><path d="M9 17h6"/>',net:'<rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8 20h8M12 16v4"/>',chat:'<path d="M4 5h16v11H10l-5 4v-4H4zM8 9h8M8 12.500h5"/>',pen:'<path d="M4 20l1-4L16 5l3 3L8 19zM14 7l3 3"/>',phone:'<rect x="7" y="2.500" width="10" height="19" rx="2"/><path d="M11 18.500h2"/>',link:'<path d="M10 14a4 4 0 0 0 5.700 0l3-3a4 4 0 0 0-5.700-5.700l-1 1M14 10a4 4 0 0 0-5.700 0l-3 3A4 4 0 0 0 11 18.700l1-1"/>',tru:'<path d="M2 6h12v11H2zM14 10h4l4 4v3h-8z"/><circle cx="7" cy="18" r="2"/><circle cx="17.500" cy="18" r="2"/>',box:'<path d="M12 3l8 4v10l-8 4-8-4V7zM4 7l8 4 8-4M12 11v10"/>',cart:'<path d="M3 4h3l2 11h10l2-8H7"/><circle cx="10" cy="19" r="1.500"/><circle cx="17" cy="19" r="1.500"/>',seal:'<circle cx="12" cy="9" r="6"/><path d="M9.500 9l2 2 3.500-3.500M8.500 14l-1.500 7 5-2.500 5 2.500-1.500-7"/>',num:'<path d="M9 4L7 20M17 4l-2 16M4 9h16M3 15h16"/>',clk:'<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.500 2"/>',user:'<circle cx="12" cy="8" r="4"/><path d="M4 21q0-7 8-7t8 7"/>'};
const scene = name => {
  const f = path.join(A, 'scenes', name + '.jpg');
  if (!fs.existsSync(f)) throw new Error('Unknown scene: ' + name + '. Available: ' + fs.readdirSync(path.join(A, 'scenes')).map(x => x.replace('.jpg', '')).join(', '));
  return 'data:image/jpeg;base64,' + fs.readFileSync(f).toString('base64');
};

function slide(s, i, n) {
  const t = THEMES[s.theme || 'light'];
  if (!t) throw new Error('Unknown theme: ' + s.theme);
  if (s.scene && t !== THEMES.light) throw new Error('Scenes are white, so use them with the light theme');
  for (const [icon] of s.points || []) if (!ICONS[icon]) throw new Error('Unknown icon: ' + icon + '. Available: ' + Object.keys(ICONS).join(', '));
  const words = ((s.headline || '') + ' ' + (s.highlight || '')).trim().split(/\s+/).length;
  if (words > 12) console.warn('WARNING slide ' + (i + 1) + ': headline has ' + words + ' words (max 12)');
  const dy = reel ? 240 : 0; // reel covers keep the feed layout inside the area the grid shows
  let body = '';
  if (s.points) body += `<div class="points">${s.points.map(([ic, x]) => `<div><svg viewBox="0 0 24 24">${ICONS[ic]}</svg><span class="txt">${esc(x)}</span></div>`).join('')}</div>`;
  if (s.items) body += `<ul>${s.items.map(x => `<li><svg viewBox="0 0 24 24"><path d="M4 12.500l5.500 5.500L20 7"/></svg><span class="txt">${esc(x)}</span></li>`).join('')}</ul>`;
  if (s.columns) body += `<table><tr><th></th>${s.columns.map(c => `<th class="txt" dir="auto">${esc(c)}</th>`).join('')}</tr>${s.rows.map(r => `<tr><td class="txt lab">${esc(r.label)}</td>${r.values.map(v => `<td class="txt val">${esc(v)}</td>`).join('')}</tr>`).join('')}</table>`;
  if (s.arch) body += `<div class="arch"><span>${esc(s.arch)}</span></div>`;
  const dots = n > 1 ? `<div class="dots">${Array.from({ length: n }, (_, k) => `<i class="${k === i ? 'on' : ''}"></i>`).join('')}</div>` : '';
  const right = (doc.links || ['@ecomzone.llc']).map(esc).join('<br>');
  return `<!doctype html><html lang="ar" dir="rtl"><style>${FONTS}
*{box-sizing:border-box;margin:0;padding:0}body{width:${W}px;height:${H}px;background:${t.bg};color:${t.fg};font-family:Plex;font-weight:500;position:relative;overflow:hidden}
.scene{position:absolute;left:0;top:${dy}px;width:1080px;height:1440px}
.scene.fade{-webkit-mask-image:linear-gradient(transparent,#000 12%)}
.head{position:absolute;top:${dy + 86}px;right:80px;left:80px;display:flex;flex-direction:column;align-items:flex-start}
h1{font-size:92px;font-weight:700;line-height:1.24;text-wrap:balance}
.hl{background:${t.fg};color:${t.bg};font-weight:700;font-size:58px;line-height:1.35;padding:4px 28px 13px;border-radius:12px;margin-top:24px}
.sub{font-size:38px;line-height:1.4;margin-top:12px;text-wrap:balance}
.badge{position:absolute;left:80px;top:${dy + 90}px;background:${t.fg};color:${t.bg};font-weight:700;font-size:50px;padding:8px 26px 14px;border-radius:12px}
.points{position:absolute;left:80px;right:80px;top:${dy + 1104}px;display:grid;grid-template-columns:repeat(${(s.points || []).length || 1},1fr)}.points div{display:flex;flex-direction:column;align-items:center;gap:10px;font-size:37px;font-weight:700;line-height:1.3;white-space:nowrap}.points div+div{border-right:3px solid ${t.fg}}
.points svg{width:76px;height:76px;fill:none;stroke:${t.fg};stroke-width:1.7;stroke-linecap:round;stroke-linejoin:round}
ul{list-style:none;position:absolute;top:${dy + 600}px;right:80px;left:${s.arch ? 400 : 80}px;display:grid;gap:84px}li{display:flex;gap:28px;align-items:center;font-size:46px;font-weight:700;line-height:1.35}
li svg{flex:none;width:78px;height:78px;padding:14px;border-radius:12px;background:${t.fg};fill:none;stroke:${t.bg};stroke-width:3.500}
.arch{position:absolute;left:80px;bottom:${H - dy - 1316}px;width:280px;height:800px;border-radius:140px 140px 0 0;background:${t.fg};color:${t.bg};display:flex;justify-content:center;padding-top:150px;font-size:112px;font-weight:700;line-height:1}
table{position:absolute;top:${dy + 480}px;right:80px;width:920px;border-collapse:collapse;table-layout:fixed}th{font-size:46px;font-weight:700;padding:0 0 34px}td{border-top:4px solid ${t.fg};padding:82px 0;text-align:center}td.lab{text-align:right;font-size:44px;font-weight:700;line-height:1.35}.val{font-size:76px;font-weight:700}
.bar{position:absolute;left:0;right:0;top:${dy + 1316}px;height:${reel ? H - dy - 1316 : 124}px;background:#000;border-top:${s.theme === 'dark' ? '3px solid #fff' : '0'}}
.foot{height:124px;padding:0 80px;color:#fff;display:flex;direction:ltr;justify-content:space-between;align-items:center;font-weight:700;font-size:32px;line-height:1.35}.foot>svg{height:56px;fill:#fff}.right{text-align:right;font-size:${(doc.links || []).length > 1 ? 27 : 32}px}
.dots{position:absolute;left:0;right:0;top:${dy + 1268}px;display:flex;gap:12px;justify-content:center}.dots i{width:14px;height:14px;border-radius:50%;border:3px solid ${t.fg}}.dots .on{background:${t.fg}}
</style><body>${s.scene ? `<img class="scene ${reel ? 'fade' : ''}" src="${scene(s.scene)}">` : ''}<div class="head"><h1 class="txt">${esc(s.headline)}</h1>${s.highlight ? `<div class="hl txt">${esc(s.highlight)}</div>` : ''}${s.sub ? `<div class="sub txt">${esc(s.sub)}</div>` : ''}</div>
${s.badge ? `<div class="badge txt">${esc(s.badge)}</div>` : ''}${body}${dots}<div class="bar"><div class="foot">${mark()}${doc.contact ? `<span>${esc(doc.contact)}</span>` : ''}<div class="right">${right}</div></div></div></body></html>`;
}

(async () => {
  fs.mkdirSync(outDir, { recursive: true });
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: W, height: H } });
  for (let i = 0; i < doc.slides.length; i++) {
    await page.setContent(slide(doc.slides[i], i, doc.slides.length));
    await page.evaluate(() => document.fonts.ready);
    const bad = await page.evaluate(({ SAFE, W }) => {
      const out = [], box = e => { const r = document.createRange(); r.selectNodeContents(e); return r.getBoundingClientRect(); };
      const hit = (a, b) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
      const all = [...document.querySelectorAll('.txt')].map(e => ({ e, r: box(e), t: e.textContent.slice(0, 30) }));
      const arch = document.querySelector('.arch')?.getBoundingClientRect(), hasScene = !!document.querySelector('.scene');
      for (const { e, r, t } of all) {
        if (r.left < SAFE.x - 2 || r.right > W - SAFE.x + 2 || r.top < SAFE.top - 2 || r.bottom > SAFE.bottom) out.push('outside the safe area: "' + t + '"');
        if (arch && hit(r, arch)) out.push('overlaps the arch: "' + t + '"');
        if (hasScene && e.closest('.head') && r.bottom > SAFE.top + 330) out.push('runs into the scene: "' + t + '"');
        for (const o of all) if (o.e !== e && e.compareDocumentPosition(o.e) & 4 && !(e.closest('.head') && o.e.closest('.head')) && hit(r, o.r)) out.push('"' + t + '" overlaps "' + o.t + '"');
      }
      return out;
    }, { SAFE, W });
    bad.forEach(b => console.warn(`WARNING slide ${i + 1}: ${b}`));
    const file = path.join(outDir, `${doc.name}${doc.slides.length > 1 ? `-${i + 1}` : ''}.png`);
    await page.screenshot({ path: file });
    console.log(file);
  }
  await browser.close();
})().catch(e => { console.error(e.message); process.exit(1); });
