#!/usr/bin/env node
// Renders ECOM ZONE posts, carousels and reel covers from a JSON file.
const fs = require('fs'), path = require('path');
const { chromium } = require('playwright');

const [, , input, outDir = 'out'] = process.argv;
if (!input) { console.error('Usage: node render.js <content.json> [out-folder]'); process.exit(1); }

const A = path.join(__dirname, '..', 'assets');
const doc = JSON.parse(fs.readFileSync(input, 'utf8'));
const reel = doc.format === 'reel';
const W = 1080, H = reel ? 1920 : 1350;
const SAFE = { x: 80, top: reel ? 240 : 80, bottom: reel ? 1680 : H - 80 };

const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])).replace(/\$\d[\d,.]*/g, m => `<bdi dir="ltr">${m}</bdi>`).replace(/\n/g, '<br>');
const font = (w, s) => `@font-face{font-family:Plex;font-weight:${w};src:url(data:font/woff2;base64,${fs.readFileSync(path.join(A, 'fonts', `ibm-plex-sans-arabic-${s}-${w}-normal.woff2`)).toString('base64')});unicode-range:${s === 'arabic' ? 'U+0600-06FF,U+0750-077F,U+FB50-FDFF,U+FE70-FEFF' : 'U+0000-02FF,U+2000-206F,U+20AC'}}`;
const FONTS = [500, 700].flatMap(w => ['arabic', 'latin'].map(s => font(w, s))).join('');
const EZ = fs.readFileSync(path.join(A, 'ez.path'), 'utf8');
const mark = (attrs = '') => `<svg viewBox="243 260 682 403" fill-rule="evenodd" ${attrs}><path d="${EZ}"/></svg>`;
const ez = (x, y, w, fill) => `<svg x="${x}" y="${y}" width="${w}" height="${w * 403 / 682}" viewBox="243 260 682 403" fill="${fill}" fill-rule="evenodd"><path d="${EZ}"/></svg>`;

const THEMES = {
  light: { bg: '#F7F7F0', fg: '#0F1115', box: '#42633B', boxFg: '#FFFFFF', line: '#0F1115', shape: '#42633B', solid: '#102A20', paper: '#FFFFFF' },
  dark: { bg: '#102A20', fg: '#F7F7F0', box: '#F7F7F0', boxFg: '#102A20', line: '#F7F7F0', shape: '#42633B', solid: '#0F1115', paper: '#F7F7F0' },
  ink: { bg: '#0F1115', fg: '#F7F7F0', box: '#42633B', boxFg: '#FFFFFF', line: '#F7F7F0', shape: '#42633B', solid: '#102A20', paper: '#F7F7F0' },
};

// Flat, front-facing illustrations on a 920x560 stage that sits on the footer line.
const ART = {
  doc: t => `<path d="M170 560V300a290 290 0 0 1 580 0v260z" fill="${t.shape}"/><rect x="290" y="90" width="340" height="470" fill="${t.paper}"/>${ez(330, 135, 92, '#0F1115')}<g fill="#0F1115"><rect x="330" y="225" width="220" height="20"/><rect x="330" y="259" width="150" height="20"/></g><g fill="#C9CCC2"><rect x="330" y="318" width="260" height="9"/><rect x="330" y="345" width="235" height="9"/><rect x="330" y="372" width="250" height="9"/><rect x="330" y="399" width="180" height="9"/></g><circle cx="610" cy="470" r="66" fill="${t.solid}"/><path d="M580 471l21 21 40-42" fill="none" stroke="#F7F7F0" stroke-width="13"/>`,
  card: t => `<circle cx="460" cy="290" r="270" fill="${t.shape}"/><rect x="250" y="90" width="500" height="310" rx="30" fill="${t.paper}"/><rect x="170" y="180" width="540" height="336" rx="32" fill="${t.solid}"/>${ez(560, 222, 108, '#F7F7F0')}<rect x="214" y="300" width="86" height="66" rx="12" fill="#C9CCC2"/><path d="M214 322h28v22h-28M300 322h-28v22h28M242 300v66M272 300v66" fill="none" stroke="${t.solid}" stroke-width="4"/><text x="214" y="464" font-family="Plex" font-weight="700" font-size="36" direction="ltr" fill="#F7F7F0">Your Company LLC</text>`,
  store: t => `<path d="M130 560V330a330 330 0 0 1 660 0v230z" fill="${t.shape}"/><rect x="315" y="20" width="290" height="540" rx="42" fill="#0F1115" stroke="#F7F7F0" stroke-width="5"/><rect x="333" y="38" width="254" height="522" rx="28" fill="#F7F7F0"/>${ez(355, 66, 62, '#0F1115')}<rect x="355" y="122" width="210" height="120" rx="14" fill="#102A20"/><g fill="#DDE0D5"><rect x="355" y="260" width="98" height="120" rx="12"/><rect x="467" y="260" width="98" height="120" rx="12"/></g><path d="M383 296l21-10 21 10 8 18-13 5v35h-32v-35l-13-5z" fill="#0F1115"/><path d="M489 320a27 27 0 0 1 54 0v30h-15v-27h15M489 320v30h15v-27h-15" fill="none" stroke="#0F1115" stroke-width="6"/><rect x="355" y="400" width="210" height="58" rx="12" fill="#42633B"/><path d="M430 429l22 0M444 418l-14 11 14 11" transform="translate(18 0)" fill="none" stroke="#F7F7F0" stroke-width="6"/>`,
  boxes: t => { const b = (x, y, w, h, f, i, tape) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${f}"/><rect x="${x + w / 2 - w * .08}" y="${y}" width="${w * .16}" height="${h * .27}" fill="${tape}"/>${ez(x + w * .29, y + h * .42, w * .42, i)}`; return `<circle cx="460" cy="300" r="260" fill="${t.shape}"/>` + b(230, 310, 300, 250, t.paper, '#0F1115', '#0F1115') + b(275, 130, 220, 180, t.solid, '#F7F7F0', '#F7F7F0') + b(550, 390, 200, 170, t.paper, '#0F1115', '#0F1115'); },
  states: t => `<g font-family="Plex" font-weight="700" text-anchor="middle"><path d="M60 560V230a180 180 0 0 1 360 0v330z" fill="${t.shape}"/><path d="M500 560V230a180 180 0 0 1 360 0v330z" fill="${t.paper}"/><text x="240" y="370" font-size="138" fill="#F7F7F0">WY</text><text x="680" y="370" font-size="138" fill="#0F1115">NM</text><text x="240" y="450" font-size="42" fill="#F7F7F0">Wyoming</text><text x="680" y="450" font-size="42" fill="#0F1115">New Mexico</text></g>`,
  chat: t => `<path d="M190 60h540a44 44 0 0 1 44 44v270a44 44 0 0 1-44 44H400L250 540V418h-60a44 44 0 0 1-44-44V104a44 44 0 0 1 44-44z" fill="${t.shape}"/>${ez(310, 150, 300, '#F7F7F0')}`,
};

function slide(s, i, n) {
  const t = THEMES[s.theme || 'light'];
  if (!t) throw new Error(`Unknown theme: ${s.theme}`);
  if (s.art && !ART[s.art]) throw new Error(`Unknown art: ${s.art}`);
  const words = `${s.headline || ''} ${s.highlight || ''}`.trim().split(/\s+/).length;
  if (words > 12) console.warn(`WARNING slide ${i + 1}: headline has ${words} words (max 12)`);
  let body = '';
  if (s.layout === 'list') body = `<ul>${(s.items || []).map(x => `<li><svg viewBox="0 0 24 24"><path d="M4 12.500l5.500 5.500L20 7"/></svg><span class="txt">${esc(x)}</span></li>`).join('')}</ul>`;
  else if (s.layout === 'compare') body = `<table><tr><th></th>${s.columns.map(c => `<th class="txt" dir="auto">${esc(c)}</th>`).join('')}</tr>${s.rows.map(r => `<tr><td class="txt lab">${esc(r.label)}</td>${r.values.map(v => `<td class="txt val">${esc(v)}</td>`).join('')}</tr>`).join('')}</table>`;
  const art = s.art ? `<svg class="art" viewBox="0 0 920 560">${ART[s.art](t)}</svg>` : '';
  const dots = n > 1 ? `<div class="dots">${Array.from({ length: n }, (_, k) => `<i class="${k === i ? 'on' : ''}"></i>`).join('')}</div>` : '<span></span>';
  return `<!doctype html><html lang="ar" dir="rtl"><style>${FONTS}
*{box-sizing:border-box;margin:0;padding:0}body{width:${W}px;height:${H}px;background:${t.bg};color:${t.fg};font-family:Plex;font-weight:500;position:relative;overflow:hidden}
.head{position:absolute;top:${reel ? 300 : 100}px;right:80px;left:80px;display:flex;flex-direction:column;align-items:flex-start}
h1{font-size:${reel ? 118 : s.layout === 'hook' || s.layout === 'cta' ? 104 : 84}px;font-weight:700;line-height:1.28;text-wrap:balance}
.hl{background:${t.box};color:${t.boxFg};font-weight:700;font-size:${reel ? 72 : 62}px;line-height:1.35;padding:6px 30px 16px;border-radius:14px;margin-top:14px}
.sub{font-size:${reel ? 48 : 42}px;line-height:1.5;margin-top:26px;text-wrap:balance}
.art{position:absolute;left:80px;width:920px;height:560px;bottom:${reel ? 360 : 190}px}
.foot{position:absolute;left:80px;right:80px;bottom:${reel ? 256 : 88}px;height:76px;display:flex;justify-content:space-between;align-items:flex-end;direction:ltr;font-weight:700;font-size:32px;line-height:1.2}
.rule{position:absolute;left:80px;right:80px;bottom:${reel ? 356 : 186}px;height:4px;background:${t.line}}
.foot svg{height:54px;fill:${t.fg};display:block}.dots{display:flex;gap:12px;padding-bottom:10px;direction:rtl}.dots i{width:16px;height:16px;border-radius:50%;border:3px solid ${t.fg}}.dots .on{background:${t.fg}}
.badge{position:absolute;left:80px;top:${reel ? 760 : 420}px;background:#E3B94F;color:#0F1115;font-weight:700;font-size:54px;padding:10px 30px 16px;border-radius:14px;z-index:2}
ul{list-style:none;position:absolute;top:530px;right:80px;left:80px;display:grid;gap:68px}li{display:flex;gap:30px;align-items:center;font-size:52px;font-weight:700;line-height:1.35}
li svg{flex:none;width:78px;height:78px;padding:14px;border-radius:14px;background:${t.box};fill:none;stroke:${t.boxFg};stroke-width:3.500}
table{position:absolute;top:490px;right:80px;width:920px;border-collapse:collapse;table-layout:fixed}th{font-size:46px;font-weight:700;padding:0 0 30px}td{border-top:4px solid ${t.line};padding:62px 0;text-align:center}td.lab{text-align:right;font-size:42px;font-weight:700;line-height:1.35}.val{font-size:68px;font-weight:700}
</style><body><div class="head"><h1 class="txt">${esc(s.headline)}</h1>${s.highlight ? `<div class="hl txt">${esc(s.highlight)}</div>` : ''}${s.sub ? `<div class="sub txt">${esc(s.sub)}</div>` : ''}</div>
${s.badge ? `<div class="badge txt">${esc(s.badge)}</div>` : ''}${body}${art}<div class="rule"></div><div class="foot">${mark()}${dots}<span class="txt">@ecomzone.llc</span></div></body></html>`;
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
      const art = document.querySelector('.art')?.getBoundingClientRect(), rule = document.querySelector('.rule').getBoundingClientRect();
      for (const e of document.querySelectorAll('.txt')) {
        const r = box(e), t = e.textContent.slice(0, 30);
        if (r.left < SAFE.x - 2 || r.right > W - SAFE.x + 2 || r.top < SAFE.top - 2 || r.bottom > SAFE.bottom + 2) out.push(`outside the safe area: "${t}"`);
        if (e.closest('.foot')) continue;
        if (art && !e.closest('.badge') && r.bottom > art.top) out.push(`overlaps the illustration: "${t}"`);
        if (r.bottom > rule.top) out.push(`runs into the footer: "${t}"`);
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
