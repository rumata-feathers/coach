'use strict';
// The career map page (docs/atlas.md): a living map beside a chat. The server owns the
// map; this page lays it out, draws it with liquid.js and turns taps into messages.
{
const $ = id => document.getElementById(id);
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const WORD = { strong: 'Strong fit', possible: 'Possible', unsure: 'Not sure yet', poor: 'Poor fit', drive: 'Drives you' };
const ORDER = { strong: 0, possible: 1, unsure: 2, poor: 3 };
// Keep in step with config/prompts/atlas_opening.j2, which the model reads.
const OPENING = "Hey. I'm an AI mentor for working out what to do with your life. We talk, and the map fills in with what drives you and the kinds of work that are made of it.\n\nSo, who am I talking to? Tell me how old you are, what you're doing these days, and something you've spent time on lately that nobody made you do.";

function el(tag, props = {}, ...kids) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids.filter(k => k !== null && k !== undefined && k !== false));
  return node;
}
const slug = s => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
// Storage can be blocked (private windows); the chat must still work.
const store = {
  get(key) { try { return localStorage.getItem(key); } catch { return null; } },
  set(key, value) { try { localStorage.setItem(key, value); } catch { /* not saved */ } },
};

/* ---- the map, as the server sends it, turned into blobs ---- */
let map = { facts: [], reasons: {}, branches: {} };
let blobs = new Map();          // key -> blob on screen, kept between updates so nothing jumps
let links = [];                 // [key, key]
let focus = null, selected = null, page = 0, only = null;
let fresh = new Set();

const rKey = name => 'r:' + slug(name), bKey = name => 'b:' + slug(name);
const areaOf = b => b.parent && map.branches[slug(b.parent)] ? slug(b.parent) : null;
const kidsOf = key => Object.entries(map.branches)
  .filter(([k, b]) => k !== key && areaOf(b) === key)
  .sort((x, y) => ORDER[x[1].fit] - ORDER[y[1].fit]).map(([k]) => k);
const reasonsOf = b => b.because.map(slug).filter(k => map.reasons[k] && map.reasons[k].standing !== 'wrong');
const isTop = (key, b) => b.kind === 'area' || !areaOf(b);

function drivesOf(key) {
  const count = {};
  for (const k of [key, ...kidsOf(key)]) for (const r of reasonsOf(map.branches[k])) if (map.reasons[r].pulls) count[r] = (count[r] || 0) + (k === key ? 2 : 1);
  return Object.entries(count).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([r]) => r);
}

// Alone on an empty map, so there is something to grow from.
const START = 'you';
function blobFor(key) {
  if (key === START) return { key, name: 'You', look: 'drive', shape: 0, size: 1.3, sub: 'Say hello' };
  const [type, id] = [key[0], key.slice(2)];
  if (type === 'r') {
    const r = map.reasons[id];
    return { key, name: r.name, look: 'drive', shape: 0, size: 0.92, sub: r.standing === 'said' ? 'You said it' : 'My hunch' };
  }
  const b = map.branches[id], inside = kidsOf(id).length, job = b.kind !== 'area';
  return { key, name: b.name, look: b.fit, shape: job ? 2 : 1, job,
    size: job ? 0.82 : { strong: 1.16, possible: 1.02, unsure: 0.94, poor: 0.8 }[b.fit],
    sub: inside ? `${WORD[b.fit]}, ${inside} inside` : WORD[b.fit] };
}

// What is on screen now: the overview, or one blob with what belongs to it.
function visible() {
  const tops = Object.entries(map.branches).filter(([k, b]) => isTop(k, b)).map(([k]) => k);
  const pairs = tops.flatMap(k => drivesOf(k).map(r => ['r:' + r, 'b:' + k]));
  const linked = new Set(pairs.map(p => p[0]));
  const drives = Object.entries(map.reasons).filter(([, r]) => r.pulls && r.standing !== 'wrong').map(([k]) => 'r:' + k);
  // Every reason is in the list below the map; the map shows those that lead somewhere.
  const shown = drives.filter(k => linked.has(k) || drives.length <= 8 || k === focus);
  const main = [...shown, ...tops.map(k => 'b:' + k)];
  if (!focus) return { main, pairs, left: [], right: [], rest: [] };
  const id = focus.slice(2);
  let left = [], right = [];
  if (focus[0] === 'r') right = pairs.filter(p => p[0] === focus).map(p => p[1]);
  else { left = drivesOf(id).map(k => 'r:' + k); right = kidsOf(id).map(k => 'b:' + k); }
  const near = [...left.map(k => [k, focus]), ...right.map(k => [focus, k])];
  return { main, pairs: near, left, right, rest: main.filter(k => k !== focus && !left.includes(k) && !right.includes(k)) };
}

/* ---- layout ---- */
// On a phone a full map is wider than the screen: world is its width, cam how far it is swiped.
let W = 1, H = 1, dpr = 1, more = 0, world = 1, cam = 0;
const wide = () => world > W + 1;
const look = x => { cam = Math.max(0, Math.min(world - W, x)); };
const halfW = b => b.tr * (b.job ? 1.25 : 1), halfH = b => b.tr * (b.job ? 0.74 : 1);

function layout() {
  const v = visible(), slim = W < 560;
  const keys = [...new Set([...v.main, ...v.left, ...v.right])];
  if (!keys.length) keys.push(START);
  const next = new Map();
  for (const key of keys) next.set(key, Object.assign(blobs.get(key) || {}, blobFor(key), { dot: false, off: false }));
  blobs = next;
  links = v.pairs;
  const middle = wide() ? (cam + W / 2) / world : 0.5;
  world = W;
  if (focus) focused(v, slim); else overview(slim);
  look(middle * world - W / 2);
  for (const b of blobs.values()) {
    if (b.x === undefined) {
      const from = links.map(([a, c]) => (c === b.key ? blobs.get(a) : a === b.key ? blobs.get(c) : null)).find(n => n && n.x !== undefined);
      Object.assign(b, { x: from ? from.x : b.tx, y: from ? from.y : b.ty, r: calm.matches ? b.tr : 2, vx: 0, vy: 0, vr: 0 });
    }
    if (calm.matches) Object.assign(b, { x: b.tx, y: b.ty, r: b.tr });
  }
  buttons();
  kick();
}

// Everything at once. Blobs start where they were, so a growing map shifts but never reshuffles.
function overview(slim) {
  const all = [...blobs.values()], top = slim ? 46 : 74, foot = slim ? 40 : 58, side = slim ? 6 : 18;
  const area = all.reduce((sum, b) => sum + (b.job ? 3.7 : 4) * b.size * b.size, 0) || 1;
  const room = H - top - foot;
  if (slim) world = Math.max(W, 41 * 41 * area / 0.62 / room);
  const unit = Math.min(slim ? 44 : 88, Math.sqrt((world - side * 2) * room * (slim ? 0.66 : 0.52) / area));
  const gap = slim ? 5 : 14;
  const mid = { x: world / 2, y: top + (H - top - foot) / 2 };
  all.forEach((b, i) => {
    b.tr = unit * b.size;
    if (b.hx !== undefined) { b.px = b.hx * world; b.py = b.hy * H; return; }
    const near = links.flatMap(([a, c]) => (c === b.key ? [blobs.get(a)] : a === b.key ? [blobs.get(c)] : [])).filter(n => n.px !== undefined);
    const turn = i * 2.4, out = b.look === 'drive' ? 0.16 : 0.36;
    b.px = near.length ? near.reduce((s, n) => s + n.px, 0) / near.length + Math.cos(turn) * unit * 2 : mid.x + Math.cos(turn) * world * out;
    b.py = near.length ? near.reduce((s, n) => s + n.py, 0) / near.length + Math.sin(turn) * unit * 2 : mid.y + Math.sin(turn) * H * out;
  });
  const shape = (world / H) ** 0.5;
  for (let round = 0; round < 420; round++) {
    const heat = Math.max(0, 1 - round / 300);
    for (const b of all) {
      const pull = (b.look === 'drive' ? 0.012 : b.look === 'poor' ? -0.01 : 0.003) * heat;
      b.px += (mid.x - b.px) * pull / shape;
      b.py += (mid.y - b.py) * pull * shape;
    }
    for (const [a, c] of links) {
      const x = blobs.get(a), y = blobs.get(c), dx = y.px - x.px, dy = y.py - x.py, d = Math.hypot(dx, dy) || 1;
      const move = (d - (x.tr + y.tr + gap * 1.6)) / d * 0.05 * heat;
      x.px += dx * move; x.py += dy * move; y.px -= dx * move; y.py -= dy * move;
    }
    for (let i = 0; i < all.length; i++) for (let j = i + 1; j < all.length; j++) {
      const a = all[i], c = all[j], ox = halfW(a) + halfW(c) + gap, oy = halfH(a) + halfH(c) + gap;
      const dx = c.px - a.px || 0.1, dy = c.py - a.py || 0.1, d = Math.hypot(dx / ox, dy / oy);
      if (d < 1) { const k = (1 / Math.max(d, 0.05) - 1) * 0.5, cap = Math.min(k, 1); a.px -= dx * cap; a.py -= dy * cap; c.px += dx * cap; c.py += dy * cap; }
    }
    for (const b of all) {
      b.px = Math.min(world - side - halfW(b), Math.max(side + halfW(b), b.px));
      b.py = Math.min(H - foot - halfH(b), Math.max(top + halfH(b), b.py));
    }
  }
  for (const b of all) { b.tx = b.px; b.ty = b.py; b.hx = b.px / world; b.hy = b.py / H; }
}

// One blob opened up: what drives it on the left, what is inside on the right, the rest waiting below.
function focused(v, slim) {
  const main = blobs.get(focus), top = slim ? 66 : 84, foot = slim ? 30 : 70, tall = H - top - foot;
  const unit = slim ? Math.min(54, tall / 6.4) : Math.min(66, tall / 6.6);
  const perColumn = Math.max(1, Math.floor(tall / (slim ? 50 : 84))), room = perColumn * 2;
  const pages = Math.max(1, Math.ceil(v.right.length / room));
  page %= pages;
  const show = v.right.slice(page * room, page * room + room);
  more = pages > 1 ? v.right.length - show.length : 0;
  for (const key of v.right) if (!show.includes(key)) blobs.delete(key);
  links = links.filter(([a, b]) => blobs.has(a) && blobs.has(b));
  const two = show.length > perColumn || (!slim && show.length > 5);
  const columns = two ? [show.filter((_, i) => i % 2 === 0), show.filter((_, i) => i % 2)] : [show];
  main.tx = W * (two ? (v.left.length ? 0.39 : 0.24) : v.left.length ? 0.44 : 0.3);
  main.ty = top + tall / 2;
  main.tr = unit * (two && slim ? 1.1 : slim ? 1.3 : 1.5);
  const put = (list, x, size) => list.forEach((key, i) => {
    const b = blobs.get(key);
    b.tx = x * W;
    b.ty = top + (i + 0.5) * tall / list.length;
    b.tr = Math.min(size * (b.job ? 0.86 : 1), tall / list.length / (b.job ? 1.55 : 2.14));
  });
  put(v.left, slim ? 0.13 : 0.13, slim ? Math.min(unit, W * 0.115) : unit);
  const size = slim ? Math.min(unit, W * (two ? 0.098 : 0.155)) : Math.min(unit, W * (two ? 0.078 : 0.1));
  columns.forEach((list, i) => put(list, two ? [slim ? 0.63 : 0.65, slim ? 0.87 : 0.88][i] : slim ? 0.81 : 0.78, size));
  const step = Math.min(slim ? 20 : 30, W * 0.5 / Math.max(1, v.rest.length));
  v.rest.forEach((key, i) => Object.assign(blobs.get(key), { dot: true, tr: Math.min(slim ? 6 : 9, step * 0.4), tx: W * (slim ? 0.5 : 0.42) + (i - (v.rest.length - 1) / 2) * step, ty: H - (slim ? 12 : 30) }));
}

/* ---- real buttons over the liquid ---- */
const made = {};
let drag = null;
function buttons() {
  for (const key in made) if (!blobs.has(key)) { made[key].remove(); delete made[key]; }
  for (const [key, b] of blobs) {
    let e = made[key];
    if (!e) {
      e = made[key] = el('button');
      $('blobs').append(e);
      e.onclick = () => { if (!e.moved) open(key); };
      e.onpointerdown = v => { e.moved = false; drag = { key, x: v.clientX, y: v.clientY }; e.setPointerCapture(v.pointerId); };
      e.onpointermove = v => {
        if (!drag || drag.key !== key) return;
        if (Math.hypot(v.clientX - drag.x, v.clientY - drag.y) > 6) e.moved = true;
        if (e.moved && !wide()) { const m = $('map').getBoundingClientRect(); drag.at = [v.clientX - m.left + cam, v.clientY - m.top]; kick(); }
      };
      e.onpointerup = e.onpointercancel = () => {
        if (drag?.at && !focus) Object.assign(b, { tx: drag.at[0], ty: drag.at[1], hx: drag.at[0] / world, hy: drag.at[1] / H });
        drag = null;
        kick();
      };
    }
    b.off = !!only && b.look !== only && b.look !== 'drive';
    e.className = ['b', b.look === 'unsure' ? 'possible' : b.look, b.job && 'job', b.dot && 'dot', b.off && 'dim', fresh.has(key) && 'fresh'].filter(Boolean).join(' ');
    e.replaceChildren(el('span', { textContent: b.name }), el('small', { textContent: b.sub }));
    e.setAttribute('aria-label', `${b.name}, ${b.sub.toLowerCase()}${fresh.has(key) ? ', new' : ''}`);
    e.setAttribute('aria-pressed', String(selected === key));
  }
  $('back').hidden = !focus;
  $('hint').hidden = !blobs.has(START);
  const fits = Object.values(map.branches).map(b => b.fit);
  $('key').hidden = focus ? !more : !fits.length;
  if (focus) {
    $('key').replaceChildren(el('button', { textContent: `Show ${more} more`, onclick: () => { page++; layout(); } }));
    return;
  }
  $('key').replaceChildren(...['strong', 'possible', 'poor'].filter(f => fits.includes(f)).map(f => {
    const b = el('button', { className: f, onclick: () => { only = only === f ? null : f; buttons(); kick(); } }, el('i'), WORD[f].replace(' fit', ''));
    b.setAttribute('aria-pressed', String(only === f));
    return b;
  }));
}

/* ---- drawing ---- */
const canvas = $('gl'), liquid = Liquid.create(canvas);
const probe = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
let ink = {};
function palette() {
  const rgb = name => {
    const s = el('i');
    s.style.color = `var(${name})`;
    document.body.append(s);
    probe.fillStyle = getComputedStyle(s).color;
    s.remove();
    probe.fillRect(0, 0, 1, 1);
    return [...probe.getImageData(0, 0, 1, 1).data].slice(0, 3).map(x => x / 255);
  };
  ink = { drive: rgb('--ink'), strong: rgb('--strong'), possible: rgb('--poss'), unsure: rgb('--poss'), poor: rgb('--bg') };
  kick();
}
const widths = {};
let clock = 0;
function draw() {
  const shown = [...blobs.values()].filter(b => b.x !== undefined);
  for (const b of shown) {
    const e = made[b.key];
    if (!e) continue;
    const w = Math.max(b.r * (b.job ? 2.5 : 2), b.dot ? 24 : 0), h = Math.max(b.r * (b.job ? 1.48 : 2), b.dot ? 24 : 0);
    e.style.width = w + 'px';
    e.style.height = h + 'px';
    e.style.transform = `translate(${b.x - cam - w / 2}px,${b.y - h / 2}px)`;
    // The name has to fit its blob: the longest word decides the size, 11px is the floor.
    const longest = Math.max(...b.name.split(/[\s-]+/).map(x => x.length), Math.sqrt(b.name.length * 3.4));
    const size = Math.max(11, Math.min(b.job ? 16 : 22, w * (b.look === 'drive' ? 0.72 : 0.8) / (longest * 0.56)));
    e.style.fontSize = size + 'px';
    e.classList.toggle('tight', b.r < (b.job ? 58 : b.look === 'drive' ? 52 : b.name.length > 16 ? 74 : 54));
  }
  const near = b => b.x - cam > -140 && b.x - cam < W + 140;
  const at = b => ({ ...b, x: b.x - cam });
  const fade = (c, off) => (off ? c.map((v, i) => v + (ink.poor[i] - v) * 0.72) : c);
  for (const b of shown) {
    const to = fade(ink[b.look], b.off);
    b.colour = b.colour && !calm.matches ? b.colour.map((v, i) => v + (to[i] - v) * 0.1) : [...to];
    b.ring = b.look === 'poor' ? 2 : b.look === 'possible' || b.look === 'unsure' ? 1 : 0;
  }
  const lines = links.filter(([a, c]) => near(blobs.get(a)) || near(blobs.get(c))).map(([a, c]) => {
    const k = a + c, x = blobs.get(a), y = blobs.get(c);
    const to = x.dot || y.dot ? 0 : y.look === 'poor' || y.off ? 0.8 : selected && (a === selected || c === selected) ? 4 : 1.7;
    widths[k] = calm.matches ? to : (widths[k] ?? 0) + (to - (widths[k] ?? 0)) * 0.1;
    return { a: at(x), b: at(y), w: widths[k] };
  });
  liquid.draw(shown.filter(near).map(at), lines, { time: clock, dpr, ink: ink.drive, ground: ink.poor });
}
function step(dt) {
  const all = [...blobs.values()];
  all.forEach((b, i) => {
    let tx = b.tx + Math.sin(clock * 0.6 + i * 2) * (b.dot ? 1 : 3), ty = b.ty + Math.cos(clock * 0.5 + i * 1.3) * (b.dot ? 1 : 3), pull = 42;
    if (drag?.key === b.key && drag.at) { [tx, ty] = drag.at; pull = 160; }
    const drop = Math.exp(-8.2 * dt);
    b.vx = (b.vx + (tx - b.x) * pull * dt) * drop;
    b.vy = (b.vy + (ty - b.y) * pull * dt) * drop;
    b.x += b.vx * dt;
    b.y += b.vy * dt;
    b.vr = (b.vr + (b.tr - b.r) * 90 * dt) * Math.exp(-11 * dt);
    b.r = Math.max(1, b.r + b.vr * dt);
  });
  const held = drag?.at && blobs.get(drag.key);
  if (held) for (const b of all) if (b !== held) {
    const x = b.x - held.x, y = b.y - held.y, d = Math.hypot(x, y) || 1, over = b.r + held.r + 4 - d;
    if (over > 0) { b.x += x / d * over * 0.4; b.y += y / d * over * 0.4; }
  }
}
// Swiping a wide map moves it, also when the finger lands on a blob.
let swipe = null;
$('map').addEventListener('pointerdown', v => { swipe = wide() ? { x: v.clientX, cam } : null; });
$('map').addEventListener('pointermove', v => { if (swipe) { look(swipe.cam + swipe.x - v.clientX); kick(); } });
for (const end of ['pointerup', 'pointercancel']) $('map').addEventListener(end, () => { swipe = null; });
$('blobs').addEventListener('focusin', v => {
  const b = Object.entries(made).find(([, e]) => e === v.target)?.[0];
  if (wide() && !swipe && blobs.has(b)) { look(blobs.get(b).tx - W / 2); kick(); }
});
let frame = 0, last = 0;
function tick(now) {
  frame = 0;
  const dt = Math.min(0.033, (now - last) / 1000 || 0.016);
  last = now;
  if (!calm.matches) { clock += dt; step(dt / 2); step(dt / 2); }
  else if (drag?.at && blobs.has(drag.key)) [blobs.get(drag.key).x, blobs.get(drag.key).y] = drag.at;
  draw();
  if (!calm.matches && !document.hidden && blobs.size) kick();
}
function kick() { if (!frame) frame = requestAnimationFrame(tick); }

/* ---- chat ---- */
const log = $('log');
function put(node, { top = false } = {}) {
  log.append(node);
  requestAnimationFrame(() => log.scrollTo({ top: top ? node.offsetTop - log.offsetTop - 12 : log.scrollHeight, behavior: calm.matches ? 'auto' : 'smooth' }));
  return node;
}
const mine = text => put(el('div', { className: 'me', textContent: text }));

function safe(url) { try { const u = new URL(url); return /^https?:$/.test(u.protocol) ? u : null; } catch { return null; } }

// Replies are never parsed as HTML. Names that are on the map become buttons that open them.
function inline(text, cites) {
  const names = Object.values(map.branches).map(b => b.name).filter(n => n.length > 5).sort((a, b) => b.length - a.length);
  const any = names.length ? '|\\b(?:' + names.map(n => n.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')\\b' : '';
  return text.split(new RegExp(`(\\*\\*[^*]+\\*\\*|\\s*\\[\\d+\\]${any})`, 'i')).filter(Boolean).map(part => {
    const plain = part.replace(/^\*\*(.+)\*\*$/, '$1'), key = bKey(plain);
    if (map.branches[key.slice(2)]) return el('button', { className: 'to', textContent: plain, onclick: () => open(key) });
    if (plain !== part) return el('strong', { textContent: plain });
    const mark = part.match(/^\s*\[(\d+)\]$/);
    if (!mark) return part;
    const c = cites[mark[1] - 1], url = c && safe(c.url);
    return url ? el('sup', {}, el('a', { href: url.href, target: '_blank', rel: 'noopener noreferrer', textContent: mark[1], title: c.title || url.hostname })) : '';
  });
}
function theirs(text, cites = []) {
  const box = el('div', { className: 'it' });
  for (const block of text.split(/\n{2,}/)) {
    let list = null;
    for (const line of block.split('\n').filter(l => l.trim())) {
      const item = line.match(/^\s*[-*•]\s+(.*)/);
      if (!item) { list = null; box.append(el('p', {}, ...inline(line, cites))); continue; }
      if (!list) box.append(list = el('ul'));
      list.append(el('li', {}, ...inline(item[1], cites)));
    }
  }
  if (cites.length) box.append(el('p', { className: 'note' }, 'Sources: ', ...cites.flatMap((c, i) => {
    const url = safe(c.url);
    return url ? [i ? ', ' : '', el('a', { href: url.href, target: '_blank', rel: 'noopener noreferrer', textContent: `${i + 1} ${url.hostname.replace(/^www\./, '')}` })] : [];
  })));
  return put(box, { top: true });
}
function chips(...list) {
  log.querySelectorAll('.chips').forEach(x => x.remove());
  const box = el('div', { className: 'chips' }, ...list.filter(Boolean).map(([label, act]) => el('button', { textContent: label, onclick: () => { box.remove(); act(); } })));
  return box;
}

// A blob was tapped: open it on the map and say, in the chat, what it is and why it is there.
function open(key) {
  if (key === START) return $('say').focus();
  const type = key[0], id = key.slice(2), thing = type === 'r' ? map.reasons[id] : map.branches[id];
  if (!thing) return;
  const parent = type === 'b' && !isTop(id, thing) ? 'b:' + areaOf(thing) : key;
  if (focus !== parent) page = 0;
  focus = parent;
  selected = key;
  fresh.delete(key);
  layout();
  if (parent !== key && !blobs.has(key)) for (let i = 0; i < 9 && !blobs.has(key); i++) { page++; layout(); }
  card(key, thing, type, id);
}

function card(key, thing, type, id) {
  log.querySelectorAll('.card').forEach(x => x.remove());
  const look = type === 'r' ? 'drive' : thing.fit;
  const head = el('h3', {}, thing.name, el('span', { className: 'fit ' + (look === 'unsure' ? 'possible' : look), textContent: type === 'r' ? (thing.standing === 'said' ? 'You said it' : 'My hunch') : WORD[look] }));
  const said = type === 'r' ? thing.quotes : [...new Set([thing.liked_with, ...reasonsOf(thing).flatMap(r => map.reasons[r].quotes.slice(0, 1))].filter(Boolean))];
  const list = el('ul', {}, ...said.slice(0, 3).map(q => el('li', {}, el('span', { textContent: `“${q}”` }))),
    thing.refused_with && el('li', { className: 'no' }, el('span', { textContent: `“${thing.refused_with}”` })),
    thing.doubt && !thing.refused_with && el('li', { className: 'h' }, el('span', { textContent: thing.doubt })));
  const box = el('div', { className: 'it card' }, head, el('p', { textContent: type === 'r' ? thing.reading : thing.why }), list);
  const among = type === 'b' ? (isTop(id, thing) ? [] : kidsOf(areaOf(thing))) : [];
  if (among.length > 1) {
    const i = among.indexOf(id), go = d => open('b:' + among[(i + d + among.length) % among.length]);
    box.append(el('div', { className: 'walk' }, el('button', { textContent: 'Previous', onclick: () => go(-1) }), el('span', { textContent: `${i + 1} of ${among.length}` }), el('button', { textContent: 'Next', onclick: () => go(1) })));
  }
  const name = thing.name, say = text => () => send(text);
  const acts = type === 'r'
    ? [["That's right", say(`Yes, “${name}” is right about me.`)], ['Not quite', () => begin(`“${name}” isn't quite right. `)], ['What else is made of this?', say(`What other work is made of “${name}”?`)]]
    : thing.kind === 'area'
      ? [['Tell me about it', say(`Tell me about ${name}. Why me?`)], ['Branch out from here', say(`Show me more in ${name}.`)], !thing.refused_with && ['Not for me', () => begin(`${name} isn't for me, because `)]]
      : [["What's a day like?", say(`${name}: what is a day like?`)], ['More like this', say(`${name}: what else is like it?`)], !thing.refused_with && ['Not for me', () => begin(`${name} isn't for me, because `)]];
  box.append(chips(...acts));
  put(box, { top: true });
}
// Their reason is worth more than the verdict, so "not for me" starts a sentence they can finish.
function begin(text) {
  const box = $('say');
  box.value = text;
  box.focus();
  box.setSelectionRange(text.length, text.length);
  size();
}
function whole() { focus = selected = null; layout(); }

/* ---- what we learned ---- */
function learned() {
  const all = Object.entries(map.reasons);
  const order = r => (r.standing === 'wrong' ? 2 : 0) + (r.standing === 'hunch' ? 1 : 0);
  const cards = all.map(([id, r], i) => [id, r, i]).sort((a, b) => order(a[1]) - order(b[1]) || b[2] - a[2]).map(([id, r]) => {
    const n = el('div', { className: 'n' + (r.standing === 'wrong' ? ' gone' : '') + (fresh.has('r:' + id) ? ' new' : '') },
      el('i', { textContent: r.standing === 'wrong' ? 'Not right' : (r.pulls ? '' : 'Puts you off. ') + (r.standing === 'said' ? 'You said it' : 'My hunch') }),
      el('p', { textContent: r.reading || r.name }));
    if (r.standing !== 'wrong') n.append(el('button', { textContent: 'Not right?', onclick: () => begin(`“${r.name}” isn't right about me. `) }));
    return n;
  });
  const facts = map.facts.length && el('div', { className: 'n' }, el('i', { textContent: 'Your situation' }), el('p', { textContent: map.facts.slice(-5).join('. ') }));
  $('notes').replaceChildren(...cards, ...(facts ? [facts] : []));
  $('you').hidden = !cards.length && !facts;
  $('yousum').textContent = `What we learned about you (${all.filter(([, r]) => r.standing !== 'wrong').length})`;
}

/* ---- talking to the server ---- */
let userId = store.get('cc_user_id'), sessionId = null, busy = false, turn = 0;

function take(next) {
  if (!next || !next.reasons) return [];
  const added = Object.keys(next.branches).filter(k => !map.branches[k]).map(k => 'b:' + k);
  const reasons = Object.keys(next.reasons).filter(k => !map.reasons[k]).map(k => 'r:' + k);
  const first = !Object.keys(map.reasons).length && !Object.keys(map.branches).length;
  map = next;
  if (focus && !(focus[0] === 'r' ? map.reasons : map.branches)[focus.slice(2)]) focus = selected = null;
  for (const k of [...added, ...reasons]) if (!first) fresh.add(k);
  learned();
  layout();
  return added;
}

async function ensureUser() {
  if (userId) return;
  const res = await fetch('/users', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ display_name: 'Guest' }) });
  if (!res.ok) throw Object.assign(new Error('user'), { status: res.status });
  userId = (await res.json()).user_id;
  store.set('cc_user_id', userId);
}

function status(text) { $('state').hidden = !text; $('state').textContent = text || ''; }
function lock(on) { busy = on; $('send').disabled = $('add-send').disabled = on; }

async function send(raw, { stream = null, again = false } = {}) {
  const text = raw.trim();
  if (!text || busy) return;
  lock(true);
  const me = ++turn;
  fresh.clear();
  if (!stream) { $('say').value = ''; size(); }
  log.querySelectorAll('.chips').forEach(x => x.remove());
  if (!again) mine(text);
  const wait = put(el('div', { className: 'note', textContent: 'Reading your message' }));
  let replied = false;
  const reply = data => {
    if (replied) return;
    replied = true;
    wait.remove();
    sessionId = data.session_id || sessionId;
    take(data.map);
    theirs(data.response, data.citations || []);
    lock(false);
    if (matchMedia('(pointer: fine)').matches) $('say').focus({ preventScroll: true });
  };
  try {
    await ensureUser();
    const res = stream || await fetch('/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ user_id: userId, message: text, atlas: true, ...(sessionId && { session_id: sessionId }) }) });
    if (!res.ok) throw Object.assign(new Error('chat'), { status: res.status });
    for await (const [kind, data] of events(res)) {
      if (kind === 'progress' && data.step === 'reply') { reply(data.detail); if (me === turn) status('Looking further for you'); continue; }
      if (kind === 'progress') { if (!replied) wait.textContent = data.label; continue; }
      if (data.error) throw new Error(data.error);
      const settled = { response: data.response, session_id: data.session_id, citations: data.citations, map: data.portrait };
      if (!replied) reply(settled);
      else if (me === turn) grown(take(data.portrait));
    }
    if (!replied) throw new Error('no reply');
  } catch (err) {
    console.error(err);
    if (!replied) {
      wait.remove();
      const box = el('div', { className: 'it', role: 'alert' }, el('p', { textContent: err.status === 429 ? "That's a lot of messages in a short time. Try again in a few minutes." : "That reply didn't arrive." }));
      box.append(chips(['Try again', () => { box.remove(); stream ? $('add').showModal() : send(text, { again: true }); }]));
      put(box);
      lock(false);
    }
  }
  if (me === turn) status('');
}
function grown(added) {
  const names = added.filter(k => map.branches[k.slice(2)]);
  if (!names.length) return;
  const show = names.slice(0, 3).flatMap((k, i) => [i ? ', ' : ' ', el('button', { textContent: map.branches[k.slice(2)].name, onclick: () => open(k) })]);
  put(el('div', { className: 'note' }, `New on your map:`, ...show, names.length > 3 ? ` and ${names.length - 3} more` : ''));
}
async function* events(res) {
  const reader = res.body.getReader(), dec = new TextDecoder();
  let buf = '';
  while (true) {
    const { done, value } = await reader.read();
    if (done) return;
    buf += dec.decode(value, { stream: true });
    const blocks = buf.split('\n\n');
    buf = blocks.pop();
    for (const block of blocks) {
      const line = block.split('\n').find(l => l.startsWith('data: '));
      if (line) yield [block.startsWith('event: progress') ? 'progress' : 'reply', JSON.parse(line.slice(6))];
    }
  }
}

/* ---- adding a CV ---- */
const ADD_ERRORS = {
  too_big: 'That file is over 4 MB. Try a smaller one, or paste the text.',
  locked: 'That PDF has a password on it. Save a copy without one, or paste the text.',
  no_text: "I can't find any text in that. If it's a scan or a photo, paste the text instead.",
  unsupported: "That doesn't open as a PDF, Word (.docx) or text file. Save it again, or paste the text.",
  not_about_you: 'I read it but found nothing about you in it. Was it the right file?',
  429: "That's a lot of files in a short time. Try again in an hour, or just tell me in the chat.",
  other: "That didn't work on my side. Try once more, or just tell me in the chat.",
};
async function addContext() {
  const file = $('add-file').files[0], text = $('add-text').value.trim();
  const fail = message => { $('add-error').textContent = message; $('add-error').hidden = false; };
  if (busy) return;
  if (!file && !text) return fail('Choose a file or paste some text first.');
  if (file && file.size > 4_000_000) return fail(ADD_ERRORS.too_big);
  $('add-error').hidden = true;
  $('add-send').textContent = 'Reading it';
  lock(true);
  try {
    await ensureUser();
    const query = new URLSearchParams({ user_id: userId, atlas: 'true', ...(sessionId && { session_id: sessionId }) });
    const res = await fetch('/added?' + query, { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: file || text });
    if (!res.ok) {
      const detail = await res.json().then(d => d.detail, () => null);
      return fail(ADD_ERRORS[res.status === 413 ? 'too_big' : res.status] || ADD_ERRORS[detail] || ADD_ERRORS.other);
    }
    $('add').close();
    $('add-file').value = $('add-text').value = '';
    lock(false);
    send(file ? 'Added: ' + file.name : 'Added some text about me', { stream: res });
  } catch (err) {
    console.error(err);
    fail(ADD_ERRORS.other);
  } finally {
    $('add-send').textContent = 'Add it';
    if (!$('add-error').hidden) lock(false);
  }
}

/* ---- start ---- */
function size() { const s = $('say'); s.style.height = 'auto'; s.style.height = Math.min(s.scrollHeight + 3, 140) + 'px'; }
function greet() {
  theirs(OPENING);
  put(chips(['Add a CV or LinkedIn', () => $('add').showModal()]));
}
$('back').onclick = whole;
$('f').onsubmit = e => { e.preventDefault(); send($('say').value); };
$('say').oninput = size;
$('say').onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send($('say').value); } };
document.querySelectorAll('[data-add],#more-btn').forEach(b => { b.onclick = () => { $('add-error').hidden = true; $('add').showModal(); }; });
document.querySelectorAll('[data-new]').forEach(b => { b.onclick = () => { $('add').close(); if (busy) return; sessionId = null; turn++; status(''); log.replaceChildren(); whole(); theirs('New chat, same map. What do you want to look at?'); }; });
$('add-close').onclick = () => $('add').close();
$('add-send').onclick = addContext;
document.addEventListener('visibilitychange', kick);
calm.addEventListener('change', layout);
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', palette);
if (matchMedia('(max-width:760px)').matches) $('you').open = false;
new ResizeObserver(() => {
  W = $('map').clientWidth;
  H = $('map').clientHeight;
  dpr = Math.min(devicePixelRatio || 1, W < 560 ? 2 : 1.5);
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  layout();
}).observe($('map'));
palette();
(async () => {
  try {
    const res = userId && await fetch('/atlas?' + new URLSearchParams({ user_id: userId }));
    const saved = res && res.ok && await res.json();
    if (saved && saved.turns.length) {
      sessionId = saved.session_id;
      take(saved.map);
      saved.turns.forEach(t => { mine(t.student); theirs(t.mentor, t.citations || []); });
      return;
    }
  } catch (err) { console.error(err); }
  greet();
})();
}
