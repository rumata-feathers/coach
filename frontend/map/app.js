'use strict';
// The career map page (docs/atlas.md): two living maps, of work and of the person, beside a
// chat. The server owns both; this page lays them out with layout.js, draws them with
// liquid.js, and turns taps into branches, answers and messages.
{
const $ = id => document.getElementById(id);
const calm = matchMedia('(prefers-reduced-motion: reduce)');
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
let map = { facts: [], reasons: {}, branches: {}, offers: {}, scores: {} };
let view = 'work';              // or 'me', the map of the person
let blobs = new Map();          // key -> blob on screen, kept between updates so nothing jumps
let links = [];                 // [key, key]
let selected = null, growing = null, started = false;
let fresh = new Set();
const opened = new Set();       // blobs whose inside stays visible
const ring = { work: [], me: [] };

const START = 'you';
const HUBS = { pull: 'What pulls you', push: 'What puts you off', fact: 'Your situation' };
const idOf = key => key.slice(2);
const bKey = name => 'b:' + slug(name);
// The server's score for a branch (models.py), in half steps; undefined while nobody can tell.
const half = s => s === undefined ? s : Math.round(s * 2) / 2;
const fitOf = id => half(map.scores[id]);
const look = id => (fitOf(id) === undefined ? 'none' : 'f' + Math.floor(fitOf(id)));
const fitWord = id => (fitOf(id) === undefined ? 'Not rated yet' : `${fitOf(id)} of 5`);
const parentOf = (id, seen = new Set()) => {
  const b = map.branches[id], up = b && b.parent && slug(b.parent);
  if (!up || up === id || !map.branches[up] || seen.has(up)) return null;
  // Two blobs that claim to hold each other would hide both.
  for (let k = up, n = 0; k && n < 20; n++) { if (k === id) return null; const p = map.branches[k]?.parent; k = p ? slug(p) : ''; }
  return up;
};
const byFit = ([x], [y]) => (map.scores[y] ?? 2.4) - (map.scores[x] ?? 2.4);
const kidsOf = id => Object.entries(map.branches).filter(([k]) => k !== id && parentOf(k) === id).sort(byFit).map(([k]) => k);
const reasonsOf = b => b.because.map(slug).filter(k => map.reasons[k] && map.reasons[k].standing !== 'wrong');
const openOffers = () => Object.entries(map.offers).filter(([, o]) => !o.refused);

function drivesOf(id) {
  const count = {};
  for (const k of [id, ...kidsOf(id)]) for (const r of reasonsOf(map.branches[k])) if (map.reasons[r].pulls) count[r] = (count[r] || 0) + (k === id ? 2 : 1);
  return Object.entries(count).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([r]) => r);
}
function thingAt(key) {
  const id = idOf(key);
  return { b: map.branches, r: map.reasons, o: map.offers }[key[0]]?.[id] || (key[0] === 'h' ? { name: HUBS[id] } : key[0] === 'f' ? { name: map.facts[id] } : null);
}
const upOf = key => {
  if (key[0] === 'b') { const p = parentOf(idOf(key)); return p && 'b:' + p; }
  const up = view === 'me' && thingAt(key)?.under && 'r:' + slug(thingAt(key).under);
  return up && up !== key && map.reasons[idOf(up)] ? up : null;
};

// The blobs of the map that is on screen, as layout.js wants them.
function gather() {
  const isOpen = key => opened.has(key);
  if (view === 'me') return gatherMe(isOpen);
  const node = id => {
    const b = map.branches[id], kids = kidsOf(id), key = 'b:' + id, job = b.kind !== 'area';
    return { key, job, name: b.name, look: look(id), size: (job ? 0.84 : 1.06) * (b.liking === 'more' ? 1.12 : b.liking === 'less' ? 0.86 : 1), far: 1 - (map.scores[id] ?? 2) / 5,
      sub: [fitOf(id) === undefined ? '' : `${fitOf(id)}/5`, kids.length && !isOpen(key) ? `${kids.length} inside` : ''].filter(Boolean).join(', '),
      label: fitWord(id) + (b.liking ? `, you want ${b.liking} like this` : ''), near: drivesOf(id).map(k => 'r:' + k), kids: isOpen(key) ? kids.map(node) : [] };
  };
  const tops = Object.keys(map.branches).filter(k => !parentOf(k)).map(node);
  const main = new Set(tops.map(t => t.near[0]));
  const drives = Object.entries(map.reasons).filter(([, r]) => r.pulls && r.standing !== 'wrong');
  // Every reason is on the map of you; this one shows those that lead somewhere.
  const hubs = drives.filter(([k]) => drives.length <= 6 || main.has('r:' + k) || selected === 'r:' + k)
    .map(([k, r]) => ({ key: 'r:' + k, name: r.name, look: 'drive', size: 0.94, sub: '', label: 'drives you' }));
  const shown = new Set(hubs.map(h => h.key));
  for (const t of tops) t.near = t.near.filter(k => shown.has(k));
  return { hubs, tops };
}
function gatherMe(isOpen) {
  if (!started) return { hubs: [], tops: [] };
  const hubs = Object.entries(HUBS).map(([k, name]) => ({ key: 'h:' + k, name, look: 'drive', size: 1.02, sub: '', label: 'group' }));
  const items = [
    ...Object.entries(map.reasons).filter(([, r]) => r.standing !== 'wrong').map(([id, r]) => ({ key: 'r:' + id, name: r.name, look: r.standing === 'said' ? 'known' : 'hunch', size: 0.96, far: r.standing === 'said' ? 0 : 0.5, sub: '', label: r.standing === 'said' ? 'You said it' : 'My hunch', hub: r.pulls ? 'pull' : 'push' })),
    ...map.facts.map((f, i) => ({ key: 'f:' + i, name: f, look: 'known', job: true, size: 0.96, far: 0.1, sub: '', label: 'Your situation', hub: 'fact' })),
    ...openOffers().map(([id, o]) => ({ key: 'o:' + id, name: o.name, look: 'none', size: 0.84, far: 1, sub: 'You?', label: 'Is this you?', hub: o.side })),
  ];
  const keys = new Set(items.map(i => i.key));
  const top = i => { const up = upOf(i.key); return !up || !keys.has(up); };
  const inside = i => ({ ...i, near: ['h:' + i.hub], kids: items.filter(x => upOf(x.key) === i.key).map(inside) });
  return { hubs, tops: items.filter(top).map(inside) };
}

/* ---- layout and camera ---- */
// Blobs live in places that zooming does not touch. What scrolling changes is one number,
// the scale: how far apart those places are drawn. Blobs grow less than distances, so scrolling
// in spreads the map and scrolling out pulls it into one drop, without anything being rearranged.
let W = 1, H = 1, dpr = 1, zoom = 1, fits = 1, scale = 0, goal = 1;
const cam = { x: 0, y: 0, tx: 0, ty: 0 };
const grow = s => Math.max(0.74, Math.min(1.5, Math.pow(s, 0.45)));
let focus = null;               // the blob being looked at: what it is connected to stays on screen

// Where the person has put blobs. Kept on this device, for this person.
let places = { work: {}, me: {} };
function loadPlaces() {
  try {
    places = { work: {}, me: {}, ...JSON.parse(store.get('cc_places_' + userId) || '{}') };
  } catch (err) { console.error(err); }
}
const hanging = key => [...blobs.values()].filter(b => b.from === key && b.key !== key);
const family = (key, out = new Set()) => { if (!out.has(key)) { out.add(key); hanging(key).forEach(b => family(b.key, out)); } return out; };

function layout({ look = false } = {}) {
  const unit = Math.max(W < 560 ? 38 : 42, Math.min(60, Math.sqrt(W * H) * 0.062));
  const { hubs, tops } = gather();
  const measure = n => Object.assign(n, { r: unit * n.size, room: unit * n.size * (n.job ? 1.16 : 1), kids: (n.kids || []).map(measure) });
  const you = { key: START, r: unit * (hubs.length || tops.length ? 0.9 : 1.6) };
  const { spots, order } = Layout.arrange({ you, hubs: hubs.map(measure), tops: tops.map(measure), before: ring[view], pins: places[view] }, W, H);
  ring[view] = order;
  // A map that grows must not slide away from the blob they are looking at.
  const held = blobs.get(selected), was = held && { x: held.tx - cam.tx, y: held.ty - cam.ty };
  const next = new Map(), add = (n, from) => {
    const old = blobs.get(n.key), b = Object.assign(old || {}, n, { home: spots.get(n.key) });
    b.from = from;
    next.set(n.key, b);
    links.push([from, n.key]);
    (n.kids || []).forEach(k => add(k, n.key));
  };
  links = [];
  next.set(START, Object.assign(blobs.get(START) || {}, { key: START, name: 'You', look: 'drive', job: false, sub: hubs.length || tops.length ? '' : 'Say hello', label: view === 'work' ? 'open the map of you' : 'you', home: spots.get(START) }));
  hubs.forEach(h => add(h, START));
  tops.forEach(t => add(t, t.near[0] || START));
  // The second reasons of a chosen blob show only while it is chosen.
  const chosen = next.get(selected);
  if (chosen?.near) for (const k of chosen.near.slice(1)) links.push([k, selected]);
  blobs = next;
  const edge = [...spots.values()].reduce((m, s) => [Math.max(m[0], Math.abs(s.x) + s.r), Math.max(m[1], Math.abs(s.y) + s.r)], [1, 1]);
  if (!opened.size) fits = Math.max(0.6, Math.min(1.12, (W / 2 - 12) / edge[0], (H / 2 - (W < 560 ? 40 : 54)) / edge[1]));
  if (selected || !blobs.has(focus)) focus = blobs.has(selected) ? selected : null;
  aim();
  for (const b of blobs.values()) {
    if (b.x === undefined) {
      const from = blobs.get(b.from);
      Object.assign(b, { x: from?.x ?? b.home.x, y: from?.y ?? b.home.y, px: b.pull.x, py: b.pull.y, r: calm.matches ? b.at.r : 2, vx: 0, vy: 0, vr: 0 });
    }
  }
  const now = blobs.get(selected);
  if (look && now) keepIn(true);
  else if (was && now) Object.assign(cam, { tx: now.tx - was.x, ty: now.ty - was.y });
  settle();
  buttons();
  kick();
}
const scaleAt = z => fits * Math.min(z, 1 + (z - 1) * 0.6);
// The part of the map that nothing lies over.
const margins = () => (W < 560 ? { x: 10, top: 56, bottom: 62 } : { x: 24, top: 84, bottom: 78 });
const connected = key => links.filter(l => l.includes(key)).map(([a, b]) => blobs.get(a === key ? b : a)).filter(Boolean);
// The box around some blobs: their middles at this scale, and their own size.
function box(list, s, at) {
  const e = { l: Infinity, r: -Infinity, t: Infinity, b: -Infinity };
  for (const b of list) {
    const r = b.at.r * grow(s), w = r * (b.job ? 1.25 : 1), h = r * (b.job ? 0.74 : 1), p = b[at];
    Object.assign(e, { l: Math.min(e.l, p.x * s - w), r: Math.max(e.r, p.x * s + w), t: Math.min(e.t, p.y * s - h), b: Math.max(e.b, p.y * s + h) });
  }
  return e;
}
// Turn places into targets at this zoom. The blob in focus and what it is connected to spread only
// as far as the screen allows, and take along what hangs from them; the rest of the map moves on.
function aim() {
  goal = scaleAt(zoom);
  if (!scale) scale = goal;
  for (const b of blobs.values()) b.at = { x: b.home.x, y: b.home.y, r: b.home.r };
  const middle = blobs.get(focus), near = middle ? connected(focus) : [];
  if (near.length) {
    const m = margins(), ok = s => { const e = box([middle, ...near], s, 'home'); return e.r - e.l <= W - 2 * m.x && e.b - e.t <= H - m.top - m.bottom; };
    let held = goal;
    while (held > fits && !ok(held)) held = Math.max(fits, held * 0.97);
    const k = held / goal - 1;
    if (k < 0) {
      const fixed = new Set([focus, ...near.map(b => b.key)]);
      for (const b of [middle, ...near]) b.at.r *= grow(held) / grow(goal);
      for (const b of near) {
        const dx = (b.home.x - middle.home.x) * k, dy = (b.home.y - middle.home.y) * k;
        const move = n => { n.at.x += dx; n.at.y += dy; hanging(n.key).filter(c => !fixed.has(c.key)).forEach(move); };
        move(b);
      }
    }
  }
  for (const b of blobs.values()) {
    b.tx = b.at.x * goal;
    b.ty = b.at.y * goal;
    b.pull = { x: b.tx - b.home.x * goal, y: b.ty - b.home.y * goal };
  }
  // Pulled together, blobs lie over each other. The first one keeps its name.
  const named = [];
  for (const b of blobs.values()) {
    const near = n => (n.at.r + b.at.r) * grow(goal);
    b.covered = b.key !== selected && named.some(n => Math.abs(n.tx - b.tx) < near(n) * 0.74 && Math.abs(n.ty - b.ty) < near(n) * 0.5);
    if (!b.covered) named.push(b);
  }
}
function settle() {
  const far = [...blobs.values()].reduce((m, b) => [Math.max(m[0], Math.abs(b.tx)), Math.max(m[1], Math.abs(b.ty))], [0, 0]);
  cam.tx = Math.max(-far[0], Math.min(far[0], cam.tx));
  cam.ty = Math.max(-far[1], Math.min(far[1], cam.ty));
  if (!calm.matches) return;
  scale = goal;
  Object.assign(cam, { x: cam.tx, y: cam.ty });
  for (const b of blobs.values()) Object.assign(b, { x: b.home.x, y: b.home.y, px: b.pull.x, py: b.pull.y, r: b.at.r });
}
// Move the view so that the blob in focus and what it is connected to are on screen.
function keepIn(middle = false) {
  const b = blobs.get(focus);
  if (!b) return;
  const m = margins(), e = box([b, ...connected(focus)], goal, 'at');
  const side = (now, lo, hi, size, before, after) => {
    const min = hi - (size / 2 - after), max = lo + (size / 2 - before);
    return middle || min > max ? (min + max) / 2 : Math.max(min, Math.min(max, now));
  };
  cam.tx = side(cam.tx, e.l, e.r, W, m.x, m.x);
  cam.ty = side(cam.ty, e.t, e.b, H, m.top, m.bottom);
  if (focus !== selected) return;
  // Whatever does not fit, the chosen blob and its two buttons are always in view.
  const own = box([b], goal, 'at'), within = (now, lo, hi, size, before, after) => Math.min(lo + size / 2 - before, Math.max(hi - size / 2 + after, now));
  cam.tx = within(cam.tx, own.l, own.r, W, m.x, m.x);
  cam.ty = within(cam.ty, own.t, own.b, H, m.top, m.bottom + 56);
}
// Zoom, keeping the point under the pointer where it is.
function zoomTo(next, px = W / 2, py = H / 2) {
  const was = goal, off = b => Math.hypot(W / 2 + b.tx - cam.tx - px, H / 2 + b.ty - cam.ty - py);
  const closer = next > zoom;
  // While one zoom goes on it keeps its blob, so nothing changes sides halfway.
  if (selected) focus = selected;
  else if (closer && performance.now() - zoomed > 500) focus = [...blobs.values()].sort((a, b) => off(a) - off(b))[0]?.key || null;
  zoomed = performance.now();
  zoom = Math.max(0.35, Math.min(3, next));
  aim();
  const k = goal / was, dx = px - W / 2, dy = py - H / 2;
  cam.tx = (cam.tx + dx) * k - dx;
  cam.ty = (cam.ty + dy) * k - dy;
  if (closer) keepIn();
  learnedTo('zoom');
  settle();
  kick();
}
let zoomed = 0;
const screen = b => ({ x: W / 2 + b.x * scale + b.px - cam.x, y: H / 2 + b.y * scale + b.py - cam.y, r: b.r * grow(scale) });

/* ---- real buttons over the liquid ---- */
const made = {};
let tapped = {};
function buttons() {
  for (const key in made) if (!blobs.has(key)) { made[key].remove(); delete made[key]; }
  for (const [key, b] of blobs) {
    let e = made[key];
    if (!e) {
      e = made[key] = el('button');
      $('blobs').append(e);
      e.onclick = v => {
        if (moved) return;
        // The first tap moves the map, so the second counts by where the pointer is, not by blob.
        const now = v.timeStamp, twice = tapped.key && now - tapped.at < 450 && v.detail && Math.hypot(v.clientX - tapped.x, v.clientY - tapped.y) < 30;
        const first = tapped.key;
        tapped = twice ? {} : { key, at: now, x: v.clientX, y: v.clientY };
        twice ? twiceOn(first) : open(key);
      };
    }
    e.className = ['b', b.look, b.job && 'job', fresh.has(key) && 'fresh'].filter(Boolean).join(' ');
    e.replaceChildren(el('span', { textContent: b.name }), el('small', { textContent: b.sub }));
    e.setAttribute('aria-label', `${b.name}, ${b.label}${fresh.has(key) ? ', new' : ''}`);
    e.setAttribute('aria-pressed', String(selected === key));
  }
  const empty = blobs.size === 1;
  $('tabs').hidden = empty && view === 'work';
  for (const b of $('tabs').children) b.setAttribute('aria-pressed', String(b.value === view));
  $('back').hidden = !selected && zoom === 1 && !cam.tx && !cam.ty;
  $('zoom').hidden = empty;
  $('branch').hidden = !selected || !canBranch(selected);
  $('key').hidden = empty || view === 'me' || !$('branch').hidden || !Object.keys(map.branches).length;
  hint();
  scope();
  likes();
  card(selected);
}
// One tip at a time, until they have done it once.
function learnedTo(what) { if (!store.get('cc_did_' + what)) { store.set('cc_did_' + what, '1'); hint(); } }
function hint() {
  const touch = matchMedia('(pointer: coarse)').matches;
  const twice = touch ? 'Double-tap' : 'Double-click';
  const tip = blobs.size === 1 ? 'It starts empty and grows from what you say.'
    : view === 'me' && openOffers().length && !store.get('cc_did_yes') ? `${twice} an outlined blob if it's you.`
    : Object.keys(map.scores).length && !store.get('cc_did_like') ? 'Click a blob, then More or Less of work like it.'
    : !store.get('cc_did_branch') ? `${twice} a blob to branch out from it.`
      : !store.get('cc_did_zoom') ? `${touch ? 'Pinch' : 'Scroll'} to spread the map or pull it together.`
        : !store.get('cc_did_move') ? 'Drag a blob to put it where you like.' : '';
  $('hint').hidden = !tip;
  $('app').classList.toggle('tipped', !!tip && blobs.size > 1);
  $('hint').textContent = tip;
  $('hint').className = blobs.size === 1 ? '' : 'tip';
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
  ink = { drive: rgb('--ink'), ground: rgb('--bg'), none: rgb('--open'), known: rgb('--known'), hunch: rgb('--hunch') };
  for (let i = 0; i < 6; i++) ink['f' + i] = rgb('--f' + i);
  kick();
}
const widths = {};
let clock = 0;
function draw() {
  const seen = [], away = e => { e.style.transform = 'translate(-999px,-999px)'; };
  for (const b of blobs.values()) {
    const e = made[b.key];
    if (!e || b.x === undefined) continue;
    b.seen = screen(b);
    if (b.key === selected) under(b);
    const w = b.seen.r * 1.3;
    if (b.seen.x > -w && b.seen.x < W + w && b.seen.y > -w && b.seen.y < H + w) seen.push(b); else away(e);
  }
  // The shader takes a fixed number: what is nearest the middle of the screen wins. They are
  // drawn in the order of the map, because melting depends on the order.
  const off = b => Math.hypot(b.seen.x - W / 2, b.seen.y - H / 2), room = Liquid.MAX_NODES - 4;
  const drawn = new Set((seen.length > room ? [...seen].sort((a, b) => off(a) - off(b)).slice(0, room) : seen).map(b => b.key));
  const shown = seen.filter(b => drawn.has(b.key) || away(made[b.key]));
  for (const b of shown) {
    const e = made[b.key], R = b.home.r, w = R * (b.job ? 2.5 : 2), h = R * (b.job ? 1.48 : 2);
    // The name is set once for its blob and then only scaled, so words never change lines on the way.
    if (b.set !== b.name + R) {
      b.set = b.name + R;
      e.style.width = w + 'px';
      e.style.height = h + 'px';
      const longest = Math.max(...b.name.split(/[\s-]+/).map(x => x.length), Math.sqrt(Math.min(b.name.length, 40) * 3.4));
      e.style.fontSize = Math.max(10.5, Math.min(b.job ? 16 : 20, w * (b.look === 'drive' ? 0.76 : 0.84) / (longest * 0.56))) + 'px';
      e.classList.toggle('tight', R < (b.job ? 40 : 36));
    }
    e.style.transform = `translate(${b.seen.x - w / 2}px,${b.seen.y - h / 2}px) scale(${b.seen.r / R})`;
    e.classList.toggle('covered', b.covered);
    const to = ink[b.look];
    b.colour = b.colour && !calm.matches ? b.colour.map((v, i) => v + (to[i] - v) * 0.1) : [...to];
    b.phase ??= [...b.key].reduce((t, c) => (t * 31 + c.charCodeAt(0)) % 997, 7) / 997;
    Object.assign(b.seen, { colour: b.colour, phase: b.phase, open: b.look === 'none' ? 1 : 0, shape: b.job ? 2 : b.look === 'drive' ? 0 : 1 });
  }
  const lines = links.filter(([a, c]) => drawn.has(a) || drawn.has(c)).map(([a, c]) => {
    const k = a + c, x = blobs.get(a), y = blobs.get(c);
    const to = selected && (a === selected || c === selected) ? 4 : 1.7;
    widths[k] = calm.matches ? to : (widths[k] ?? 0) + (to - (widths[k] ?? 0)) * 0.1;
    return { a: x.seen || { x: -99, y: -99 }, b: y.seen || { x: -99, y: -99 }, w: widths[k] };
  });
  const buds = drawn.has(growing) ? budding(blobs.get(growing).seen) : [];
  liquid.draw([...shown.map(b => b.seen), ...buds], lines, { time: clock, dpr, ink: ink.drive, ground: ink.ground, melt: 0.42 + Math.max(0, 1 - zoom) * 0.9 });
}
// The buttons go along under the chosen blob, and stay on the map.
function under(b) {
  const e = $('like');
  if (e.hidden) return;
  const w = e.offsetWidth, h = e.offsetHeight, tall = b.seen.r * (b.job ? 0.74 : 1) + 12, m = margins();
  const below = b.seen.y + tall, y = below + h < H - m.bottom + 14 ? below : b.seen.y - tall - h;
  e.style.transform = `translate(${Math.max(8, Math.min(W - w - 8, b.seen.x - w / 2))}px,${Math.max(8, Math.min(H - h - 8, y))}px)`;
}
// While new branches load, drops swell out of the blob, almost break off, and sink back.
function budding(from) {
  return [0, 1, 2, 3].map(i => {
    const out = calm.matches ? 0.8 : Math.sin(clock * 2.1 + i * 1.9) * 0.5 + 0.5, a = i * 1.57 + clock * 0.5;
    const reach = from.r * (0.75 + out * 0.75), wide = from.job ? 1.2 : 1;
    return { x: from.x + Math.cos(a) * reach * wide, y: from.y + Math.sin(a) * reach, r: from.r * (0.34 - out * 0.1), shape: 1, colour: from.colour || ink.drive, open: 0 };
  });
}
function step(dt) {
  // Springs without overshoot: a blob goes to its place and stops.
  for (const b of blobs.values()) {
    const go = (at, v, to) => { const a = at - to, c = (b[v] + 11 * a) * dt, drop = Math.exp(-11 * dt); b[v] = (b[v] - 11 * c) * drop; return to + (a + c) * drop; };
    b.x = go(b.x, 'vx', b.home.x);
    b.y = go(b.y, 'vy', b.home.y);
    b.r = Math.max(1, go(b.r, 'vr', b.at.r));
  }
  // Scale, pull and view move at one pace, so on a zoom everything travels in a straight line
  // and the point under the pointer stays still.
  const ease = 1 - Math.exp(-(fingers.size ? 45 : 12) * dt);
  scale += (goal - scale) * ease;
  for (const b of blobs.values()) { b.px += (b.pull.x - b.px) * ease; b.py += (b.pull.y - b.py) * ease; }
  cam.x += (cam.tx - cam.x) * ease;
  cam.y += (cam.ty - cam.y) * ease;
}
let frame = 0, last = 0;
function tick(now) {
  frame = 0;
  const dt = Math.min(0.033, (now - last) / 1000 || 0.016);
  last = now;
  if (!calm.matches) { clock += dt; step(dt); }
  draw();
  if (!calm.matches && !document.hidden && blobs.size) kick();
}
function kick() { if (!frame) frame = requestAnimationFrame(tick); }

/* ---- moving around: drag the map or a blob, scroll, pinch ---- */
const fingers = new Map();
let moved = false, pinch = null, grabbed = null;
const between = () => { const [a, b] = [...fingers.values()]; return { d: Math.hypot(a.x - b.x, a.y - b.y) || 1, x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }; };
const local = v => { const m = $('map').getBoundingClientRect(); return { x: v.clientX - m.left, y: v.clientY - m.top }; };
$('map').addEventListener('pointerdown', v => {
  if (v.target.closest('#top,#key,#branch,#zoom,#like')) return;
  if (!fingers.size) moved = false;
  fingers.set(v.pointerId, local(v));
  const on = Object.keys(made).find(k => made[k].contains(v.target));
  grabbed = fingers.size === 1 && on !== START && on || null;
  if (fingers.size === 2) { drop(); pinch = between(); moved = true; }
});
addEventListener('pointermove', v => {
  const was = fingers.get(v.pointerId);
  if (!was) return;
  const now = local(v);
  if (fingers.size === 1 && !moved && Math.hypot(now.x - was.x, now.y - was.y) < 6) return;
  if (!moved) { moved = true; $('back').hidden = false; }
  fingers.set(v.pointerId, now);
  if (fingers.size === 2) {
    const p = between();
    cam.tx -= p.x - pinch.x;
    cam.ty -= p.y - pinch.y;
    zoomTo(zoom * p.d / pinch.d, p.x, p.y);
    pinch = p;
    return;
  }
  if (grabbed) return carry((now.x - was.x) / scale, (now.y - was.y) / scale);
  cam.tx -= now.x - was.x;
  cam.ty -= now.y - was.y;
  settle();
  kick();
});
// A blob goes with the pointer, and what hangs from it follows.
let carried = false;
function carry(dx, dy) {
  const b = blobs.get(grabbed);
  if (!b) return;
  carried = true;
  for (const k of family(grabbed)) { const h = blobs.get(k).home; h.x += dx; h.y += dy; }
  aim();
  Object.assign(b, { x: b.home.x, y: b.home.y, px: b.pull.x, py: b.pull.y, vx: 0, vy: 0 });
  kick();
}
// Let go, and it stays there. The others make room.
function drop() {
  const key = grabbed;
  grabbed = null;
  if (!carried) return;
  carried = false;
  for (const k of family(key)) {
    const b = blobs.get(k);
    if (k === key || places[view][k] || (key[0] === 'r' || key[0] === 'h') && b.from === key) places[view][k] = { x: b.home.x, y: b.home.y };
  }
  store.set('cc_places_' + userId, JSON.stringify(places));
  learnedTo('move');
  layout();
}
for (const end of ['pointerup', 'pointercancel']) addEventListener(end, v => {
  // A tap on nothing lets go of the blob, and the chat is about the whole map again.
  if (fingers.delete(v.pointerId) && end === 'pointerup' && !moved && !v.target.closest('.b,button,input')) {
    if (tapped.key && v.timeStamp - tapped.at < 450) { const key = tapped.key; tapped = {}; twiceOn(key); }
    else if (selected && $('map').contains(v.target)) { selected = null; layout(); }
  }
  if (!fingers.size) drop();
  if (!fingers.size) setTimeout(() => { moved = false; });
});
$('map').addEventListener('wheel', v => {
  v.preventDefault();
  const p = local(v), by = v.deltaY * (v.deltaMode ? 24 : 1);
  zoomTo(zoom * Math.exp(-Math.max(-160, Math.min(160, by)) * (v.ctrlKey ? 0.01 : 0.0022)), p.x, p.y);
  $('back').hidden = false;
}, { passive: false });
$('blobs').addEventListener('focusin', v => {
  const key = Object.keys(made).find(k => made[k] === v.target), b = blobs.get(key);
  if (!b || fingers.size || !v.target.matches(':focus-visible')) return;
  cam.tx = b.tx;
  cam.ty = b.ty;
  settle();
  kick();
});

/* ---- branching: a double click, or the button ---- */
const canBranch = key => 'brh'.includes(key[0]) && !(view === 'me' && key[0] === 'b');
// Twice on an open question about them means yes; on anything else it branches.
function twiceOn(key) {
  if (key[0] !== 'o') return branch(key);
  if (!map.offers[idOf(key)]) return;
  learnedTo('yes');
  answer(key, true);
}
let asking = false;
async function branch(key) {
  if (key === START) return show(view === 'work' ? 'me' : 'work');
  if (asking || !canBranch(key) || !userId) return;
  learnedTo('branch');
  asking = true;
  growing = selected = key;
  opened.add(key);
  layout();
  status(view === 'me' ? 'Thinking of what to ask' : 'Growing branches');
  const from = view;
  try {
    const next = await post('/atlas/branch', { key, reach: +$('reach').value, me: from === 'me' });
    const added = take(next.map);
    if (!added.length) say('Nothing new grew from there. Move the slider towards Wide and try again.');
    else if (selected === key) layout({ look: true });
    status('');
  } catch (err) {
    console.error(err);
    status('');
    say(err.status === 429 ? "That's a lot of branching in a short time. Try again in a few minutes." : "The branches didn't arrive. Try again.");
  }
  asking = false;
  growing = null;
  kick();
}
function say(text) { put(el('div', { className: 'note', role: 'alert', textContent: text })); }
async function post(path, body) {
  const res = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ user_id: userId, ...body }) });
  if (!res.ok) throw Object.assign(new Error(path), { status: res.status });
  return res.json();
}
function show(which) {
  if (view === which) return;
  view = which;
  selected = focus = null;
  blobs = new Map();
  opened.clear();
  zoom = 1;
  scale = 0;
  Object.assign(cam, { tx: 0, ty: 0, x: 0, y: 0 });
  $('app').dataset.view = which;
  layout();
}

/* ---- chat ---- */
const log = $('log');
function put(node, { top = false } = {}) {
  log.append(node);
  requestAnimationFrame(() => log.scrollTo({ top: top ? node.offsetTop - log.offsetTop - 12 : log.scrollHeight, behavior: calm.matches ? 'auto' : 'smooth' }));
  return node;
}
const mine = (text, about = '') => put(el('div', { className: 'me' }, about && el('small', { textContent: about }), text));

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
  const box = el('div', { className: 'chips' }, ...list.filter(Boolean).map(([label, act]) => el('button', { textContent: label, onclick: () => { box.remove(); act(); } })));
  return box;
}

// A blob was tapped: open it on the map, and say above the message box what it is and why it is there.
function open(key) {
  if (key === START) return blobs.size > 1 ? show(view === 'work' ? 'me' : 'work') : $('say').focus();
  if (view === 'me' ? key[0] === 'b' : 'hof'.includes(key[0])) show(view === 'me' ? 'work' : 'me');
  const thing = thingAt(key);
  if (!thing) return;
  // Close what was open unless it holds this one.
  const line = [];
  for (let k = key; k && !line.includes(k); k = upOf(k)) line.push(k);
  for (const k of opened) if (!line.includes(k)) opened.delete(k);
  line.forEach(k => opened.add(k));
  selected = key;
  read = null;
  fresh.delete(key);
  if (zoom < 0.9) zoom = 1;
  layout({ look: true });
}

const SAID = { said: 'You said it', hunch: 'My hunch', wrong: 'Not right' };
let read = null;                // the card they have answered: it makes room for the chat
// There is one card, for the chosen blob. It is not part of the chat, so clicking around leaves no trace.
function card(key) {
  const thing = key && key !== read && thingAt(key);
  $('card').hidden = !thing;
  if (!thing) return $('card').replaceChildren();
  const type = key[0], name = thing.name, tell = text => () => send(text), box = el('div', { className: 'it card' });
  const head = (look, word) => el('h3', {}, name, word && el('span', { className: 'fit ' + look, textContent: word }));
  const points = (...lines) => el('ul', {}, ...lines.filter(([, t]) => t).map(([c, t]) => el('li', { className: c }, el('span', { textContent: t }))));
  const quote = q => ['', q && `“${q}”`];
  if (type === 'b') {
    const said = [...new Set([thing.liked_with, ...reasonsOf(thing).flatMap(r => map.reasons[r].quotes.slice(0, 1))].filter(Boolean))];
    box.append(head(look(idOf(key)), fitWord(idOf(key))), el('p', { textContent: thing.why }),
      points(...said.slice(0, 3).map(quote), ['no', thing.refused_with && `“${thing.refused_with}”`], ['h', !thing.refused_with && thing.doubt]));
    walk(box, key);
    box.append(chips(thing.kind === 'area' ? ['Tell me about it', tell(`Tell me about ${name}. Why me?`)] : ["What's a day like?", tell(`${name}: what is a day like?`)],
      thing.liking && ['Say why', () => begin(`I want ${thing.liking} like ${name}, because `)]));
  } else if (type === 'r') {
    const sure = thing.standing === 'said';
    box.append(head(sure ? 'known' : 'hunch', SAID[thing.standing]), el('p', { textContent: thing.reading }), points(...thing.quotes.slice(0, 3).map(quote)),
      chips(['Not quite', () => begin(`“${name}” isn't quite right. `)]));
  } else if (type === 'o') {
    box.append(head('none', 'Is this you?'), el('p', { textContent: thing.reading }));
    walk(box, key);
    box.append(chips(['It depends', () => begin(`“${name}”: it depends. `)]));
  } else if (type === 'h') {
    box.append(head('known', ''), el('p', { textContent: { pull: 'What you enjoy or look for.', push: 'What drains you or puts you off.', fact: 'Where you are, what you have done, what you need.' }[idOf(key)] }));
  } else {
    box.append(el('p', { textContent: name }), chips(['This changed', () => begin(`This is no longer true: “${name}”. `)]));
  }
  const at = $('card').dataset.key === key ? $('card').scrollTop : 0;
  $('card').replaceChildren(box);
  $('card').dataset.key = key;
  $('card').scrollTop = at;
}
// Previous and Next, through what hangs from the same blob.
function walk(box, key) {
  const up = upOf(key);
  const among = key[0] === 'o' ? openOffers().filter(([, o]) => o.side === map.offers[idOf(key)].side).map(([id]) => 'o:' + id) : up ? kidsOf(idOf(up)).map(id => 'b:' + id) : [];
  if (among.length < 2) return;
  const i = among.indexOf(key), go = d => open(among[(i + d + among.length) % among.length]);
  box.append(el('div', { className: 'walk' }, el('button', { textContent: 'Previous', onclick: () => go(-1) }), el('span', { textContent: `${i + 1} of ${among.length}` }), el('button', { textContent: 'Next', onclick: () => go(1) })));
}
// Yes or no by tap, kept on the map without a word in the chat.
async function answer(key, yes) {
  const was = blobs.get(key);
  try {
    take((await post('/atlas/answer', { key, yes })).map);
  } catch (err) { console.error(err); return say("That didn't save. Try again."); }
  // What they said yes to stays where it is and turns solid.
  const now = key[0] !== 'o' || !yes ? null : map.reasons[idOf(key)] ? 'r:' + idOf(key) : 'f:' + (map.facts.length - 1);
  if (!now || !was || view !== 'me') return;
  const b = blobs.get(now);
  if (b && was.x !== undefined) {
    places.me[now] = { x: was.home.x, y: was.home.y };
    Object.assign(b, { x: was.x, y: was.y, px: was.px, py: was.py, r: was.r, colour: was.colour });
    fresh.delete(now);
  }
  selected = now;
  layout();
}
// More or less like this: shown at once, kept by the server, and the same button takes it back.
async function like(key, liking) {
  const id = idOf(key), b = map.branches[id], want = b.liking === liking ? null : liking;
  learnedTo('like');
  b.liking = want;
  likes();
  try {
    const before = { ...map.scores };
    take((await post('/atlas/like', { key, liking: want })).map);
    const moved = Object.keys(map.scores).filter(k => k !== id && half(map.scores[k]) !== half(before[k]));
    for (const k of moved) made['b:' + k]?.animate(calm.matches ? [] : [{ opacity: 1 }, { opacity: 0.35 }, { opacity: 1 }], 700);
    status(want && moved.length ? `${moved.length} similar ${moved.length > 1 ? 'ones' : 'one'} moved ${want === 'more' ? 'up' : 'down'} too` : '');
    clearTimeout(told);
    told = setTimeout(() => { if (/ moved /.test($('state').textContent)) status(''); }, 3000);
  } catch (err) { console.error(err); b.liking = liking === want ? null : liking; likes(); say("That didn't save. Try again."); }
}
let told = 0;
// The two buttons that hang under the chosen blob.
function likes() {
  const key = selected, thing = key && thingAt(key);
  const pair = !thing ? null : key[0] === 'b' ? [['Less', thing.liking === 'less', () => like(key, 'less')], ['More', thing.liking === 'more', () => like(key, 'more')]]
    : key[0] === 'o' || key[0] === 'r' && thing.standing === 'hunch' ? [['Not me', false, () => answer(key, false)], ["That's me", false, () => answer(key, true)]] : null;
  $('like').hidden = !pair;
  $('like').setAttribute('aria-label', key?.[0] === 'b' ? 'More or less work like this' : 'Is this you?');
  $('like').replaceChildren(...(pair || []).map(([text, on, act]) => { const b = el('button', { textContent: text, onclick: act }); b.setAttribute('aria-pressed', String(on)); return b; }));
}

// What the chat is about: the chosen blob, or everything.
const aboutName = () => (selected && thingAt(selected)?.name) || '';
function scope() {
  const name = aboutName();
  $('scope').replaceChildren(el('span', {}, 'Talking about ', el('b', { textContent: name || (view === 'me' ? 'you' : 'your whole map') })),
    ...(name ? [el('button', { type: 'button', textContent: 'Whole map', onclick: () => { selected = null; layout(); } })] : []));
  $('scope').dataset.look = name ? blobs.get(selected)?.look || '' : '';
  $('say').placeholder = name ? 'Ask about this' : 'Say anything';
}
// Their reason is worth more than the verdict, so "not for me" starts a sentence they can finish.
function begin(text) {
  const box = $('say');
  box.value = text;
  box.focus();
  box.setSelectionRange(text.length, text.length);
  size();
}
function whole() {
  selected = focus = null;
  opened.clear();
  zoom = 1;
  Object.assign(cam, { tx: 0, ty: 0 });
  layout();
}

/* ---- the best fitting jobs so far ---- */
function best() {
  const top = Object.entries(map.branches).filter(([id, b]) => b.kind !== 'area' && b.liking !== 'less' && fitOf(id) >= 3.5)
    .sort(byFit).slice(0, 12);
  $('best').hidden = !top.length;
  $('tops').replaceChildren(...top.map(([id, b]) => el('button', { onclick: () => open('b:' + id) }, el('i', { className: look(id), textContent: fitOf(id) }), b.name)));
}

/* ---- talking to the server ---- */
// ?as= opens a test person (frontend/try), and leaves the visitor's own map alone.
let userId = new URLSearchParams(location.search).get('as') || store.get('cc_user_id'), sessionId = null, busy = false, turn = 0;

function take(next) {
  if (!next || !next.reasons) return [];
  const news = (kind, type) => Object.keys(next[kind] || {}).filter(k => !map[kind][k]).map(k => type + k);
  const branches = news('branches', 'b:'), asked = news('offers', 'o:'), first = !started;
  if (!first) for (const k of [...branches, ...asked, ...news('reasons', 'r:')]) fresh.add(k);
  map = { offers: {}, scores: {}, ...next };
  started = true;
  if (selected && !thingAt(selected)) selected = null;
  best();
  layout();
  return [...branches, ...asked];
}

async function ensureUser() {
  if (userId) return;
  const res = await fetch('/users', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ display_name: 'Guest' }) });
  if (!res.ok) throw Object.assign(new Error('user'), { status: res.status });
  userId = (await res.json()).user_id;
  store.set('cc_user_id', userId);
}

function status(text) { $('state').hidden = !text; $('state').textContent = text || ''; }
// Two drops that run into each other and split again (map.css).
function waiting(text) {
  const words = el('span', { textContent: text });
  return Object.assign(el('div', { className: 'note wait' }, el('i', { className: 'goo', ariaHidden: 'true' }, el('b'), el('b')), words), { words });
}
function lock(on) { busy = on; $('send').disabled = $('add-send').disabled = on; }

async function send(raw, { stream = null, again = false } = {}) {
  const text = raw.trim();
  if (!text || busy) return;
  lock(true);
  const me = ++turn;
  fresh.clear();
  if (!stream) { $('say').value = ''; size(); }
  log.querySelectorAll('.chips').forEach(x => x.remove());
  const about = selected || '', name = aboutName();
  card(read = selected);
  if (!again) mine(text, name);
  const wait = put(waiting('Reading your message'));
  let replied = false, noted = 0;
  const reply = data => {
    if (replied) return;
    replied = true;
    wait.remove();
    sessionId = data.session_id || sessionId;
    take(data.map);
    theirs(data.response, data.citations || []);
    if (noted && view === 'work') put(el('div', { className: 'note' }, `${noted} new on `, el('button', { textContent: 'the map of you', onclick: () => show('me') })));
    lock(false);
    if (matchMedia('(pointer: fine)').matches) $('say').focus({ preventScroll: true });
  };
  try {
    await ensureUser();
    const res = stream || await fetch('/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ user_id: userId, message: text, atlas: true, about, ...(sessionId && { session_id: sessionId }) }) });
    if (!res.ok) throw Object.assign(new Error('chat'), { status: res.status });
    for await (const [kind, data] of events(res)) {
      if (kind === 'progress' && data.step === 'reply') { reply(data.detail); if (me === turn) { status('Looking further for you'); growing = blobs.has(about) ? about : START; } continue; }
      if (kind === 'progress' && data.step === 'map') {
        // What a document says about them. With no work on the map yet, the map of them is the one to watch.
        if (me !== turn) continue;
        const had = map.facts.length;
        if (!Object.keys(map.branches).length) show('me');
        take(data.detail.map);
        noted = map.facts.length - had;
        continue;
      }
      if (kind === 'progress') { if (!replied) wait.words.textContent = data.label; continue; }
      if (data.error) throw new Error(data.error);
      const settled = { response: data.response, session_id: data.session_id, citations: data.citations, map: data.portrait };
      if (!replied) reply(settled);
      else if (me === turn) grown(take(data.portrait));
      // The stream stays open while the server tidies up; for the person it is done.
      if (me === turn) { status(''); growing = null; kick(); }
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
  if (me === turn) { status(''); growing = null; kick(); }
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
document.querySelectorAll('[data-new]').forEach(b => { b.onclick = () => { $('add').close(); if (busy) return; sessionId = null; turn++; status(''); growing = null; log.replaceChildren(); whole(); theirs('New chat, same map. What do you want to look at?'); }; });
$('add-close').onclick = () => $('add').close();
$('add-send').onclick = addContext;
document.addEventListener('visibilitychange', kick);
calm.addEventListener('change', () => layout());
$('zoom').onclick = e => { const k = { in: 1.35, out: 1 / 1.35 }[e.target.value]; if (k) { zoomTo(zoom * k); $('back').hidden = false; } };
$('tabs').onclick = e => { if (e.target.value) show(e.target.value); };
$('grow').onclick = () => selected && branch(selected);
$('reach').value = store.get('cc_reach') || 0.5;
$('reach').oninput = () => store.set('cc_reach', $('reach').value);
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', palette);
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
      loadPlaces();
      take(saved.map);
      saved.turns.forEach(t => { mine(t.student, t.about); theirs(t.mentor, t.citations || []); });
      return;
    }
  } catch (err) { console.error(err); }
  greet();
})();
}
