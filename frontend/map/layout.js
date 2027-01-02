'use strict';
// Where everything sits on a map (docs/atlas.md). Nothing here draws or knows about careers.
// You are in the middle. Direction says why: each hub (a reason) has its own side, and a
// blob that serves two reasons leans towards the second. Distance says how well: the
// better the fit, the nearer. What is inside an open blob fans out around it. A blob that
// the person has put somewhere (pins) stays there, and the others make room.
window.Layout = (() => {
  const TURN = Math.PI * 2, GAP = 18;

  // Hubs that share blobs are neighbours on the circle. Known hubs keep their order.
  function ring(hubs, tops, before) {
    const shared = (a, b) => tops.filter(t => t.near.includes(a) && t.near.includes(b)).length;
    const order = before.filter(k => hubs.includes(k));
    const left = hubs.filter(k => !order.includes(k));
    while (left.length) {
      const last = order[order.length - 1];
      if (last !== undefined) left.sort((a, b) => shared(last, b) - shared(last, a));
      order.push(left.shift());
    }
    return order;
  }

  // Lay an open blob's children around it, best first, starting on the side away from the middle.
  // Returns the radius that the whole family takes up.
  function fan(node, way) {
    node.spots = [];
    let edge = node.room || node.r, i = 0;
    const kids = (node.kids || []).map(k => ({ all: fan(k, way), ...k }));
    while (i < kids.length) {
      const row = [], big = Math.max(...kids.slice(i, i + 8).map(k => k.all));
      const R = edge + big + GAP;
      let used = 0;
      for (; i < kids.length; i++) {
        const w = 2 * Math.asin(Math.min(1, (kids[i].all + GAP / 2) / R));
        if (row.length && used + w > TURN) break;
        row.push([kids[i], w]);
        used += w;
      }
      const slack = i < kids.length || used > TURN * 0.7 ? (TURN - used) / row.length : 0;
      let at = way - (used + slack * row.length) / 2;
      for (const [kid, w] of row) {
        const a = at + (w + slack) / 2;
        node.spots.push({ kid, x: Math.cos(a) * R, y: Math.sin(a) * R });
        at += w + slack;
      }
      edge = R + Math.max(...row.map(([k]) => k.all));
    }
    return edge;
  }
  function place(node, x, y, pins, out) {
    out.set(node.key, { x, y, r: node.r });
    for (const s of node.spots || []) { const pin = pins[s.kid.key]; place(s.kid, pin ? pin.x : x + s.x, pin ? pin.y : y + s.y, pins, out); }
  }

  // you: {key, r}; hubs: [{key, r}]; tops: [{key, r, near: [hub keys, main first], far: 0..1, kids}]; pins: key -> {x, y}
  function arrange({ you, hubs, tops, before = [], pins = {} }, W, H) {
    const order = ring(hubs.map(h => h.key), tops, before), at = new Map(hubs.map(h => [h.key, h]));
    const loose = tops.some(t => !t.near.length), sides = loose ? [...order, ''] : order;
    const weight = k => 0.8 + tops.filter(t => (t.near[0] || '') === k).reduce((s, t) => s + 1 + (t.kids || []).length * 0.12, 0);
    const total = sides.reduce((s, k) => s + weight(k), 0) || 1, angle = {};
    let sum = 0;
    for (const k of sides) { angle[k] = (sum + weight(k) / 2) / total * TURN - Math.PI / 2; sum += weight(k); }

    const all = [];
    for (const k of order) all.push({ ...at.get(k), a: angle[k], d: 0.4, size: at.get(k).r, hub: true });
    for (const t of tops) {
      let x = 0, y = 0;
      (t.near.length ? t.near : ['']).forEach((k, i) => { const w = i ? 0.2 : 1; x += Math.cos(angle[k]) * w; y += Math.sin(angle[k]) * w; });
      const a = Math.atan2(y, x), node = { ...t };
      all.push(Object.assign(node, { a, d: 0.68 + t.far * 0.42, size: fan(node, a) }));
    }
    const need = [you, ...all].reduce((s, n) => s + 4 * (n.r + GAP) ** 2, 0) / 0.5;
    const grow = Math.max(0.82, Math.sqrt(need / (W * H)));
    const shape = Math.min(1.5, Math.max(0.7, Math.sqrt(W / H))) / Math.sqrt(W / H);
    const rx = W / 2 * grow * shape, ry = H / 2 * grow / shape;
    all.forEach((n, i) => { const a = n.a + (i % 5 - 2) * 0.02; n.x = Math.cos(a) * n.d * rx; n.y = Math.sin(a) * n.d * ry; });
    const home = all.map(n => [Math.cos(n.a) * n.d * rx, Math.sin(n.a) * n.d * ry]);
    all.forEach((n, i) => { const pin = pins[n.key]; if (pin) { n.pin = true; n.x = pin.x; n.y = pin.y; home[i] = [pin.x, pin.y]; } });
    for (let round = 0; round < 260; round++) {
      const pull = 0.07 * Math.max(0, 1 - round / 220);
      all.forEach((n, i) => { n.x += (home[i][0] - n.x) * pull; n.y += (home[i][1] - n.y) * pull; });
      for (let i = 0; i < all.length; i++) {
        const a = all[i], off = Math.hypot(a.x, a.y) || 1, clear = you.r + a.size + GAP * 1.5;
        if (!a.pin && off < clear) { a.x *= clear / off; a.y *= clear / off; }
        for (let j = i + 1; j < all.length; j++) {
          const b = all[j], dx = b.x - a.x || 0.1, dy = b.y - a.y || 0.1, d = Math.hypot(dx, dy), over = a.size + b.size + GAP - d;
          if (over <= 0 || (a.pin && b.pin)) continue;
          const share = a.pin ? 0 : b.pin ? 1 : a.hub === b.hub ? 0.5 : a.hub ? 0.25 : 0.75, k = over / d;
          a.x -= dx * k * share; a.y -= dy * k * share; b.x += dx * k * (1 - share); b.y += dy * k * (1 - share);
        }
      }
    }
    const spots = new Map([[you.key, { x: 0, y: 0, r: you.r }]]);
    for (const n of all) place(n, n.x, n.y, pins, spots);
    return { spots, order };
  }
  return { arrange };
})();
