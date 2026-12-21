// Reads the same model.bin the site ships and predicts. Node's V8 is the engine Chrome uses,
// so this timing is a fair proxy for a phone's JS engine (a phone CPU is ~2-4x slower).
import fs from 'node:fs';

export function loadModel(path) {
  const raw = fs.readFileSync(path);
  const hl = raw.readUInt32LE(0);
  const header = JSON.parse(raw.subarray(4, 4 + hl).toString('utf8'));
  const n = header.n_nodes, t = header.n_trees;
  let o = 4 + hl;
  const sec = (bytes) => { const c = new Uint8Array(bytes); c.set(raw.subarray(o, o + bytes)); o += bytes; return c.buffer; };
  const f32 = new Int32Array(sec(4 * n));
  const th = new Float64Array(sec(8 * n));
  const l = new Int32Array(sec(4 * n));
  const r = new Int32Array(sec(4 * n));
  const v = new Float64Array(sec(8 * n));
  const dl = header.has_default_left ? new Int8Array(sec(n)) : null;
  const roots = new Int32Array(sec(4 * t));
  return { header, f: f32, th, l, r, v, dl, roots, bytes: raw.length };
}

export function predict(m, row) {
  let s = 0;
  for (let k = 0; k < m.roots.length; k++) {
    let i = m.roots[k];
    while (m.f[i] !== -1) {
      const x = row[m.f[i]];
      i = Number.isNaN(x) ? (m.dl && m.dl[i] ? m.l[i] : m.r[i]) : (x <= m.th[i] ? m.l[i] : m.r[i]);
    }
    s += m.v[i];
  }
  return s;
}

if (process.argv[2] === 'bench') {
  const m = loadModel('model.bin');
  const X = JSON.parse(fs.readFileSync('ref_X.json', 'utf8'));
  const preds = X.map(row => predict(m, row));
  fs.writeFileSync('js_pred.json', JSON.stringify(preds));
  const runs = 20;
  const t0 = process.hrtime.bigint();
  for (let i = 0; i < runs; i++) for (const row of X) predict(m, row);
  const t1 = process.hrtime.bigint();
  const perRow = Number(t1 - t0) / 1e6 / (runs * X.length);
  console.log(JSON.stringify({ trees: m.header.n_trees, nodes: m.header.n_nodes, bytes: m.bytes,
    rows: X.length, per_row_ms: +perRow.toFixed(4), first: preds.slice(0, 4).map(x => +x.toFixed(6)) }));
}
