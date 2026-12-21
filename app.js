/* Fur Good Pages - client-side attention model.
   The model file is the notebook's export, byte for byte. Its sha256 is printed in the
   notebook, the repo and the writeup; the site logs it so a judge can compare. */
const state = { model: null, calib: null, photoURL: null, lastMs: null };

async function boot() {
  const [m, c, b] = await Promise.all([
    fetch('profile_model.bin').then(r => r.arrayBuffer()),
    fetch('calibration.json').then(r => r.json()).catch(() => ({ x: [0, 1], y: [0, 1] })),
    fetch('bands.json').then(r => r.json()).catch(() => null),
  ]);
  state.model = parseModel(m);
  state.calib = c;
  state.bands = b && b.real === true ? b : null;
  if (crypto.subtle) {
    const d = await crypto.subtle.digest('SHA-256', m);
    const hex = [...new Uint8Array(d)].map(b => b.toString(16).padStart(2, '0')).join('');
    console.log('model sha256', hex);
    state.sha = hex;
  }
  document.getElementById('msPill').textContent = state.model.nTrees + ' trees · ' +
    (state.model.bytes / 1024).toFixed(0) + ' KB';
}

function parseModel(buf) {
  const raw = new Uint8Array(buf);
  const dv = new DataView(buf);
  const hl = dv.getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(raw.subarray(4, 4 + hl)));
  let o = 4 + hl;
  const sec = (bytes) => { const c = new Uint8Array(bytes); c.set(raw.subarray(o, o + bytes)); o += bytes; return c.buffer; };
  const n = header.n_nodes, t = header.n_trees;
  return {
    header, nTrees: t, bytes: raw.length,
    names: header.feature_names,
    f: new Int32Array(sec(4 * n)),
    th: new Float64Array(sec(8 * n)),
    l: new Int32Array(sec(4 * n)),
    r: new Int32Array(sec(4 * n)),
    v: new Float64Array(sec(8 * n)),
    dl: header.has_default_left ? new Int8Array(sec(n)) : null,
    roots: new Int32Array(sec(4 * t)),
  };
}

function predictLogit(m, vec) {
  let s = 0;
  for (let k = 0; k < m.roots.length; k++) {
    let i = m.roots[k];
    while (m.f[i] !== -1) {
      const x = vec[m.f[i]];
      i = Number.isNaN(x) ? (m.dl && m.dl[i] ? m.l[i] : m.r[i]) : (x <= m.th[i] ? m.l[i] : m.r[i]);
    }
    s += m.v[i];
  }
  return s;
}

function vectorForForm(m, form) {
  const named = (m.names.indexOf('PhotoAmt') >= 0) ? realFeatures(form) : form;
  return vectorFor(m, named);
}

function vectorFor(m, feats) {
  const v = new Float64Array(m.names.length);
  for (let i = 0; i < m.names.length; i++) {
    const val = feats[m.names[i]];
    v[i] = typeof val === 'number' ? val : NaN;   // unknown stays unknown: the tree routes it by default_left
  }
  return v;
}

function calibrate(p) {
  const { x, y } = state.calib;
  if (!x || x.length < 2) return p;
  if (p <= x[0]) return y[0];
  for (let i = 1; i < x.length; i++) {
    if (p <= x[i]) {
      const t = (p - x[i - 1]) / (x[i] - x[i - 1] || 1);
      return y[i - 1] + t * (y[i] - y[i - 1]);
    }
  }
  return y[y.length - 1];
}


/* Feature contract for the real notebook model (notebookb2b8413fc0).
   The notebook one-hot encodes these columns with pandas get_dummies, so a value v in column C
   becomes the feature name C_v. Numeric features keep their own names. Anything the model asks for
   that this form cannot produce stays 0, which is what pandas does for an unseen dummy column. */
const CAT_COLS = ['Type','Breed1','Gender','Color1','Color2','Color3','MaturitySize','FurLength',
                  'Vaccinated','Dewormed','Sterilized','Health','State'];
function realFeatures(form) {
  const f = {};
  f['Age'] = form.age;
  f['Quantity'] = form.quantity;
  f['Fee'] = form.fee;
  f['VideoAmt'] = form.video_amt;
  f['PhotoAmt'] = form.photo_amt;
  f['desc_len'] = form.desc_len;
  f['desc_words'] = form.desc_words;
  f['desc_urgent'] = form.desc_urgent;
  f['desc_digits'] = form.desc_digits || 0;
  f['breed2_present'] = form.breed2_present || 0;
  f['age_is_zero'] = form.age ? 0 : 1;
  f['Type_' + form.type] = 1;
  f['Gender_' + form.gender] = 1;
  f['Breed1_' + (form.breed1 || 0)] = 1;
  f['Color1_' + (form.color1 || 0)] = 1;
  f['Color2_' + (form.color2 || 0)] = 1;
  f['Color3_' + (form.color3 || 0)] = 1;
  f['MaturitySize_' + (form.maturity || 1)] = 1;
  f['FurLength_' + (form.furlength || 1)] = 1;
  f['Vaccinated_' + form.vaccinated] = 1;
  f['Dewormed_' + form.dewormed] = 1;
  f['Sterilized_' + form.sterilized] = 1;
  f['Health_' + form.health] = 1;
  f['State_' + (form.state || 0)] = 1;
  return f;
}


/* Photo quality read, computed on the device from the image itself.
   Deliberately classical: decode once at 128px, then cheap statistics. No model download.
   These numbers are shown to the rescuer; they do not move the band, because the photo head
   that would justify that is not trained yet and this page does not pretend otherwise. */
async function photoStats(blob) {
  const t0 = performance.now();
  const bmp = await createImageBitmap(blob, { resizeWidth: 128, resizeHeight: 96, resizeQuality: 'medium' });
  const tDecode = performance.now() - t0;
  const c = document.createElement('canvas'); c.width = 128; c.height = 96;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0, 128, 96);
  const px = ctx.getImageData(0, 0, 128, 96).data;
  const lum = new Float32Array(128 * 96);
  let sum = 0, sq = 0, sat = 0;
  for (let i = 0, k = 0; i < px.length; i += 4, k++) {
    const r = px[i], g = px[i + 1], b = px[i + 2];
    const v = 0.299 * r + 0.587 * g + 0.114 * b;
    lum[k] = v; sum += v; sq += v * v;
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    sat += mx === 0 ? 0 : (mx - mn) / mx;
  }
  const n = lum.length, mean = sum / n, sd = Math.sqrt(Math.max(0, sq / n - mean * mean));
  // sharpness: mean absolute Laplacian on luminance, normalised by contrast
  let lap = 0, cnt = 0, edgeCentre = 0, cCnt = 0, edgeBorder = 0, bCnt = 0;
  for (let y = 1; y < 95; y++) {
    for (let x = 1; x < 127; x++) {
      const i = y * 128 + x;
      const L = 4 * lum[i] - lum[i - 1] - lum[i + 1] - lum[i - 128] - lum[i + 128];
      lap += Math.abs(L); cnt++;
      const inCentre = x > 32 && x < 96 && y > 24 && y < 72;
      if (inCentre) { edgeCentre += Math.abs(L); cCnt++; } else { edgeBorder += Math.abs(L); bCnt++; }
    }
  }
  const sharp = lap / cnt / (sd + 1e-6);
  const subject = (edgeCentre / Math.max(cCnt, 1)) / ((edgeBorder / Math.max(bCnt, 1)) + 1e-6);
  return {
    brightness: mean, contrast: sd, saturation: (sat / n) * 100,
    sharpness: sharp, subject_ratio: subject,
    ms_decode: tDecode, ms_total: performance.now() - t0,
  };
}
window.__photoStats = photoStats;

function setDrop(src, text) {
  const img = document.getElementById('dropImg'), tx = document.getElementById('dropText');
  if (src) { img.src = src; img.style.display = 'block'; } else { img.style.display = 'none'; }
  tx.textContent = text;
}

function readForm() {
  const g = id => document.getElementById(id);
  const desc = g('desc').value.trim();
  return {
    name: g('name').value.trim() || 'This one',
    type: +g('type').value, age: +g('age').value || 0,
    breed1: 0, gender: 2,
    vaccinated: +g('vaccinated').value, dewormed: 3, sterilized: +g('sterilized').value,
    health: 1, fee: +g('fee').value || 0,
    photo_amt: +g('photos').value || 0, video_amt: 0,
    desc_len: desc.length, desc_words: desc ? desc.split(/\s+/).length : 0,
    desc_urgent: /urgent|emergency|critical|dying/i.test(desc) ? 1 : 0,
    maturity: 2, quantity: 1, color1: 0, color2: 0, color3: 0, furlength: 1,
    desc_digits: (desc.match(/\d/g) || []).length, breed2_present: 0, state: 0,
    goal: +g('goal').value || 600,
  };
}

function scoreOf(feats) {
  const m = state.model;
  const p = 1 / (1 + Math.exp(-predictLogit(m, vectorForForm(m, feats))));
  return Math.round(100 * calibrate(p));
}

function bandFor(s) {
  if (s < 34) return ['low', 'needs work'];
  if (s < 67) return ['fair', 'fair'];
  return ['strong', 'strong'];
}

/* No prescriptive fixes: every editable lever failed the within-rescuer test
   (see the levers notebook). What the page can honestly do is name what is missing
   and say what the score is and is not. */
function missingFields(feats) {
  const out = [];
  if (!feats.photo_amt) out.push(['Photo', 'no photo on the listing']);
  if (feats.desc_len < 80) out.push(['Story', 'under 80 characters, so a stranger learns nothing']);
  if (!feats.age) out.push(['Age', 'left blank']);
  if (feats.vaccinated === 3) out.push(['Vaccination', 'not stated']);
  if (feats.sterilized === 3) out.push(['Neutering', 'not stated']);
  return out;
}

function render() {
  const t0 = performance.now();
  const feats = readForm();
  const score = scoreOf(feats);
  const missing = missingFields(feats);
  const [cls, label] = bandFor(score);
  const ms = performance.now() - t0;
  state.lastMs = ms;

  document.getElementById('result').style.display = 'block';
  document.getElementById('pagePreview').style.display = 'block';
  const bd0 = state.bands;
  let bandIdx = 0;
  if (bd0) { for (let k = 0; k < bd0.edges.length; k++) if (score / 100 >= bd0.edges[k]) bandIdx = k; }
  document.getElementById('bandnum').textContent = 'Band ' + (bandIdx + 1) + ' of ' + (bd0 ? bd0.edges.length : 5);
  const band = document.getElementById('band');
  band.style.display = 'none';
  const msTxt = ms < 0.01 ? '<0.01 ms' : ms.toFixed(2) + ' ms';
  document.getElementById('scoreMeta').textContent = 'Held-out listings in this band were adopted fast ' +
    (bd0 ? Math.round(bd0.rate[bandIdx] * 100) + '% of the time (' + Math.round(bd0.lo[bandIdx] * 100) + '–' +
      Math.round(bd0.hi[bandIdx] * 100) + '%, n=' + bd0.n[bandIdx] + ')' : '—') +
    ' · re-scored in ' + msTxt;
  document.getElementById('missing').innerHTML = missing.length
    ? missing.map(m => '<li><b>' + m[0] + ':</b> ' + m[1] + '</li>').join('')
    : '<li>Nothing missing that this form can see.</li>';
  const bd = state.bands;
  let rangeTxt = 'Held-out range pending: the calibration bands come from the notebook.';
  if (bd) {
    const p = score / 100;
    let i = 0;
    for (let k = 0; k < bd.edges.length; k++) if (p >= bd.edges[k]) i = k;
    rangeTxt = 'Held-out listings scoring in this band were adopted fast ' +
      Math.round(bd.rate[i] * 100) + '% of the time (' + Math.round(bd.lo[i] * 100) + '–' +
      Math.round(bd.hi[i] * 100) + '%, n=' + bd.n[i] + ').';
  }
  document.getElementById('rangeLine').textContent = '';

  const ageTxt = feats.age ? (feats.age < 12 ? feats.age + ' months' : Math.round(feats.age / 12) + ' years') : '';
  const need = feats.vaccinated === 2 ? 'needs a vaccination' : 'needs help with vet costs';
  document.getElementById('headline').textContent = feats.name + (ageTxt ? ', ' + ageTxt : '') + ', ' + need;
  document.getElementById('goalLine').textContent = 'Goal RM ' + feats.goal + ' · every ringgit is a line item';
  const raised = Math.round(feats.goal * 0.18);
  document.getElementById('raised').textContent = 'RM ' + raised + ' raised of RM ' + feats.goal + ' (test mode)';
  document.getElementById('barFill').style.width = '18%';
  const tiers = [0.05, 0.1, 0.2].map((f, i) => {
    const amt = Math.max(10, Math.round(feats.goal * f / 10) * 10);
    const what = ['a week of food', 'the dental check', 'the ear treatment'][i];
    return '<div class="tier' + (i === 1 ? ' sel' : '') + '"><b>RM ' + amt + '</b><small>' + what + '</small></div>';
  }).join('');
  document.getElementById('tiers').innerHTML = tiers;
  document.getElementById('give').textContent = 'Give RM ' + Math.max(10, Math.round(feats.goal * 0.1 / 10) * 10) + ' (test mode)';
  document.getElementById('msPill').textContent = state.model.nTrees + ' trees · ' +
    (state.model.bytes / 1024).toFixed(0) + ' KB · ' + msTxt;
  window.__lastScore = { score, ms, missing: missing.length };
}

function autosize(el, cap = 420){
  el.style.height = 'auto';
  el.style.maxHeight = cap > 420 ? 'none' : '420px';
  const full = el.scrollHeight;
  el.style.height = (Math.min(full, cap) + 8) + 'px';
  el.closest('.field').classList.toggle('scrollable', full > cap);
}
document.getElementById('desc').addEventListener('input', e => {
  autosize(e.target);
  document.getElementById('descCount').textContent = e.target.value.trim().length + ' characters';
});
document.getElementById('scoreBtn').addEventListener('click', render);
document.getElementById('drop').addEventListener('click', () => document.getElementById('photo').click());
document.getElementById('photo').addEventListener('change', e => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  state.photoURL = URL.createObjectURL(file);
  document.getElementById('hero').src = state.photoURL;
  document.getElementById('hero').style.display = 'block';
  document.getElementById('heroPh').style.display = 'none';
  /* Honest scope: the photo goes into the page preview, and it sets the photo count the model
     reads. Photo-level scoring (what is IN the picture) is not live yet, and the page says so. */
  const countEl = document.getElementById('photos');
  if (!(+countEl.value >= 1)) countEl.value = 1;
  setDrop(state.photoURL, 'Reading the photo…');
  render();
  photoStats(file).then(st => {
    state.photo = st;
    const q = [];
    if (st.sharpness < 0.30) q.push('looks soft — hold the phone steady and tap to focus');
    if (st.brightness < 70) q.push('quite dark — shoot in daylight or near a window');
    if (st.contrast < 20) q.push('flat light — a plain background helps the animal stand out');
    if (st.subject_ratio < 0.8) q.push('the animal is small in frame — get closer');
    const line = q.length ? q.slice(0, 2).join('; ') : 'sharp, evenly lit and well framed';
    setDrop(state.photoURL, 'Photo added. Read on this device: ' + line + '. ' +
      'This does not change the band yet — the photo model is not trained.');
    document.getElementById('msPill').textContent = state.model.nTrees + ' trees · ' +
      (state.model.bytes / 1024).toFixed(0) + ' KB · photo read ' + st.ms_total.toFixed(0) + ' ms';
  }).catch(() => setDrop(state.photoURL, 'Photo added, but it could not be read.'));
});
document.getElementById('tiers').addEventListener('click', e => {
  const t = e.target.closest('.tier'); if (!t) return;
  [...document.querySelectorAll('.tier')].forEach(x => x.classList.remove('sel'));
  t.classList.add('sel');
});
boot().then(() => {
  if (location.search.includes('demo')) {
    const hero = document.getElementById('hero');
    hero.src = 'hero.jpg'; hero.style.display = 'block';
    document.getElementById('heroPh').style.display = 'none';
    setDrop('hero.jpg', 'Demo photo — tap to add yours');
    document.getElementById('drop').addEventListener('click', () => document.getElementById('photo').click());
    document.getElementById('age').value = 48;
    document.getElementById('desc').value =
      'Milo was found behind the night market in July, skinny and limping. He is about four years old, ' +
      'friendly with children and other dogs, and already knows to sit. He needs a dental check and a ' +
      'course of treatment for the ear infection he came in with. The RM 600 covers both vet visits and ' +
      'two months of food while he waits for a home.';
    const d0 = document.getElementById('desc');
    autosize(d0, 2000);
    requestAnimationFrame(() => autosize(d0, 2000));
    setTimeout(() => autosize(d0, 2000), 120);
    document.getElementById('descCount').textContent = document.getElementById('desc').value.trim().length + ' characters';
  }
  const ph = new URLSearchParams(location.search).get('photo');
  if (ph) {
    document.getElementById('hero').src = ph; document.getElementById('hero').style.display = 'block';
    document.getElementById('heroPh').style.display = 'none';
    document.getElementById('drop').innerHTML = '<img src="' + ph + '" alt=""><div>Your photo — tap to change</div>';
  }
  if (window.__autoScore || location.search.includes('auto')) render();
});
