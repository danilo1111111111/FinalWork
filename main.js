// Main JS for Sine LSTM Playground
// Uses TF.js and Chart.js (loaded via CDN in index.html)

const params = {
  samples: 2000,
  seqLength: 50,
  noise: 0.05,
  seed: null,
  ampMin: 0.5,
  ampMax: 1.5,
  freqMin: 0.5,
  freqMax: 3.0,
  batchSize: 64,
  epochs: 38,
  lr: 0.001,
  valSplit: 0.1,
  lstmUnits: 32,
};

let dataset = [];
let currentIndex = 0;
let model = null;
let stopRequested = false;
let lossHistory = { train: [], val: [] };
let predSamples = []; // indices for prediction-vs-target tracking

// DOM
const $ = (id) => document.getElementById(id);

function readUI() {
  params.samples = Number($('samples').value);
  params.seqLength = Number($('seqLength').value);
  params.noise = Number($('noise').value);
  const seedVal = $('seed').value.trim();
  params.seed = seedVal === '' ? null : Number(seedVal);
  params.ampMin = Number($('ampMin').value);
  params.ampMax = Number($('ampMax').value);
  params.freqMin = Number($('freqMin').value);
  params.freqMax = Number($('freqMax').value);
  params.batchSize = Number($('batchSize').value);
  params.epochs = Number($('epochs').value);
  params.lr = Number($('lr').value);
  params.valSplit = Number($('valSplit').value);
  params.lstmUnits = Number($('lstmUnits').value);
}

// Simple seeded RNG
function mulberry32(a) {
  return function() {
    let t = a += 0x6D2B79F5;
    t = Math.imul(t ^ t >>> 15, t | 1);
    t ^= t + Math.imul(t ^ t >>> 7, t | 61);
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  }
}

function generateDataset() {
  readUI();
  const seedUse = (params.seed === null || Number.isNaN(params.seed)) ? Math.floor(Math.random()*4294967295) : params.seed|0;
  const rand = mulberry32(seedUse);
  dataset = [];
  for (let i = 0; i < params.samples; i++) {
    const amp = params.ampMin + rand() * (params.ampMax - params.ampMin);
    const freq = params.freqMin + rand() * (params.freqMax - params.freqMin);
    const phase = rand() * Math.PI * 2;
    const xs = [];
    const baseT = rand() * Math.PI * 2;
    for (let t = 0; t < params.seqLength + 1; t++) {
      const x = amp * Math.sin(freq * (baseT + t * 0.3) + phase) + (rand() * 2 - 1) * params.noise;
      xs.push(x);
    }
    // inputs are first n, target is n+1-th
    dataset.push({ inputs: xs.slice(0, params.seqLength), target: xs[params.seqLength], amp, freq, phase });
  }
  currentIndex = 0;
  // set up sample indices for predictions chart
  predSamples = [];
  const maxPred = Math.min(200, dataset.length);
  for (let i = 0; i < maxPred; i++) predSamples.push(i);
  lossHistory = { train: [], val: [] };
  updateSampleView();
  updateLossChart();
  updatePredChart();
}

function computeDatasetStats() {
  if (!dataset.length) return null;
  const amps = dataset.map(d=>d.amp);
  const freqs = dataset.map(d=>d.freq);
  const stats = {
    samples: dataset.length,
    seqLength: params.seqLength,
    noise: params.noise,
    seed: params.seed === null ? 'none' : params.seed,
    ampMinActual: Math.min(...amps), ampMaxActual: Math.max(...amps), ampAvg: amps.reduce((a,b)=>a+b,0)/amps.length,
    freqMinActual: Math.min(...freqs), freqMaxActual: Math.max(...freqs), freqAvg: freqs.reduce((a,b)=>a+b,0)/freqs.length,
  };
  return stats;
}

function showDatasetStats() {
  const s = computeDatasetStats();
  if (!s) { $('datasetStats').innerText = '' ; return; }
  $('datasetStats').innerText = `Samples=${s.samples}, Sequence length=${s.seqLength}, Noise=${s.noise}\nAmp range(actual): ${s.ampMinActual.toFixed(3)} - ${s.ampMaxActual.toFixed(3)} (avg ${s.ampAvg.toFixed(3)})\nFreq range(actual): ${s.freqMinActual.toFixed(3)} - ${s.freqMaxActual.toFixed(3)} (avg ${s.freqAvg.toFixed(3)})\nSeed: ${s.seed}`;
}

// Charts
let sampleChart, lossChart, predChart;

function createCharts() {
  const ctxS = $('sampleChart').getContext('2d');
  // sampleChart will dynamically create datasets per requested sample (k). Labels are 1..n+1
  sampleChart = new Chart(ctxS, {
    type: 'line',
    data: { labels: Array.from({length: params.seqLength+1}, (_,i)=>i+1), datasets: [] },
    options: { animation: false, plugins: { tooltip: { callbacks: { label: ctx => `y: ${Number(ctx.raw).toFixed(4)}` } } }, scales: { x: { title: { display: true, text: 't (index)' } } } }
  });

  const ctxL = $('lossChart').getContext('2d');
  lossChart = new Chart(ctxL, {
    type: 'line',
    data: { labels: [], datasets: [
      { label: 'Train loss', data: [], borderColor: '#2563eb', fill:false },
      { label: 'Val loss', data: [], borderColor: '#ef4444', fill:false }
    ]},
    options: { animation: false, scales: { x: { title: { display: true, text: 'Epoch' } } } }
  });

  const ctxP = $('predChart').getContext('2d');
  predChart = new Chart(ctxP, {
    type: 'line',
    data: {
      labels: [],
      datasets: [
        { label: 'Target (val)', data: [], borderColor: '#ef4444', tension: 0.2, fill: false },
        { label: 'Prediction (val)', data: [], borderColor: '#2563eb', tension: 0.2, fill: false }
      ]
    },
    options: { animation: false, plugins: { tooltip: { callbacks: { label: (ctx) => `${ctx.dataset.label}: ${Number(ctx.raw).toFixed(4)}` } } }, scales: { x: { title: { display: true, text: 'Validation sample (index)' } }, y: { title: { display: true, text: 'Value' } } } }
  });
}

function updateSampleView() {
  if (!dataset.length) return;
  // if showK >1 render multiple samples starting at startIndex
  const k = Number($('showK').value) || 1;
  let start = Number($('startIndex').value) || 0;
  start = Math.max(0, Math.min(start, dataset.length-1));
  const overlap = $('overlap').checked;

  sampleChart.data.labels = Array.from({length: params.seqLength+1}, (_,i)=>i+1);
  // Build datasets: for each requested sample create a line dataset (inputs + target) and a target marker dataset
  sampleChart.data.datasets = [];
  for (let i=0;i<k;i++) {
    const idx = Math.min(start + i, dataset.length-1);
    const s = dataset[idx];
    let lineData = s.inputs.concat([s.target]);
    const color = i === 0 ? '#2563eb' : (i===1 ? '#eab308' : (i%2===0? '#60a5fa' : '#34d399'));
    if (!overlap) {
      // small vertical offset for visual separation
      lineData = lineData.map((v,j)=> v + (i * 0.05));
    }
    // line dataset
    sampleChart.data.datasets.push({
      label: `Sample ${idx}`,
      data: lineData,
      borderColor: color,
      tension: 0.2,
      fill: false,
      pointRadius: 0
    });
    // target marker dataset (single point at last index)
    const targetPoint = Array(params.seqLength).fill(null).concat([s.target + (overlap ? 0 : (i * 0.05))]);
    sampleChart.data.datasets.push({
      label: `Target ${idx}`,
      data: targetPoint,
      pointRadius: 5,
      showLine: false,
      backgroundColor: color
    });
  }
  // If a model exists, predict for the displayed k samples and add prediction markers
  if (model) {
    try {
      const subsetXs = [];
      const indices = [];
      for (let i=0;i<k;i++) {
        const idx = Math.min(start + i, dataset.length-1);
        subsetXs.push(dataset[idx].inputs.map(v => [v]));
        indices.push(idx);
      }
      const tX = tf.tensor3d(subsetXs);
      const predT = model.predict(tX);
      const preds = Array.from(predT.dataSync());
      tf.dispose([tX, predT]);
      for (let i=0;i<k;i++) {
        const idx = indices[i];
        const predVal = preds[i];
        const color = i === 0 ? '#10b981' : (i===1 ? '#16a34a' : '#059669');
        const predPoint = Array(params.seqLength).fill(null).concat([predVal + (overlap ? 0 : (i * 0.05))]);
        sampleChart.data.datasets.push({
          label: `Pred ${idx}`,
          data: predPoint,
          pointRadius: 6,
          showLine: false,
          backgroundColor: color,
          pointStyle: 'triangle'
        });
      }
    } catch (err) {
      console.warn('Prediction markers failed:', err);
    }
  }

  const first = dataset[Math.min(start, dataset.length-1)];
  $('sampleMeta').innerText = `Showing index ${start} (k=${k}). amp=${first.amp.toFixed(3)}, freq=${first.freq.toFixed(3)}, phase=${first.phase.toFixed(2)}`;
  sampleChart.update();
  showDatasetStats();
}

function updatePredictionPoint(pred) {
  // Find a prediction dataset matching the current index label `Pred <currentIndex>` and update it
  const label = `Pred ${currentIndex}`;
  const ds = sampleChart.data.datasets.find(d => d.label === label);
  if (ds) {
    ds.data = Array(params.seqLength).fill(null).concat([pred]);
    sampleChart.update();
  } else {
    // if not present, just update the single-point prediction dataset if one exists at the end
    // fallback: try to update any dataset starting with 'Pred '
    const anyPred = sampleChart.data.datasets.find(d => typeof d.label === 'string' && d.label.startsWith('Pred '));
    if (anyPred) {
      anyPred.data = Array(params.seqLength).fill(null).concat([pred]);
      sampleChart.update();
    }
  }
}

function updateLossChart() {
  lossChart.data.labels = lossHistory.train.map((_,i)=>i+1);
  lossChart.data.datasets[0].data = lossHistory.train;
  lossChart.data.datasets[1].data = lossHistory.val;
  lossChart.update();
}

function updatePredChart(preds=null, indices=null) {
  // preds: array of predicted values aligned with indices (if provided) or predSamples
  const useIdx = indices || predSamples;
  if (!preds) {
    // clear
    predChart.data.labels = [];
    predChart.data.datasets[0].data = [];
    predChart.data.datasets[1].data = [];
    predChart.update();
    return;
  }
  const labels = [];
  const targets = [];
  const predictions = [];
  for (let i = 0; i < useIdx.length; i++) {
    const idx = useIdx[i];
    labels.push(i);
    targets.push(dataset[idx].target);
    predictions.push(preds[i]);
  }
  predChart.data.labels = labels;
  predChart.data.datasets[0].data = targets;
  predChart.data.datasets[1].data = predictions;
  predChart.update();
}

function downloadDatasetJson() {
  if (!dataset.length) { alert('No dataset to download'); return; }
  const stats = computeDatasetStats();
  const out = { meta: stats, samples: dataset };
  const blob = new Blob([JSON.stringify(out, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = `sine_dataset_${Date.now()}.json`;
  document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(url);
}

// Build model
function createModel() {
  tf.disposeVariables();
  const model = tf.sequential();
  model.add(tf.layers.lstm({ units: params.lstmUnits, inputShape: [params.seqLength, 1] }));
  model.add(tf.layers.dense({ units: 1 }));
  const opt = tf.train.adam(params.lr);
  model.compile({ optimizer: opt, loss: 'meanSquaredError' });
  return model;
}

// Prepare tensors
function prepareTensors() {
  const xs = dataset.map(d => d.inputs.map(v => [v])); // [samples, seqLength, 1]
  const ys = dataset.map(d => [d.target]);
  const X = tf.tensor3d(xs);
  const Y = tf.tensor2d(ys);
  return { X, Y };
}

async function train() {
  if (!dataset.length) { alert('No dataset; regenerate first'); return; }
  readUI();
  stopRequested = false;
  $('start').disabled = true; $('stop').disabled = false;
  model = createModel();
  const { X, Y } = prepareTensors();
  lossHistory = { train: [], val: [] };

  // pick validation indices (a small subset) to visualize predictions vs targets
  const total = dataset.length;
  const valCount = Math.max(1, Math.floor(total * params.valSplit));
  const valIndices = [];
  for (let i=0;i<valCount;i++) valIndices.push(total - 1 - i); // take last samples as validation

  const onEpochEnd = async (epoch, logs) => {
    lossHistory.train.push(logs.loss);
    lossHistory.val.push(logs.val_loss ?? null);
    updateLossChart();
    // update predChart for validation samples
    const subsetXs = valIndices.map(i => dataset[i].inputs.map(v => [v]));
    const tX = tf.tensor3d(subsetXs);
    const preds = Array.from(model.predict(tX).dataSync());
    updatePredChart(preds, valIndices);
    // update current sample prediction
    const cur = tf.tensor3d([dataset[currentIndex].inputs.map(v=>[v])]);
    const pcur = model.predict(cur).dataSync()[0];
    updatePredictionPoint(pcur);
    tf.dispose([tX, cur]);
    await tf.nextFrame();
    if (stopRequested) {
      controller.stopTraining = true;
    }
  };

  const controller = {
    stopTraining: false
  };

  try {
    await model.fit(X, Y, {
      epochs: params.epochs,
      batchSize: params.batchSize,
      validationSplit: params.valSplit,
      callbacks: { onEpochEnd: (e, l) => onEpochEnd(e, l) }
    });
  } catch (err) {
    console.error('Training stopped or error:', err);
  }

  X.dispose(); Y.dispose();
  $('start').disabled = false; $('stop').disabled = true;
}

function stopTraining() {
  stopRequested = true;
  $('stop').disabled = true;
}

// Navigation
function showPrev() { currentIndex = (currentIndex - 1 + dataset.length) % dataset.length; updateSampleView(); if (model) predictCurrent(); }
function showNext() { currentIndex = (currentIndex + 1) % dataset.length; updateSampleView(); if (model) predictCurrent(); }
function showRandom() { currentIndex = Math.floor(Math.random() * dataset.length); updateSampleView(); if (model) predictCurrent(); }

function predictCurrent() {
  if (!model) return;
  const t = tf.tensor3d([dataset[currentIndex].inputs.map(v=>[v])]);
  const p = model.predict(t).dataSync()[0];
  updatePredictionPoint(p);
  t.dispose();
}

// Wire UI
window.addEventListener('load', () => {
  createCharts();
  // wire inputs
  $('regen').addEventListener('click', () => { generateDataset(); });
  $('start').addEventListener('click', () => { train(); });
  $('stop').addEventListener('click', () => { stopTraining(); });
  $('prev').addEventListener('click', showPrev);
  $('next').addEventListener('click', showNext);
  $('rand').addEventListener('click', showRandom);
  // overlayIdeal checkbox removed; no-op if element missing
  const maybeOverlay = document.getElementById('overlayIdeal');
  if (maybeOverlay) maybeOverlay.addEventListener('change', updateSampleView);
  // new controls
  const maybe = id => document.getElementById(id);
  if (maybe('renderSamples')) maybe('renderSamples').addEventListener('click', updateSampleView);
  if (maybe('downloadJson')) maybe('downloadJson').addEventListener('click', downloadDatasetJson);
  if (maybe('showK')) maybe('showK').addEventListener('change', updateSampleView);
  if (maybe('startIndex')) maybe('startIndex').addEventListener('change', updateSampleView);
  if (maybe('saveModel')) maybe('saveModel').addEventListener('click', saveModelIndexedDB);
  if (maybe('loadModel')) maybe('loadModel').addEventListener('click', loadModelIndexedDB);
  if (maybe('exportModel')) maybe('exportModel').addEventListener('click', exportModelDownload);
  if (maybe('importModel')) maybe('importModel').addEventListener('click', () => { const f = maybe('importFile'); if (f) f.click(); });
  if (maybe('importFile')) maybe('importFile').addEventListener('change', importModelFromFiles);
  if (maybe('clearModel')) maybe('clearModel').addEventListener('click', clearSavedModel);
  generateDataset();
  // detect saved model in IndexedDB and show status
  detectSavedModel();
});

async function saveModelIndexedDB() {
  if (!model) { alert('No trained model to save'); return; }
  try {
    await model.save('indexeddb://sine-lstm-model');
    const msg = 'Model saved to IndexedDB as "sine-lstm-model"';
    alert(msg);
    updateModelStatus(msg);
  } catch (err) {
    console.error(err); alert('Error saving model: '+err.message);
  }
}

async function loadModelIndexedDB() {
  try {
    const loaded = await tf.loadLayersModel('indexeddb://sine-lstm-model');
    if (loaded) {
      model = loaded;
      const msg = 'Model loaded from IndexedDB.';
      alert(msg + ' You can now predict or continue training.');
      updateModelStatus(msg);
    }
  } catch (err) {
    console.error(err);
    alert('No model found in IndexedDB under "sine-lstm-model" or load error.');
  }
}

async function exportModelDownload() {
  if (!model) { alert('No model to export'); return; }
  try {
    await model.save('downloads://sine-lstm-model');
    updateModelStatus('Model exported as download');
  } catch (err) {
    console.error(err); alert('Export failed: '+err.message);
  }
}

async function importModelFromFiles(ev) {
  const files = ev.target.files;
  if (!files || files.length === 0) return;
  try {
    const handler = tf.io.browserFiles(Array.from(files));
    const loaded = await tf.loadLayersModel(handler);
    model = loaded;
    alert('Model imported from files. You can predict or continue training.');
  } catch (err) {
    console.error(err); alert('Import failed: '+err.message);
  } finally {
    // clear file input
    ev.target.value = null;
    updateModelStatus('Model imported from files');
  }
}

async function clearSavedModel() {
  try {
    const res = await tf.io.listModels();
    if (!res['indexeddb://sine-lstm-model']) {
      alert('No saved model found under "sine-lstm-model"');
      updateModelStatus('No saved model found');
      return;
    }
    await tf.io.removeModel('indexeddb://sine-lstm-model');
    alert('Saved model "sine-lstm-model" removed from IndexedDB');
    updateModelStatus('Cleared saved model');
  } catch (err) {
    console.error(err); alert('Failed to clear saved model: '+err.message);
  }
}

function updateModelStatus(msg) {
  const el = document.getElementById('modelStatus');
  if (!el) return;
  el.innerText = msg;
}

// on load, check for existing saved model and show status
async function detectSavedModel() {
  try {
    const list = await tf.io.listModels();
    if (list['indexeddb://sine-lstm-model']) {
      updateModelStatus('Saved model present in IndexedDB (sine-lstm-model)');
    } else {
      updateModelStatus('No saved model in IndexedDB');
    }
  } catch (err) {
    console.warn('Could not list models:', err);
  }
}
