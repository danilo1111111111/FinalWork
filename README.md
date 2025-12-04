# Sine LSTM Playground

This project is an interactive browser-based visualization and training tool that demonstrates a single-layer LSTM learning to predict the next point of a noisy sine wave sequence.

Features:
- Generate datasets of noisy sine sequences with randomized amplitude, frequency and phase.
- Configure dataset and training hyperparameters: samples, sequence length, noise, batch size, epochs, learning rate, validation split, LSTM units, etc.
- Train a single-layer LSTM entirely in the browser using TensorFlow.js.
- Live visualizations:
	- Sample viewer: displays the input sequence (connected line), the true next value (red dot) and the model's predicted next value (green dot).
	- Loss chart: training and validation loss vs epoch.
	- Prediction chart: prediction vs target scatter for a tracked subset of samples.

How to run

1. Open `index.html` in a modern browser (Chrome, Edge, or Firefox) that supports WebGL / WebAssembly. No backend required.

2. Tweak parameters in the left panel and click **Regenerate Dataset** to create a new dataset.

3. Click **Start Training** to begin optimization. The charts update live as training progresses. Use **Stop** to request a graceful stop.

Notes
- All computation and training runs locally in your browser using TensorFlow.js. For larger datasets or longer training, expect CPU work and memory use in the browser.
- The project includes `index.html`, `styles.css`, and `main.js` — everything is client-side. The page relies on CDN scripts for `@tensorflow/tfjs` and `Chart.js`.

Files
- `index.html` — UI and canvas elements.
- `styles.css` — basic styling.
- `main.js` — dataset generation, TF.js model, training loop, and chart updates.

If you want improvements or features (e.g., multiple LSTM layers, saving models, exporting logs), tell me which you'd like and I can add them.

Saving and loading models

- The UI includes buttons to save the trained model to your browser IndexedDB (`Save Model (IndexedDB)`) and to load it back (`Load Model (IndexedDB)`). The model is stored under the name `sine-lstm-model`.
- You can export the model files for download via `Export Model (Download)` and import them back using `Import Model (File)` (select the model JSON and binary weight files produced by the export).
 - The UI includes buttons to save the trained model to your browser IndexedDB (`Save Model (IndexedDB)`) and to load it back (`Load Model (IndexedDB)`). The model is stored under the name `sine-lstm-model`.
 - There is a `Clear Saved Model` button to remove the stored model from IndexedDB.
 - You can export the model files for download via `Export Model (Download)` and import them back using `Import Model (File)` (select the model JSON and binary weight files produced by the export).

Default parameter summary

- Samples: `2000`
- Sequence length (n): `50`
- Noise std: `0.05`
- Amplitude range: `0.5` - `1.5`
- Frequency range: `0.5` - `3.0`
- LSTM units: `32`
- Batch size: `64`
- Epochs: `38`
- Learning rate: `0.001`
- Validation split: `0.1`

Try it

1. Open `index.html` in a modern browser.
2. Click `Generate Dataset` to create the dataset. Inspect the dataset stats shown in the left panel.
3. Render sample(s) with the `Show k samples`, `Start index`, and `Overlap` controls.
4. Click `Start Training` to begin training the LSTM. Use `Stop` to stop early.
5. Save or export the model using the training panel buttons.