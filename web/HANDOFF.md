# Handoff: document tampering detector for the portfolio site

Everything needed to build the project page. The detector runs in the visitor's browser: no server, no API key, no cost, and documents never leave the visitor's device.

## What the page should do

1. **Live checker.** A visitor picks a sample or uploads their own picture (PNG, JPG or WebP). The page answers "Looks tampered" or "Nothing suspicious found", and shows the page with a heat map and boxes. Red boxes mark edits. Blue boxes mark pairs of spots where one was probably copied from the other.
2. **Real results gallery.** Seven synthetic invoices with the trained model's real output, including one miss and one false alarm. Show those two as well: honest failures are part of the story.
3. **The story and the scores**, from the sections below.

Wording that must stay on the page: *"A research demo. A clean result does not prove a document is genuine."* and *"Your document stays on your device."*

## Files (all in `web/`)

| File | What it is |
| --- | --- |
| `tamper.onnx` | The trained model from the second run, 29 MB |
| `tamper.json` | Its threshold, 0.1 |
| `detector.js` | What the page calls: `createDetector`, `paintResult` |
| `worker.js` | Runs the model in a web worker, so the page never freezes |
| `copies.js` | The paper-grain check for copied text |
| `samples/*.jpg` | Pages to feed the live checker |
| `samples/*-result.webp` | The same pages with the model's answer drawn on |
| `samples/samples.json` | For each sample: `truth` (what was really edited, and whether it was found), `edits` and `copies` |

## How to add it

```
npm install onnxruntime-web@1.31.1
```

Put these where the site serves static files, for example `public/tamper/`:

- `tamper.onnx`
- `node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm` (15 MB)
- `node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs`

Copy `detector.js`, `worker.js` and `copies.js` into the source folder, then:

```js
import { createDetector, paintResult } from './detector.js'

const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })
const detector = createDetector(worker, {
  model: '/tamper/tamper.onnx',
  wasm: '/tamper/',
  threshold: 0.1,
  onProgress: (loaded, total) => {}, // for a download bar; total can be 0
})

const result = await detector.check(fileOrImageUrl)
// { suspicious, edits: [{ box: [x0, y0, x1, y1], score }], copies: [{ a, b, match, score }],
//   heat, width, height, image, scaled }
paintResult(canvas, result) // options: { showHeat, showBoxes }

detector.stop() // when the page closes
```

`check` throws an `Error` with a message that can be shown to the visitor.

**Vite:** set `worker: { format: 'es' }` in the config.

**Content-Security-Policy:** `script-src` needs `'wasm-unsafe-eval'` added, and `connect-src` needs `'self'`. Without the first one the model cannot start. No other site is contacted.

**Loading:** create the detector only after a click, because it downloads about 44 MB the first time. Cache the files for a long time and change their name when the model changes.

**Speed:** a page took 11 to 18 seconds in Chrome on a 4-core cloud machine using one thread. Show that it is working. Phones will be slower and have not been tested.

**Large pictures** are scaled down to 1,600 px on the long side (`scaled` is then true), which can hide small traces.

## Scores

Second run: 4,000 synthetic invoices, 15 epochs, about 90 minutes on a GTX 1650 with 4 GB. The model alone, on 200 pages per test set (150 tampered, 50 clean):

| Test set | Dice | IoU | Tampered pages caught | Clean pages wrongly flagged |
| --- | --- | --- | --- | --- |
| Same fonts as training | 0.613 | 0.442 | 118 of 150 (79%) | 6 of 50 (12%) |
| New fonts, heavier compression | 0.630 | 0.460 | 121 of 150 (81%) | 6 of 50 (12%) |
| Error Level Analysis, a classic non-AI method (same fonts) | 0.042 | 0.022 | 51 of 150 | 14 of 50 |

Dice is the overlap between what the model marks and what was really edited, where 1 is perfect.

**Copy check**, measured separately on 120 fresh synthetic pages: copied pixels found rose from 3% to 21%, and tampered pages caught from 67 to 68 of 88. None of the 32 clean pages were flagged.

## The story

- **Problem:** a changed amount or date on an invoice can look perfect to the eye, but editing disturbs the noise and compression around it.
- **Data:** a generator draws random invoices, simulates a scan or a digital export, and then retypes, copies, splices or erases fields, keeping an exact mask of every edit. Clean pages go through the same final save, so the model can't cheat by spotting the re-save.
- **Model:** a U-Net on a pretrained ResNet-18 with 14 million weights. It sees the picture plus a filtered copy that brings out noise.
- **What more data did not fix:** going from 1,500 to 4,000 pages left the score the same. The model found 49% to 77% of the pixels in retyped, spliced and erased text, but only 1% to 8% of text copied from the same page, because it has the right font, ink and noise.
- **The answer to that:** a copied patch brings its paper grain along, and two places on a real scan never share the same grain. Comparing grain finds some of these copies without any training.

## Limits to state on the page

- Trained and tested only on synthetic invoices. **It has not been tested on real documents yet**, so results on a visitor's own document may be wrong in both directions.
- It misses about one tampered page in five, and most text copied within the page.
- An edit made before the document was exported leaves no trace in the picture.

## Page details

- Name: Document Tampering Detector. Area: AI. Year: 2026. Role: my own project.
- Built with: PyTorch, Python, CUDA, OpenCV, NumPy, ONNX, Gradio, pytest.
- Code: https://github.com/fairuzfaiyaz/document-tampering-detector. If the repository is still private, visitors cannot open this link.
- All names, companies and numbers in the samples are made up.
