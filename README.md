# Document tampering detector

Finds the parts of an invoice image that look edited, such as a changed date, amount or signature. It draws a heat map over the page and reads the suspicious text with OCR.

**Status:** early prototype. It is trained only on synthetic invoices and has not been tested on real tampered documents yet.

## Results so far

Scores from the second run: 4,000 synthetic pages, 15 epochs on a GTX 1650 (about 90 minutes).

| Test set | Method | Dice | IoU | Tampered pages flagged | Clean pages wrongly flagged |
|---|---|---|---|---|---|
| Same fonts as training | Error Level Analysis | 0.042 | 0.022 | 51/150 | 14/50 |
| Same fonts as training | Local noise | 0.032 | 0.016 | 147/150 | 49/50 |
| Same fonts as training | **TamperNet** | **0.613** | **0.442** | 118/150 | 6/50 |
| New fonts, heavier compression | Error Level Analysis | 0.031 | 0.016 | 49/150 | 13/50 |
| New fonts, heavier compression | Local noise | 0.029 | 0.015 | 148/150 | 50/50 |
| New fonts, heavier compression | **TamperNet** | **0.630** | **0.460** | 121/150 | 6/50 |

The baselines flag clean pages about as often as tampered ones, so they cannot tell the two apart. The model holds up on unseen fonts.

**More data did not help.** The first run used 1,500 pages and scored a Dice of 0.632 and 0.621, which is effectively the same. The reason is one kind of edit: the model finds 49% to 77% of the pixels in retyped, spliced and erased fields, but only 1% to 8% of text copied from the same page. That text has the right font, ink and noise, so it looks genuine on its own.

**Copy check.** `tamper/duplicates.py` targets this gap without any training. It looks for two places on the page with the same paper grain. On 120 fresh synthetic pages, adding it to the second model raised the share of copied pixels found from 3% to 21%, and tampered pages flagged from 67 to 68 of 88, with 0 of 32 clean pages flagged. It cannot help on clean digital exports, which have no grain.

## How it works

1. **Data.** `tamper/generate.py` draws random invoices, simulates a scan or a digital export, then edits one to three fields. The edits are retyping, copy-move within the page, splicing from another document, and erasing. Each edit has an exact mask. Untouched pages go through the same final re-save, so compression alone does not give the answer away.
2. **Model.** `tamper/model.py` is a U-Net on a pretrained ResNet-18 encoder. It sees the image plus a high-pass residual that brings out noise and compression differences.
3. **Baselines.** `tamper/baseline.py` has two classic non-AI methods, Error Level Analysis and local noise, for an honest comparison.
4. **Copy check.** `tamper/duplicates.py` finds text copied within a page by its paper grain. It marks both the copy and its source, because it cannot tell which is which.
5. **Scoring.** `tamper/evaluate.py` picks every threshold on validation pages, then reports Dice, IoU and false alarms on two test sets. `test` looks like the training data. `test_shift` uses fonts never seen in training and heavier compression.

## Set up on Windows

You need [Python 3.12, 3.13 or 3.14](https://www.python.org/downloads/) and an up-to-date NVIDIA driver. In PowerShell:

```powershell
git clone https://github.com/fairuzfaiyaz/document-tampering-detector
cd document-tampering-detector
py -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"
```

The last line should print `True`. If it prints `False`, update the NVIDIA driver and try again.

For OCR in the demo, also install [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki). Everything else works without it.

## Run it

```powershell
.venv\Scripts\python -m tamper.generate          # make the dataset
.venv\Scripts\python -m tamper.train             # train
.venv\Scripts\python -m tamper.evaluate          # compare with the baselines
.venv\Scripts\python app.py                      # demo at http://127.0.0.1:7860
```

The training defaults (512px crops, batch 4, full precision) are chosen for a 4 GB GTX 1650. If you see "CUDA out of memory", use `--batch 2 --accum 4`.

Run the tests with `.venv\Scripts\python -m pytest`.

## Use it on a website

`web/` holds a version that runs fully in the visitor's browser, so no document is uploaded and no server is needed. `web/HANDOFF.md` explains how to add it to a page, and `web/samples/` has real results from the trained model, misses included. After training a new model, refresh the browser file:

```powershell
.venv\Scripts\python -m pip install onnx onnxscript onnxruntime
.venv\Scripts\python -m tamper.export --model runs/v2/best.pt
```

## Score real documents

Put images in `images/` and white-on-black masks with the same names (as `.png`) in `masks/`, then run:

```powershell
.venv\Scripts\python -m tamper.evaluate --extra path\to\folder
```

Good candidates, neither tried here yet. Check their terms before use:

- [Find it again](https://l3i-share.univ-lr.fr/2023Finditagain/index.html): 988 scanned receipts, 163 of them forged. Its labels are boxes, so they need converting to masks.
- [RTM](https://github.com/DrLuo/RTM): 9,000 text images, 6,000 of them manually edited.

## Limits

- Synthetic invoices are simpler than real ones, so expect lower scores on real documents.
- An edit made in the original file before export leaves no trace in the pixels, and this method cannot see it.
- A clean result does not prove that a document is genuine.
