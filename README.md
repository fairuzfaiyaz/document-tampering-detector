# Document tampering detector

Finds the parts of an invoice image that look edited, such as a changed date, amount or signature. It draws a heat map over the page and reads the suspicious text with OCR.

**Status:** early prototype. It is trained only on synthetic invoices and has not been tested on real tampered documents yet.

## How it works

1. **Data.** `tamper/generate.py` draws random invoices, simulates a scan or a digital export, then edits one to three fields. The edits are retyping, copy-move within the page, splicing from another document, and erasing. Each edit has an exact mask. Untouched pages go through the same final re-save, so compression alone does not give the answer away.
2. **Model.** `tamper/model.py` is a U-Net on a pretrained ResNet-18 encoder. It sees the image plus a high-pass residual that brings out noise and compression differences.
3. **Baselines.** `tamper/baseline.py` has two classic non-AI methods, Error Level Analysis and local noise, for an honest comparison.
4. **Scoring.** `tamper/evaluate.py` picks every threshold on validation pages, then reports Dice, IoU and false alarms on two test sets. `test` looks like the training data. `test_shift` uses fonts never seen in training and heavier compression.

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
