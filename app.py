"""Web demo: upload a document image and see which parts look altered.

    python app.py --model runs/default/best.pt
"""
import argparse
import os
import shutil

import cv2
import gradio as gr
import numpy as np
import pytesseract

from tamper.duplicates import find_duplicates
from tamper.evaluate import overlay
from tamper.metrics import regions
from tamper.predict import load_model, predict

WINDOWS_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if not shutil.which("tesseract") and os.path.exists(WINDOWS_TESSERACT):
    pytesseract.pytesseract.tesseract_cmd = WINDOWS_TESSERACT


def read_region(img, box):
    x0, y0, x1, y1 = box
    crop = img[max(0, y0 - 10):y1 + 10, max(0, x0 - 10):x1 + 10]
    crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    try:
        return pytesseract.image_to_string(crop, config="--psm 6").strip() or "(no text read)"
    except pytesseract.TesseractNotFoundError:
        return "(install Tesseract to read text)"


def build(model, default_thr):
    def analyse(img, thr):
        if img is None:
            raise gr.Error("Upload a document image first.")
        prob = predict(model, img)
        found = regions(prob, thr)
        rows = [["Edited", read_region(img, r[:4]), f"{r[4]:.0%}", f"{r[0]}, {r[1]}"] for r in found]
        pic = overlay(img, prob, np.zeros(prob.shape, np.uint8), thr)
        copies = find_duplicates(img)
        for a, b, corr, _ in copies:
            rows.append(["Copied pair", read_region(img, a), f"{corr:.0%}", f"{a[0]}, {a[1]} and {b[0]}, {b[1]}"])
            for x0, y0, x1, y1 in (a, b):
                cv2.rectangle(pic, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), (30, 90, 230), 2)
        n = len(rows)
        verdict = f"### {n} suspicious finding{'s' if n != 1 else ''}" if n else "### Nothing suspicious found"
        return pic, verdict, rows

    with gr.Blocks(title="Document tampering detector") as demo:
        gr.Markdown("# Document tampering detector\nUpload an invoice image. Areas that look edited are heated and boxed in red. "
                    "Blue boxes mark two spots with the same paper grain, so one was probably copied from the other. "
                    "This is a research demo: a clean result does not prove a document is genuine.")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="numpy", image_mode="RGB", label="Document")
                thr = gr.Slider(0.05, 0.995, default_thr, step=0.005, label="Threshold (lower flags more)")
                btn = gr.Button("Check document", variant="primary")
            with gr.Column():
                verdict = gr.Markdown()
                out = gr.Image(label="Suspicious areas", format="png")
                table = gr.Dataframe(headers=["Finding", "Text read by OCR", "Score", "Position (x, y)"], label="Findings")
        btn.click(analyse, [inp, thr], [out, verdict, table], api_name="analyse")
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/default/best.pt")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    net, ck = load_model(a.model)
    build(net, ck["threshold"]).launch(server_name="127.0.0.1", server_port=a.port)
