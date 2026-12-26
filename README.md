# Optical Image QA & Verification Toolkit

A lightweight, hardware-free Python toolkit demonstrating standard **camera & optical imaging quality assurance (QA)** metrics used in MedTech and scientific instrumentation **Verification & Validation (V&V)**:

- **Signal-to-Noise Ratio (SNR)** and **Contrast-to-Noise Ratio (CNR)** on synthetic bright/dark/target patches.
- **Dynamic Range & Clipping Check** (fraction of saturated or zero-clipped pixels).
- **Flat-Field Uniformity & Vignetting Ratio** (center vs. corner illumination roll-off).
- **Slanted-Edge Resolution Analysis** — Edge Spread Function (ESF) → Line Spread Function (LSF) → **Modulation Transfer Function (MTF)** and **MTF50** readout.
- **Automated Verification Report** — exports `qa_dashboard.png`, `qa_metrics.csv`, and a formatted `.docx` QA report (`optical_qa_report.docx`).

---

## Quick Start

```bash
pip install -r requirements.txt
python image_qa.py
```

All outputs are generated on synthetic phantom data (zero proprietary or patient/animal images) and saved in `outputs/`.

---

## Author

**Arghya Mondal** — Electrical & Laser Technology Engineer  
[LinkedIn](https://www.linkedin.com/in/arghyamonelecengg) · arghyamondal13@gmail.com
