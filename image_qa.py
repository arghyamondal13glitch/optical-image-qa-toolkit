"""Hardware-free optical camera & image quality assurance (QA / V&V) toolkit.

Generates a synthetic multi-region phantom (contrast target, uniform flat-field
with vignetting, and blurred step edge), evaluates SNR, CNR, clipping,
flat-field uniformity, and MTF/MTF50, and exports dashboard PNG, CSV, and DOCX
verification reports.
"""

from __future__ import annotations

import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document


def generate_flat_field(h: int = 256, w: int = 256, vignetting: float = 0.22, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    ny = (yy - h / 2.0) / (h / 2.0)
    nx = (xx - w / 2.0) / (w / 2.0)
    r2 = (nx**2 + ny**2) / 2.0
    illumination = 3000.0 * (1.0 - vignetting * r2)
    noisy = illumination + rng.normal(0.0, 28.0, size=(h, w))
    return np.clip(noisy, 0.0, 4095.0)


def generate_cnr_phantom(h: int = 256, w: int = 256, seed: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 1400.0, dtype=np.float64)
    img[76:180, 76:180] = 2450.0  # bright target square
    img += rng.normal(0.0, 45.0, size=(h, w))
    return np.clip(img, 0.0, 4095.0)


def generate_step_edge(n: int = 256, blur_sigma_px: float = 1.6, seed: int = 3) -> np.ndarray:
    """Create a synthetic blurred vertical step edge averaged across rows for ESF."""
    rng = np.random.default_rng(seed)
    xx = np.arange(n, dtype=np.float64)
    # Smooth logistic approximation of Gaussian-blurred step edge
    scale = max(blur_sigma_px * 0.6, 0.25)
    profile = 600.0 + 2600.0 / (1.0 + np.exp(-(xx - n / 2.0) / scale))
    img = np.tile(profile[None, :], (128, 1)) + rng.normal(0.0, 12.0, size=(128, n))
    return np.clip(img, 0.0, 4095.0)


def compute_mtf_from_edge(edge_img: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute ESF -> LSF -> normalized MTF and MTF50 (cycles/pixel)."""
    esf = np.mean(edge_img, axis=0)
    lsf = np.gradient(esf)
    window = np.hanning(len(lsf))
    spectrum = np.abs(np.fft.rfft(lsf * window))
    mtf = spectrum / max(float(spectrum[0]), 1e-9)
    freqs = np.fft.rfftfreq(len(lsf), d=1.0)
    # Linear interpolation for MTF50 crossing
    below = np.where(mtf <= 0.5)[0]
    if len(below) and below[0] > 0:
        i = int(below[0])
        x0, x1 = freqs[i - 1], freqs[i]
        y0, y1 = mtf[i - 1], mtf[i]
        mtf50 = float(x0 + (0.5 - y0) * (x1 - x0) / (y1 - y0) if y1 != y0 else x0)
    else:
        mtf50 = float("nan")
    return freqs, mtf, mtf50


def run_qa_suite(output_dir: Path | None = None) -> dict[str, object]:
    out = output_dir or (Path(__file__).resolve().parent / "outputs")
    out.mkdir(parents=True, exist_ok=True)

    flat = generate_flat_field()
    cnr_img = generate_cnr_phantom()
    edge = generate_step_edge()

    # Flat-field uniformity
    center_patch = flat[108:148, 108:148]
    corner_patch = flat[8:48, 8:48]
    uniformity_ratio = float(np.mean(corner_patch) / np.mean(center_patch))

    # SNR & CNR
    target = cnr_img[90:166, 90:166]
    bg = cnr_img[10:66, 10:66]
    snr_target = float(np.mean(target) / np.std(target))
    cnr = float(abs(np.mean(target) - np.mean(bg)) / np.sqrt(0.5 * (np.var(target) + np.var(bg))))
    sat_pct = float(np.mean(cnr_img >= 4095.0) * 100.0)
    zero_pct = float(np.mean(cnr_img <= 0.0) * 100.0)

    # MTF
    freqs, mtf, mtf50 = compute_mtf_from_edge(edge)

    metrics = {
        "SNR_target": round(snr_target, 2),
        "CNR": round(cnr, 2),
        "flat_field_corner_to_center": round(uniformity_ratio, 4),
        "saturation_pct": round(sat_pct, 4),
        "zero_clip_pct": round(zero_pct, 4),
        "MTF50_cy_per_px": round(mtf50, 4),
        "overall_pass": bool(snr_target >= 30.0 and cnr >= 10.0 and uniformity_ratio >= 0.70 and sat_pct < 0.1),
    }

    # Dashboard plot
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.2), constrained_layout=True)
    axes[0, 0].imshow(flat, cmap="magma")
    axes[0, 0].set_title(f"Flat-Field Uniformity (ratio={uniformity_ratio:.3f})")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cnr_img, cmap="gray")
    axes[0, 1].set_title(f"SNR/CNR Phantom (SNR={snr_target:.1f}, CNR={cnr:.1f})")
    axes[0, 1].axis("off")

    axes[1, 0].plot(np.mean(edge, axis=0), color="#003366", linewidth=1.8)
    axes[1, 0].set_title("Averaged Edge Spread Function (ESF)")
    axes[1, 0].set_xlabel("Pixel Position")
    axes[1, 0].set_ylabel("Intensity (12-bit ADU)")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(freqs, mtf, color="#16a085", linewidth=2.0)
    axes[1, 1].axhline(0.5, color="#c0392b", linestyle="--", linewidth=1.0, label=f"MTF50 = {mtf50:.3f} cy/px")
    axes[1, 1].set_xlim(0, 0.5)
    axes[1, 1].set_ylim(0, 1.05)
    axes[1, 1].set_title("Modulation Transfer Function (MTF)")
    axes[1, 1].set_xlabel("Spatial Frequency (cycles/pixel)")
    axes[1, 1].set_ylabel("Normalized MTF")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    fig.savefig(out / "qa_dashboard.png", dpi=150)
    plt.close(fig)

    # CSV
    with (out / "qa_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics.keys()))
        w.writeheader()
        w.writerow(metrics)

    # DOCX QA Report
    doc = Document()
    doc.add_heading("Optical Imaging QA Verification Report", level=1)
    doc.add_paragraph(
        "Automated hardware-free image-quality assessment run on synthetic 12-bit "
        "phantoms for camera & optical instrumentation verification."
    )
    table = doc.add_table(rows=1, cols=2)
    table.style = "Light List Accent 1"
    table.rows[0].cells[0].text = "Metric"
    table.rows[0].cells[1].text = "Measured Value"
    for k, v in metrics.items():
        row = table.add_row().cells
        row[0].text = k
        row[1].text = str(v)
    doc.save(out / "optical_qa_report.docx")

    print("Optical QA suite complete:", metrics)
    return metrics


if __name__ == "__main__":
    run_qa_suite()
