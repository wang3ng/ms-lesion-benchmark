"""Build Aim 3 ICC figure and promote it in the final presentation."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "test" / "tables" / "agreement_icc.csv"
FIG_DIR = ROOT / "experiments" / "E6-biomarkers" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
FIG_PATH = FIG_DIR / "aim3_icc_e1_e2c_e8.png"
PPTX = ROOT / "presentation" / "MS_Lesion_Final_Presentation.pptx"


def load_id_icc() -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    with CSV.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["set"] != "msseg_id":
                continue
            out[(row["model"], row["quantity"])] = float(row["icc"])
    return out


def make_figure() -> Path:
    icc = load_id_icc()
    models = ["E1", "E2c", "E8"]
    quantities = [
        ("lesion count", "Count"),
        ("volume (mL)", "Volume"),
        ("lesion count <20 mm3", "Small count"),
    ]
    labels = {"E1": "E1 nnU-Net", "E2c": "E2c MedSAM", "E8": "E8 zoomed"}
    colors = ["#1f4e79", "#c45c26", "#5b7c5a"]

    x = np.arange(len(quantities))
    width = 0.26
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=160)
    for i, model in enumerate(models):
        vals = [icc[(model, q)] for q, _ in quantities]
        ax.bar(
            x + (i - 1) * width,
            vals,
            width,
            label=labels[model],
            color=colors[i],
            edgecolor="white",
            linewidth=0.6,
        )
        for xi, v in zip(x + (i - 1) * width, vals):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_ylim(0, 1.08)
    ax.set_ylabel("ICC(A,1)")
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in quantities])
    ax.set_title("Aim 3 — MSSEG in-distribution: volume can agree while counts fail")
    ax.axhline(0.75, color="#999999", linestyle="--", linewidth=0.8, alpha=0.8)
    ax.legend(frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_PATH, bbox_inches="tight")
    plt.close(fig)
    return FIG_PATH


def _set_run_text(paragraph, text: str) -> None:
    if paragraph.runs:
        paragraph.runs[0].text = text
        for r in paragraph.runs[1:]:
            r.text = ""
    else:
        paragraph.text = text


def update_conclusion(prs: Presentation) -> None:
    slide = prs.slides[7]
    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        joined = "\n".join(p.text for p in shape.text_frame.paragraphs)
        if "For automatic segmentation of small MS lesions" not in joined:
            continue
        bullets = [
            "For automatic segmentation of small MS lesions, the specialist nnU-Net is still the better choice.",
            "MedSAM's weakness is finding lesions, not tracing them.",
            "Aim 3: volume can agree while counts do not — E2c volume ICC 0.82 vs small-count ICC 0.01.",
            "Neither a zoomed-tile fix nor ~7× more training data closed the detection gap.",
        ]
        tf = shape.text_frame
        while len(tf.paragraphs) < len(bullets):
            tf.add_paragraph()
        for i, para in enumerate(tf.paragraphs):
            _set_run_text(para, bullets[i] if i < len(bullets) else "")
        return


def add_aim3_slide(prs: Presentation, fig_path: Path) -> None:
    blank = prs.slide_layouts[6] if len(prs.slide_layouts) > 6 else prs.slide_layouts[-1]
    slide = prs.slides.add_slide(blank)

    title_box = slide.shapes.add_textbox(Inches(0.45), Inches(0.28), Inches(12.4), Inches(0.55))
    p = title_box.text_frame.paragraphs[0]
    p.text = "Aim 3 — Count and volume agreement"
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

    sub = slide.shapes.add_textbox(Inches(0.45), Inches(0.78), Inches(12.4), Inches(0.4))
    sp = sub.text_frame.paragraphs[0]
    sp.text = (
        "Frozen test predictions on MSSEG in-distribution (29 scans). "
        "Small = lesions < 20 mm³."
    )
    sp.font.size = Pt(14)
    sp.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    slide.shapes.add_picture(str(fig_path), Inches(0.5), Inches(1.25), width=Inches(8.6))

    callout = slide.shapes.add_textbox(Inches(9.2), Inches(1.5), Inches(3.5), Inches(4.2))
    ctf = callout.text_frame
    ctf.word_wrap = True
    lines = [
        ("TAKEAWAY", True, 13),
        ("Volume hides the same failure Dice hides.", False, 14),
        ("", False, 10),
        ("E2c MedSAM (no lesion boxes)", True, 12),
        ("Volume ICC 0.82 — looks usable", False, 13),
        ("Small-count ICC 0.01 — unusable", False, 13),
        ("+58 small lesions / scan", False, 13),
        ("", False, 10),
        ("E1 nnU-Net", True, 12),
        ("Volume ICC 0.95", False, 13),
        ("Small-count ICC 0.79", False, 13),
        ("", False, 10),
        ("Experts vs consensus (separate arm):", True, 12),
        ("Volume ICC ~0.97, punctate-count ICC ~0.44", False, 12),
    ]
    first = True
    for text, bold, size in lines:
        para = ctf.paragraphs[0] if first else ctf.add_paragraph()
        first = False
        para.text = text
        para.font.size = Pt(size)
        para.font.bold = bold
        para.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
        para.space_after = Pt(4)

    sld_id_lst = prs.slides._sldIdLst
    new_entry = list(sld_id_lst)[-1]
    sld_id_lst.remove(new_entry)
    sld_id_lst.insert(8, new_entry)


def main() -> None:
    fig = make_figure()
    print("wrote", fig)
    prs = Presentation(str(PPTX))
    # Idempotent: skip adding another Aim3 slide if already present after prior run
    has_aim3 = False
    for slide in prs.slides:
        for shape in slide.shapes:
            if shape.has_text_frame and "Aim 3 — Count and volume agreement" in shape.text_frame.text:
                has_aim3 = True
                break
        if has_aim3:
            break
    update_conclusion(prs)
    if not has_aim3:
        add_aim3_slide(prs, fig)
        print("inserted Aim 3 slide after conclusion")
    else:
        # Refresh figure on existing Aim3 slide if picture present
        for slide in prs.slides:
            texts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    texts.append(shape.text_frame.text)
            if any("Aim 3 — Count and volume agreement" in t for t in texts):
                # Remove old pictures and re-add
                sp_tree = slide.shapes._spTree
                for shape in list(slide.shapes):
                    if shape.shape_type is not None and int(shape.shape_type) == 13:  # PICTURE
                        sp_tree.remove(shape._element)
                slide.shapes.add_picture(str(fig), Inches(0.5), Inches(1.25), width=Inches(8.6))
                print("refreshed Aim 3 figure on existing slide")
                break
    prs.save(str(PPTX))
    print("updated", PPTX)


if __name__ == "__main__":
    main()
