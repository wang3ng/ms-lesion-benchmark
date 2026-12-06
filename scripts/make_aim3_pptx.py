"""Build a standalone Aim 3 PowerPoint with team names and speaker notes."""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation" / "Aim3_Count_Volume_Agreement.pptx"
FIG = ROOT / "experiments" / "E6-biomarkers" / "figures"
TEAM = "Aijing Lin · Yi Cheng · Xuyang Wang · Minghui Zhang"
NAVY = RGBColor(0x1F, 0x4E, 0x79)
INK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x55, 0x55, 0x55)
ACCENT = RGBColor(0xC4, 0x5C, 0x26)
GREEN = RGBColor(0x5B, 0x7C, 0x5A)
LIGHT = RGBColor(0xF4, 0xF6, 0xF8)


def _blank(prs: Presentation):
    return prs.slides.add_slide(prs.slide_layouts[6])


def _rect(slide, left, top, width, height, fill: RGBColor):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    return shape


def _text(slide, left, top, width, height, text, *, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.alignment = align
    return box


def _bullets(slide, left, top, width, height, lines, *, size=18, color=INK):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.level = 0
        p.space_after = Pt(10)
    return box


def _notes(slide, text: str) -> None:
    ns = slide.notes_slide
    tf = ns.notes_text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.text = text.strip()
    p.font.size = Pt(12)


def _footer(slide, n, total=8):
    _text(
        slide,
        Inches(0.5),
        Inches(7.1),
        Inches(12.3),
        Inches(0.3),
        f"Aim 3 · MS Lesion Benchmark · {TEAM} · {n}/{total}",
        size=10,
        color=MUTED,
    )


def slide_title(prs):
    s = _blank(prs)
    _rect(s, 0, 0, prs.slide_width, Inches(0.18), NAVY)
    _rect(s, 0, Inches(1.9), prs.slide_width, Inches(3.2), LIGHT)
    _text(s, Inches(0.7), Inches(2.1), Inches(12), Inches(0.9),
          "Aim 3: Lesion Count and Volume Agreement", size=34, bold=True, color=NAVY)
    _text(s, Inches(0.7), Inches(3.0), Inches(12), Inches(0.5),
          "Do automatic (and expert) masks reproduce the clinical numbers?", size=20, color=MUTED)
    _text(s, Inches(0.7), Inches(3.7), Inches(12), Inches(0.4),
          TEAM, size=16, bold=True, color=INK)
    _text(s, Inches(0.7), Inches(4.2), Inches(12), Inches(0.35),
          "Computer Vision Project  ·  MS Lesion Benchmark  ·  December 2026", size=14, color=MUTED)
    _text(s, Inches(0.7), Inches(4.65), Inches(12), Inches(0.3),
          "Presented by Xuyang Wang (Aim 3 / E6)", size=13, color=ACCENT)
    _footer(s, 1)
    _notes(
        s,
        "Hello — I'm Xuyang Wang. This Aim 3 talk is part of our group project with "
        "Aijing Lin, Yi Cheng, and Minghui Zhang. The group compared nnU-Net with MedSAM "
        "for MS lesion segmentation. My piece is whether the masks still reproduce the "
        "clinical quantities: lesion count and total lesion volume. Spoiler: volume can "
        "look fine while counts — especially small lesions — fall apart.",
    )


def slide_why(prs):
    s = _blank(prs)
    _rect(s, 0, 0, prs.slide_width, Inches(0.12), NAVY)
    _text(s, Inches(0.6), Inches(0.35), Inches(12), Inches(0.5),
          "Why Aim 3 exists", size=28, bold=True, color=NAVY)
    _bullets(
        s,
        Inches(0.7),
        Inches(1.2),
        Inches(12),
        Inches(4.5),
        [
            "MS care uses lesion counts and volumes — not Dice alone.",
            "A large lesion can keep Dice high while tiny lesions are missed.",
            "The group report left count / volume agreement as future work.",
            "Aim 3 scores frozen masks only: no new training.",
            "Question: when volume looks fine, do counts still agree?",
        ],
        size=20,
    )
    _footer(s, 2)
    _notes(
        s,
        "Aijing's main experiments already showed MedSAM's bottleneck is finding lesions, "
        "not tracing them. Clinicians, though, care about counts and volumes. Dice can stay "
        "high if one big lesion is outlined well. Aim 3 fills the gap the draft report left "
        "as future work: take the frozen masks and ask whether laboratory counts and volumes "
        "agree. No new training — analysis only.",
    )


def slide_methods(prs):
    s = _blank(prs)
    _rect(s, 0, 0, prs.slide_width, Inches(0.12), NAVY)
    _text(s, Inches(0.6), Inches(0.35), Inches(12), Inches(0.5),
          "Two arms, one metric stack", size=28, bold=True, color=NAVY)

    for left, title, body, accent in [
        (
            Inches(0.5),
            "Experts vs Consensus",
            "MSSEG train 105 pairs\ntest 266 pairs (incl. GE)\n26-connected lesions\nPunctate: ESD < 3 mm\nscore_biomarkers.py",
            NAVY,
        ),
        (
            Inches(4.7),
            "Frozen model preds",
            "E1, E2a, E2b, E2c, E8\nMSSEG ID / GE / ISBI\nAnima 6-connected rule\nSmall: < 20 mm³ bin\ne6_frozen_agreement.py",
            ACCENT,
        ),
        (
            Inches(8.9),
            "Metrics",
            "Pearson / Spearman\nICC(A,1)\nMAE and bias\nBland–Altman plots\nReport §3.6 + Table 4",
            GREEN,
        ),
    ]:
        _rect(s, left, Inches(1.2), Inches(3.8), Inches(4.6), LIGHT)
        _rect(s, left, Inches(1.2), Inches(3.8), Inches(0.12), accent)
        _text(s, left + Inches(0.2), Inches(1.5), Inches(3.4), Inches(0.5),
              title, size=18, bold=True, color=accent)
        _text(s, left + Inches(0.2), Inches(2.15), Inches(3.4), Inches(3.4),
              body, size=15, color=INK)
    _footer(s, 3)
    _notes(
        s,
        "There are two arms. I built the expert arm: seven MSSEG experts against the "
        "LOP-STAPLE consensus, train and test including GE, with punctate lesions defined "
        "by equivalent-sphere diameter under 3 mm. Yi Cheng later extended Aim 3 to the "
        "group's frozen test predictions — E1 through E8 — using the Anima lesion rule and "
        "the under-20 mm³ small-lesion bin. Those two small-lesion definitions are not "
        "directly comparable; say that up front. Metrics are correlation, ICC, MAE, bias, "
        "and Bland–Altman.",
    )


def slide_experts(prs):
    s = _blank(prs)
    _rect(s, 0, 0, prs.slide_width, Inches(0.12), NAVY)
    _text(s, Inches(0.6), Inches(0.35), Inches(12), Inches(0.5),
          "Experts vs Consensus — volume holds, punctate count does not",
          size=26, bold=True, color=NAVY)

    rows = [
        ("", "Volume ICC", "Punctate-count ICC", "Mean Dice"),
        ("Train (n=105)", "0.954", "0.290", "0.734"),
        ("Test (n=266)", "0.965", "0.437", "0.702"),
        ("GE only (n=56)", "0.979", "0.342", "—"),
    ]
    y0 = Inches(1.15)
    for r, row in enumerate(rows):
        y = y0 + Inches(0.55) * r
        for c, cell in enumerate(row):
            x = Inches(0.6) + Inches(3.0) * c
            bold = r == 0 or c == 0
            color = NAVY if r == 0 else (ACCENT if c == 2 and r > 0 else INK)
            _text(s, x, y, Inches(2.9), Inches(0.45), cell, size=18, bold=bold, color=color)

    _bullets(
        s,
        Inches(0.7),
        Inches(3.6),
        Inches(12),
        Inches(2.8),
        [
            "Same masks: volume can look excellent while small-lesion counts disagree.",
            "Experts 3 and 7 over-call tiny lesions without destroying total volume.",
            "Caveat: consensus is fused from these experts — a ceiling, not an independent reference.",
        ],
        size=17,
    )
    _footer(s, 4)
    _notes(
        s,
        "Walk the table left to right. Volume ICC is about 0.95 to 0.98 on train, test, and "
        "even the GE hold-out. Punctate-count ICC collapses to roughly 0.29 to 0.44. Dice is "
        "still in the 0.7 range, so overlap looks okay. Experts 3 and 7 are the extreme "
        "cases: they keep high volume ICC but over-split or over-call tiny lesions. One "
        "caveat: the consensus is built from these same experts, so this arm overstates "
        "agreement with a truly independent reference. Treat it as a ceiling and a measure "
        "of how much experts disagree among themselves.",
    )


def slide_ba(prs):
    s = _blank(prs)
    _rect(s, 0, 0, prs.slide_width, Inches(0.12), NAVY)
    _text(s, Inches(0.6), Inches(0.35), Inches(12), Inches(0.5),
          "Bland–Altman: training experts vs Consensus", size=26, bold=True, color=NAVY)
    count = FIG / "train_bland_altman_count.png"
    vol = FIG / "train_bland_altman_volume.png"
    if count.exists():
        s.shapes.add_picture(str(count), Inches(0.4), Inches(1.1), width=Inches(6.2))
    if vol.exists():
        s.shapes.add_picture(str(vol), Inches(6.7), Inches(1.1), width=Inches(6.2))
    _text(s, Inches(0.6), Inches(6.5), Inches(12), Inches(0.4),
          "Count bias is larger and more variable than volume bias.", size=16, color=MUTED)
    _footer(s, 5)
    _notes(
        s,
        "These are Bland–Altman plots for the training experts. Left is lesion count; right "
        "is volume in millilitres. Point to the wider scatter and larger positive bias on "
        "count: experts tend to call more lesions than the consensus. Volume stays tighter. "
        "That visual matches the ICC table on the previous slide.",
    )


def slide_models(prs):
    s = _blank(prs)
    _rect(s, 0, 0, prs.slide_width, Inches(0.12), NAVY)
    _text(s, Inches(0.6), Inches(0.35), Inches(12), Inches(0.5),
          "Frozen models — volume can agree while counts fail", size=26, bold=True, color=NAVY)
    fig = FIG / "aim3_icc_e1_e2c_e8.png"
    if fig.exists():
        s.shapes.add_picture(str(fig), Inches(0.4), Inches(1.0), width=Inches(8.5))
    _text(
        s,
        Inches(9.1),
        Inches(1.3),
        Inches(3.6),
        Inches(4.8),
        "TAKEAWAY\n\n"
        "E2c MedSAM\n"
        "Volume ICC 0.82\n"
        "Small-count ICC 0.01\n"
        "+58 small lesions / scan\n\n"
        "E1 nnU-Net\n"
        "Volume ICC 0.95\n"
        "Small-count ICC 0.79\n\n"
        "Dice and volume both hide\nthe detection failure.",
        size=15,
        color=INK,
    )
    _footer(s, 6)
    _notes(
        s,
        "This uses the group's frozen test predictions that Aijing trained and Yi scored for "
        "Aim 3. Stay on in-distribution MSSEG. nnU-Net is the blue bars: count, volume, and "
        "small-count ICCs all stay high. MedSAM without lesion boxes — E2c, orange — is the "
        "punchline: volume ICC 0.82 looks usable, but small-count ICC is 0.01, with about 58 "
        "extra tiny false positives per scan that barely move volume. E8 helps a little but "
        "does not close the gap. This is the same clinical story as the expert arm, sharper.",
    )


def slide_ge(prs):
    s = _blank(prs)
    _rect(s, 0, 0, prs.slide_width, Inches(0.12), NAVY)
    _text(s, Inches(0.6), Inches(0.35), Inches(12), Inches(0.5),
          "Unseen GE scanner — small counts remain fragile", size=26, bold=True, color=NAVY)
    rows = [
        ("Model", "Count ICC", "Volume ICC", "Small-count ICC"),
        ("E1 nnU-Net", "0.901", "0.940", "0.592"),
        ("E2c MedSAM", "0.314", "0.390", "0.035"),
        ("E8 zoomed", "0.452", "0.448", "0.046"),
    ]
    y0 = Inches(1.4)
    for r, row in enumerate(rows):
        y = y0 + Inches(0.6) * r
        for c, cell in enumerate(row):
            x = Inches(0.8) + Inches(3.0) * c
            bold = r == 0 or c == 0
            color = NAVY if r == 0 else (ACCENT if c == 3 and r > 0 else INK)
            _text(s, x, y, Inches(2.9), Inches(0.5), cell, size=18, bold=bold, color=color)
    _bullets(
        s,
        Inches(0.8),
        Inches(4.2),
        Inches(11.5),
        Inches(2.2),
        [
            "nnU-Net keeps high count/volume ICC on GE; small-count ICC drops.",
            "Lesion-agnostic MedSAM loses volume agreement too on GE (~0.39–0.45).",
            "n = 8 GE exams — wide CIs; direction matches the in-distribution story.",
        ],
        size=17,
    )
    _footer(s, 7)
    _notes(
        s,
        "On the unseen GE scanner, nnU-Net still has strong count and volume ICC, but "
        "small-count ICC falls to about 0.59. Lesion-agnostic MedSAM loses volume agreement "
        "as well — around 0.39 to 0.45 — and small-count ICC is near zero. Only eight GE "
        "exams, so confidence intervals are wide; the direction matches the in-distribution "
        "result. Tie this back to Aijing's finding that small lesions and the held-out "
        "scanner are the hard cases.",
    )


def slide_end(prs):
    s = _blank(prs)
    _rect(s, 0, 0, prs.slide_width, Inches(0.12), NAVY)
    _text(s, Inches(0.6), Inches(0.4), Inches(12), Inches(0.5),
          "What Aim 3 adds", size=28, bold=True, color=NAVY)
    _bullets(
        s,
        Inches(0.7),
        Inches(1.1),
        Inches(12),
        Inches(3.3),
        [
            "Implemented the clinical metric stack and E6 scorers (Xuyang).",
            "Scored 7 MSSEG experts vs Consensus — train, test, GE (Xuyang).",
            "Extended Aim 3 to frozen E1–E8 test preds (Yi Cheng).",
            "Group models and MedSAM comparison (Aijing Lin, with Yi).",
            "Same pattern: volume ICC can stay high while small counts collapse.",
        ],
        size=18,
    )
    _rect(s, Inches(0.6), Inches(4.6), Inches(12.2), Inches(1.0), LIGHT)
    _text(
        s,
        Inches(0.85),
        Inches(4.8),
        Inches(11.7),
        Inches(0.7),
        "Bottom line: for MS lesions, score counts — especially small ones — not Dice or volume alone.",
        size=17,
        bold=True,
        color=NAVY,
    )
    _text(
        s,
        Inches(0.7),
        Inches(5.85),
        Inches(12),
        Inches(0.7),
        f"Team: {TEAM}\nArtifacts: experiments/E6-biomarkers/ · proposal/final_report.pdf §3.6 · agreement_icc.csv",
        size=13,
        color=MUTED,
    )
    _footer(s, 8)
    _notes(
        s,
        "Close by naming the team and what Aim 3 adds. I owned the expert arm, metric code, "
        "and scorers. Yi extended the frozen-model table. Aijing led the MedSAM versus "
        "nnU-Net experiments that produced those masks. Minghui is on the author list for "
        "the group project. The takeaway for the audience: if you only look at Dice or "
        "volume, you can miss a complete failure on small-lesion counts. Happy to take "
        "questions.",
    )


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide_title(prs)
    slide_why(prs)
    slide_methods(prs)
    slide_experts(prs)
    slide_ba(prs)
    slide_models(prs)
    slide_ge(prs)
    slide_end(prs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
