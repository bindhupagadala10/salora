#!/usr/bin/env python3
"""Build the IJSSIC submission .docx from the verified, compiled manuscript content."""
import re
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from PIL import Image

BASE = "/Users/bindhupagadala/personal/hons_journal"
EQS = "/private/tmp/claude-501/s/907072413536/scratchpad/docx_build/eqs"
OUT = "/private/tmp/claude-501/s/907072413536/scratchpad/docx_build/SALoRA_IJSSIC.docx"

FONT = "Times New Roman"
BODY_PT = 12

doc = Document()

# ---- base style ----
normal = doc.styles["Normal"]
normal.font.name = FONT
normal.font.size = Pt(BODY_PT)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.0

sec = doc.sections[0]
sec.page_width = Inches(8.27)
sec.page_height = Inches(11.69)
sec.top_margin = Inches(1)
sec.bottom_margin = Inches(1)
sec.left_margin = Inches(1)
sec.right_margin = Inches(1)


def add_para(text="", bold=False, italic=False, size=BODY_PT, align=None, space_after=6, space_before=0, font=FONT):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(space_before)
    if align is not None:
        p.alignment = align
    if text:
        run = p.add_run(text)
        run.bold = bold
        run.italic = italic
        run.font.size = Pt(size)
        run.font.name = font
    return p


def add_runs(paragraph, parts):
    """parts: list of (text, bold, italic) tuples appended to an existing paragraph."""
    for text, bold, italic in parts:
        run = paragraph.add_run(text)
        run.bold = bold
        run.italic = italic
        run.font.size = Pt(BODY_PT)
        run.font.name = FONT


def parse_inline(text):
    """Very small markup parser: **bold**, *italic*, [n] citations stay plain."""
    parts = []
    pattern = re.compile(r"\*\*(.+?)\*\*|\*(.+?)\*")
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            parts.append((text[pos:m.start()], False, False))
        if m.group(1) is not None:
            parts.append((m.group(1), True, False))
        else:
            parts.append((m.group(2), False, True))
        pos = m.end()
    if pos < len(text):
        parts.append((text[pos:], False, False))
    return parts


def body_para(text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=8, indent_first=False):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    if indent_first:
        p.paragraph_format.first_line_indent = Inches(0.25)
    add_runs(p, parse_inline(text))
    return p


def heading1(num, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run(f"{num}  {text}")
    run.bold = True
    run.font.size = Pt(14)
    run.font.name = FONT
    return p


def heading2(num, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(f"{num}  {text}")
    run.bold = True
    run.font.size = Pt(BODY_PT)
    run.font.name = FONT
    return p


def heading_star(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(14)
    run.font.name = FONT
    return p


def add_equation_image(path, caption, height_in=0.45, max_width_in=6.0):
    """Size by HEIGHT, not width: these equation PNGs have very different
    aspect ratios (a tall stacked fraction vs. a wide single-line formula),
    so a fixed width made short/wide equations tiny and tall/narrow ones
    (like Eq. 1's stacked sums) blow up to several inches tall. Sizing by
    a fixed height keeps the glyphs a consistent, display-equation-sized
    scale regardless of each image's own aspect ratio."""
    with Image.open(path) as im:
        w_px, h_px = im.size
    aspect = w_px / h_px
    width_in = min(height_in * aspect, max_width_in)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run()
    run.add_picture(path, width=Inches(width_in), height=Inches(height_in))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(10)
    r = cap.add_run(f"({caption})")
    r.italic = True
    r.font.size = Pt(BODY_PT)
    r.font.name = FONT


def set_cell_text(cell, text, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER, size=10):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = FONT


def set_cell_border(cell, **kwargs):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge in ("top", "bottom"):
        if edge in kwargs:
            tag = f"w:{edge}"
            el = OxmlElement(tag)
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(kwargs[edge]))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
            tcBorders.append(el)
    tcPr.append(tcBorders)


def add_table(title_text, headers, rows, col_widths=None, body_size=10):
    cap = doc.add_paragraph()
    cap.paragraph_format.space_before = Pt(10)
    cap.paragraph_format.space_after = Pt(4)
    r = cap.add_run(title_text)
    r.bold = True
    r.font.size = Pt(BODY_PT)
    r.font.name = FONT

    ncols = len(headers)
    table = doc.add_table(rows=1 + len(rows), cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    for j, h in enumerate(headers):
        set_cell_text(table.rows[0].cells[j], h, bold=True, size=body_size)
        set_cell_border(table.rows[0].cells[j], top=8, bottom=4)

    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            bold = False
            if isinstance(val, tuple):
                val, bold = val
            align = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            set_cell_text(table.rows[i + 1].cells[j], val, bold=bold, align=align, size=body_size)
    for j in range(ncols):
        set_cell_border(table.rows[-1].cells[j], bottom=8)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return table


def add_figure(img_path, caption_text, width=5.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    run = p.add_run()
    run.add_picture(img_path, width=Inches(width))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(10)
    r = cap.add_run(caption_text)
    r.bold = True
    r.font.size = Pt(10)
    r.font.name = FONT


# ============================================================
# Title page
# ============================================================

p = add_para(
    "Ante-Hoc Representation Drift for Layer-Wise LoRA Rank Allocation: A Comparative Study",
    bold=True, size=16, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10, space_before=4,
)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("Bindhu Pagadala")
run.font.name = FONT
run.font.size = Pt(12)
sup = p.add_run("1")
sup.font.superscript = True
sup.font.size = Pt(12)
sup.font.name = FONT
run2 = p.add_run(", Raghavendra M Devadas")
run2.font.name = FONT
run2.font.size = Pt(12)
sup2 = p.add_run("2")
sup2.font.superscript = True
sup2.font.size = Pt(12)
sup2.font.name = FONT
p.paragraph_format.space_after = Pt(4)

for line in [
    "1 School of Computer Engineering, Manipal Institute of Technology, Bengaluru, India",
    "2 Assistant Professor – Senior Scale, School of Computer Engineering, Manipal Institute of Technology, Bengaluru, India",
    "Email: bindhupagadala10@gmail.com, raghavendra.devadas@manipal.edu",
    "*Corresponding Author: Bindhu Pagadala, pagadala.mitblr2023@learner.manipal.edu, +91 8187800323",
]:
    add_para(line, size=10, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)

doc.add_paragraph().paragraph_format.space_after = Pt(6)

# ---- Abstract ----
add_para("Abstract", bold=True, size=13, space_before=8, space_after=6)
body_para(
    "Parameter-efficient fine-tuning (PEFT) methods such as Low-Rank Adaptation (LoRA) typically allocate "
    "capacity uniformly or adapt it *during* training from gradient- or weight-derived signals, an established "
    "*in-training* paradigm. We instead study a distinct, pre-training paradigm: whether *ante-hoc* representation "
    "drift, measured before target-domain training from a frozen source model’s representations, is a trustworthy "
    "prior for layer-wise rank allocation. Using RoBERTa-base trained on the Multi-Genre Natural Language Inference "
    "corpus (MNLI) and evaluated under distribution shift on the Worker-and-AI Natural Language Inference dataset "
    "(WANLI) and Adversarial Natural Language Inference (ANLI, rounds 1–3), we measure layer-wise drift with two "
    "established metrics, Maximum Mean Discrepancy (MMD) and Sinkhorn distance. Each metric is independently stable "
    "across sample sizes, but the two are highly sensitive to preprocessing: after correcting pooling and "
    "normalization, no target shows a significant MMD-Sinkhorn correlation at p < 0.05, though the two still yield "
    "descriptively different rank allocations. Drift magnitude also dissociates from zero-shot difficulty: ANLI R3 "
    "is the hardest target by accuracy yet shows the lowest Sinkhorn drift of all four domains and lower MMD than "
    "ANLI R1/R2 (WANLI’s MMD is lowest overall). In a programmatically verified, budget-matched comparison of six "
    "rank-allocation strategies (two drift-guided methods, uniform allocation, random allocation, and two "
    "inverse-drift controls) across three target domains and three seeds, neither drift-guided strategy consistently "
    "outperformed uniform LoRA across the tested settings; the reported mean ± standard-deviation ranges are "
    "descriptive summaries of three seeds, not inferential confidence intervals. We present this as a comparative "
    "study of ante-hoc drift metrics against established and control baselines: drift-guided allocation is not yet "
    "a reliable planning signal and should not be trusted without independent validation against ground-truth "
    "difficulty, for which we outline a protocol.",
    space_after=10,
)

p = doc.add_paragraph()
r = p.add_run("Keywords: ")
r.bold = True
r.font.size = Pt(BODY_PT)
r.font.name = FONT
r2 = p.add_run(
    "parameter-efficient fine-tuning, low-rank adaptation, distribution shift, maximum mean discrepancy, "
    "optimal transport"
)
r2.font.size = Pt(BODY_PT)
r2.font.name = FONT
p.paragraph_format.space_after = Pt(14)

# ============================================================
# 1 Introduction
# ============================================================
heading1("1", "Introduction")

body_para(
    "Low-Rank Adaptation (LoRA) [1] freezes pretrained weights and injects a low-rank update at a single, fixed "
    "rank applied uniformly across every targeted layer, a simplifying assumption since different transformer "
    "layers plausibly need different adaptation capacity; a growing body of *adaptive-rank* LoRA variants "
    "(Sec. 2) addresses this by computing a per-layer rank *during* fine-tuning (gradient-based importance, "
    "Fisher information, or singular-value pruning). We call this entire family, AdaLoRA [2] and its successors, "
    "*in-training* rank allocation: a distinct paradigm from the one this paper investigates, since by "
    "construction it cannot inform a rank decision before training begins. This raises a narrower question: can "
    "a signal computed *before* any target-domain training, purely from how its unlabeled data looks to the "
    "frozen source model’s existing representations, usefully inform where to allocate LoRA rank? We call such "
    "a signal *ante-hoc*, since it needs no gradient computation, no labels, and no target-domain training at all."
)

body_para(
    "We operationalize this question using two established measures of distributional difference, Maximum Mean "
    "Discrepancy (MMD) and Sinkhorn (entropic-regularized Wasserstein) distance, computed layer-by-layer between "
    "a frozen RoBERTa-base model’s representations of its source domain (the Multi-Genre Natural Language "
    "Inference corpus, MNLI [3]) and four target domains known to cause substantial zero-shot degradation: the "
    "Worker-and-AI Natural Language Inference dataset (WANLI [4]) and Adversarial Natural Language Inference, "
    "rounds 1–3 (ANLI [5]). This drift profile sets a fixed LoRA rank budget across layers, compared against "
    "uniform allocation and randomized/inverted-drift controls under an identical, verified parameter budget; the "
    "comparison is confined to the ante-hoc paradigm and its training-free controls, and a head-to-head test "
    "against the in-training paradigm is left to future work (Sec. 7)."
)

body_para(
    "We present this work as a comparative study, not a new state-of-the-art method, evaluating six "
    "rank-allocation strategies under an identical, verified parameter budget. Our contributions are:"
)

for i, text in enumerate([
    "A reproducible, verified methodology for measuring ante-hoc layer-wise representation drift and allocating "
    "LoRA rank from it under a programmatically-matched parameter budget.",
    "Two empirical findings characterizing the measurement itself: MMD and Sinkhorn are highly "
    "preprocessing-sensitive, showing no significant correlation once corrected though still yielding "
    "descriptively different rank allocations; and drift magnitude does not track zero-shot difficulty.",
    "A systematic, multi-seed comparative evaluation of six rank-allocation strategies on real LoRA training, "
    "showing that neither drift-guided strategy consistently outperformed uniform LoRA across the tested "
    "settings.",
], start=1):
    p = doc.add_paragraph(style="List Number")
    p.paragraph_format.space_after = Pt(6)
    add_runs(p, parse_inline(text))

# ============================================================
# 2 Related Work
# ============================================================
heading1("2", "Related Work")
heading2("2.1", "Low-rank and adaptive-rank PEFT")

body_para(
    "LoRA [1] freezes pretrained weights and learns a low-rank additive update at a single rank applied "
    "uniformly across targeted layers. AdaLoRA [2] was, to our knowledge, the first to allocate rank "
    "non-uniformly, parameterizing updates via SVD and pruning singular values by an importance score computed "
    "during training. Subsequent methods extend this idea with different in-training signals, including dynamic "
    "contribution-driven budgets (La-LoRA [6]), diagonal Fisher-information (LAARA [7]), elastic "
    "pruning/expansion (ElaLoRA [8]), Bayesian per-layer importance (BaRA [9]), and the frozen weights’ stable "
    "rank as a static prior (SR-LoRA [10]). In every case, the allocation signal is computed during fine-tuning "
    "or derived from the model’s weights alone, independent of the target domain’s distribution: none allocate "
    "rank from a pre-computed source-target difference measurement, the signal this work investigates."
)

heading2("2.2", "Distributional distance metrics for domain shift")
body_para(
    "MMD and the Wasserstein/optimal-transport distance are established tools for quantifying and minimizing "
    "domain divergence [11, 12], typically as an adversarial training objective rather than a diagnostic "
    "measurement taken before training. Wang et al. [13] caution that standard MMD-based domain adaptation can "
    "be insensitive to certain real distributional shifts, consistent with our own finding of MMD/Sinkhorn "
    "preprocessing sensitivity. Centered Kernel Alignment (CKA) [14] compares representation *spaces* on the "
    "*same* input data, not the same layer across *different* data; its invariance to rotation and scaling may "
    "under-report the shift we target, so we use it only as a validation candidate (Sec. 6), not a primary "
    "signal. A complementary alternative is the classifier-induced H-divergence [15], estimable via a domain "
    "classifier; we leave it to future work, as we do *transferability estimation* (e.g., LogME, H-score), which "
    "scores how well fine-tuning will transfer, using target labels and one global per-task score rather than our "
    "per-layer, label-free decomposition."
)

# ============================================================
# 3 Methodology
# ============================================================
heading1("3", "Methodology")
heading2("3.1", "Source model and datasets")

body_para(
    "We use RoBERTa-base fine-tuned on the MNLI [3] training set (392,702 examples; 3 epochs, learning rate "
    "2×10⁻⁵, batch size 16, AdamW, weight decay 0.01, warmup ratio 0.10) as the frozen source model, evaluated "
    "zero-shot on the MNLI matched (9,815 examples) and mismatched (9,832 examples) validation sets. We evaluate "
    "distribution shift against four target domains, each on its full test/validation split: WANLI [4] (5,000 "
    "examples) and ANLI rounds 1–3 [5] (1,000, 1,000, and 1,200 examples respectively), both adversarially- or "
    "cartography-constructed NLI benchmarks causing substantial zero-shot degradation (construction detailed in "
    "Sec. 5.4). All four receive the drift analysis (Secs. 5.2–5.4); the multi-seed LoRA comparison (Sec. 5.6) "
    "covers only three, WANLI and ANLI R1/R2, with ANLI R3 held at a single seed (Sec. 7)."
)

body_para(
    "**Data-split disclosure.** For WANLI, the ante-hoc drift profile is estimated from its *training* split, "
    "while LoRA training and evaluation use WANLI’s separate, disjoint train/test split pair; the unlabeled "
    "evaluation inputs therefore play no role in the drift measurement or the resulting rank allocation for this "
    "target. For ANLI (R1–R3), by contrast, the drift profile is estimated from the same dev_r{1,2,3} split that "
    "LoRA training later uses, under the variable name test, both to select the best checkpoint by per-epoch "
    "accuracy (Sec. 5.6) and to report final accuracy: the unlabeled evaluation inputs for ANLI therefore do "
    "inform the rank allocation, since the drift metrics (Sec. 3.3) use only the inputs, never the labels, of "
    "that split. We verified this directly against the project’s data-loading code "
    "(sample_validation_sets.py for the drift-analysis samples, train_salora.py for the LoRA train/eval split "
    "and the checkpoint-selection logic) rather than inferring it from dataset sizes. This is a genuine "
    "limitation specific to the ANLI comparisons: the checkpoint-selection split and the reported-accuracy split "
    "are also identical (not a separate held-out validation set), which can optimistically bias all ANLI "
    "accuracy figures by an amount this study does not estimate; any such bias would apply to every method and "
    "seed alike, since all share the same split. A follow-up study should estimate ANLI drift from the training "
    "split instead, and carve out a validation split distinct from the final test split for checkpoint "
    "selection."
)

heading2("3.2", "Representation extraction")
body_para(
    "For a source sample X (drawn from MNLI) and a target sample Y, we extract hidden states hℓ(x) ∈ ℝ⁷⁶⁸ at "
    "every layer ℓ ∈ {0, …, 12} (embedding layer plus 12 encoder layers) of the frozen source model, using "
    "attention-mask-weighted mean pooling:"
)
add_equation_image(f"{EQS}/eq1.png", "1", height_in=0.9)
body_para(
    "where mₜ ∈ {0,1} is the attention mask at token position t and T is the (dynamically, per-batch) padded "
    "sequence length. We verified this matters: naive unweighted pooling includes padding positions in the mean "
    "and is non-deterministic across batches, since T varies with the other examples in a batch."
)

heading2("3.3", "Drift metrics")
body_para(
    "For each layer ℓ, let Xℓ = {x₁,…,xₙ} and Yℓ = {y₁,…,yₘ} denote the pooled source and target "
    "representations at that layer."
)
body_para(
    "*1) Maximum Mean Discrepancy:* We use the biased empirical estimator of squared MMD under a Gaussian RBF "
    "kernel k(a,b) = exp(−‖a−b‖²₂ / 2σ²):"
)
add_equation_image(f"{EQS}/eq2.png", "2", height_in=0.42)
body_para(
    "with kernel bandwidth σ² set per-layer by the median heuristic over pairwise squared distances in the pooled "
    "set Zℓ = Xℓ ∪ Yℓ (excluding self-distances)."
)
body_para(
    "*2) Sinkhorn Distance:* We L2-normalize each pooled vector, x̃ᵢ = xᵢ/‖xᵢ‖2, and define the cost matrix "
    "Cᵢⱼ = ‖x̃ᵢ − ỹⱼ‖2. With uniform marginals a = (1/n)𝟙ₙ, b = (1/m)𝟙ₘ, and U(a,b) = {P ∈ ℝⁿˣᵐ≥₀ : P𝟙ₘ = a, "
    "Pᵀ𝟙ₙ = b}, we solve for the entropic-regularized optimal transport plan:"
)
add_equation_image(f"{EQS}/eq3.png", "3", height_in=0.5)
body_para(
    "with regularization strength λ = 1.0, via the Sinkhorn–Knopp matrix-scaling iteration P⁽ᵏ⁾ = "
    "diag(u⁽ᵏ⁾) K diag(v⁽ᵏ⁾), Kᵢⱼ = exp(−Cᵢⱼ/λ), with u⁽ᵏ⁾, v⁽ᵏ⁾ updated by alternating projection onto the "
    "marginal constraints until convergence. We then report only the transport-cost term at this plan, "
    "Wλ(Xℓ,Yℓ) = ⟨P⋆, C⟩, not the full regularized objective above: the entropy term that shaped P⋆ is not "
    "added back in. This is the conventional, if loosely named, “Sinkhorn distance,” distinct from the debiased "
    "Sinkhorn *divergence* (which we do not compute); our values are the cost of an entropically-regularized "
    "plan, carrying its bias uncorrected, not an entropy-corrected distance in its own right."
)
body_para(
    "Both metrics are computed and reported separately for every layer, target, and sample size; *we never "
    "average or combine them*, since they capture different aspects of a distributional difference (MMD, mean "
    "discrepancy in a kernel-induced feature space; Sinkhorn, the full transport cost, including higher-order "
    "shape differences), and combining them would obscure a difference between them we show (Sec. 5) is itself "
    "informative. We also note a deliberate asymmetry: Sinkhorn uses L2-normalized representations while MMD "
    "uses raw representations with a median-heuristic bandwidth, standard convention for each metric "
    "individually, but one that raises a fair question about whether the instability reported in Sec. 5.3 is "
    "partly a normalization artifact; we test this directly there by recomputing MMD on Sinkhorn’s normalized "
    "representations."
)

heading2("3.4", "Rank allocation algorithm")
body_para(
    "Given a drift profile D₁,…,D₁₂ over the 12 encoder layers (embedding layer excluded, since no LoRA module "
    "exists there), we compute normalized weights wℓ = Dℓ/ΣⱼDⱼ and raw ranks rawℓ = R_total·wℓ, where "
    "R_total = 96 (matching a uniform baseline of rank 8 across 12 layers). Raw ranks are converted to integers "
    "via largest-remainder (Hamilton) apportionment: each layer takes ⌊rawℓ⌋, and the k = R_total − Σℓ⌊rawℓ⌋ "
    "layers with the largest fractional remainder (ties broken by layer index) each receive one more unit, so "
    "Σℓrℓ = R_total exactly. Ranks are then clamped to [r_min, r_max] = [1, 16]; any shortfall or surplus is "
    "redistributed one unit at a time to the eligible layer whose raw rank is furthest above (shortfall) or "
    "below (surplus) its allocated rank, ties broken by layer index, restoring the exact total."
)
body_para(
    "**Parameter budget vs. effective scaling.** The total trainable-parameter budget is matched exactly across "
    "methods (887,811 parameters; verified in Sec. 3.5), and LoRA α = 16 is held constant across every layer and "
    "method, so the nominal rank budget is the only variable deliberately manipulated between methods. This is "
    "not the same as holding the *comparison* free of confounds, however: LoRA’s effective update scale is α/r, "
    "so a fixed α with layer-varying r also varies each layer’s effective update scale under every non-uniform "
    "allocation. Because each method’s rank pattern differs, so does its scaling pattern: the confound is not "
    "one bias shared identically across methods but a distinct one per allocation. We disclose this as an "
    "unresolved limitation on the comparisons in Sec. 5.6, not one this study corrects for, and it is the reason "
    "we state that section’s result narrowly (neither drift-guided strategy consistently outperformed uniform "
    "LoRA across the tested settings) rather than as a claim that rank placement itself has no effect."
)
body_para(
    "This procedure is applied identically, with only Dℓ differing, for: **Drift-MMD** and **Drift-Sinkhorn** "
    "(the two drift profiles), **Random** (i.i.d. Uniform(0,1) weights per layer, normalized and apportioned "
    "identically, under a fixed allocation seed independent of the training seed), and **Inverse-drift** "
    "(D′ℓ = 1/(Dℓ+ε), ε = 10⁻⁸), so any difference in downstream results is attributable to the allocation "
    "signal, not the rounding logic."
)

heading2("3.5", "Parameter budget verification")
body_para(
    "We verify, rather than assume, that every method trains the same total parameters. The PEFT library’s "
    "get_peft_model automatically wraps the classifier head in a trainable modules_to_save entry when "
    "task_type=SEQ_CLS, contributing 592,899 trainable parameters independent of the LoRA rank pattern, "
    "confirmed for both a uniform (r=8) and a non-uniform allocation, and re-confirmed on two PEFT versions "
    "(0.17.0, 0.20.0). Combined with the LoRA-only budget of Σℓ2×rℓ×1536 = 294,912 parameters (query and value "
    "projections, hidden size 768), every non-zero-shot method in this study trains exactly 887,811 parameters "
    "in total, verified programmatically and logged per run."
)
body_para(
    "This exact equality is not achievable for AdaLoRA [2], which belongs to the in-training paradigm (Sec. 2), "
    "not this study’s ante-hoc comparison; we record its budget accounting for the cross-paradigm comparison "
    "scoped to future work (Sec. 7). Its PEQ parameterization (a learned per-rank-unit singular value E) masks "
    "values to zero while pruning rather than shrinking tensors, confirmed in peft’s implementation, so its raw "
    "trainable-parameter count stays fixed at its initial rank (init_r = 16): 1,183,107 parameters, not "
    "comparable to 887,811. The closest match is the *effective* budget its importance-based pruning converges "
    "to at target_r = 8: 24×8×(2×768+1)+592,899 = 888,003, a disclosed 0.02% overhead over 887,811 from the E "
    "vectors plain LoRA lacks."
)

# ============================================================
# 4 Experimental Setup
# ============================================================
heading1("4", "Experimental Setup")
body_para(
    "All training uses the identical configuration as the uniform-LoRA baseline: learning rate 2×10⁻⁴, 3 "
    "epochs, batch size 16, target modules {query, value}, LoRA dropout 0.1, bias disabled. Seed 42 alone is "
    "used for the illustrative single-run results here (Table 5.3, budget checks below); Sec. 5.6 instead uses "
    "all three seeds (42, 123, 2024; Table 5.5). Drift profiles were computed at N ∈ {250, 500, 750, 950} to "
    "assess stability, and the rank-allocation mechanism (Sec. 3.4) was verified against the trained checkpoint "
    "before training: per-layer ranks as specified, only the intended 24 modules receiving LoRA parameters, and "
    "the parameter-budget accounting above."
)

# ============================================================
# 5 Results
# ============================================================
heading1("5", "Results")
heading2("5.1", "Zero-shot degradation under distribution shift")
body_para(
    "Table 5.1 confirms substantial degradation moving from the source domain to each target: accuracy falls "
    "from 87.6% on MNLI to 60.9% on WANLI and to 28.6–31.3% on ANLI (chance is 33.3% for 3-way NLI)."
)
add_table(
    "Table 5.1: Zero-shot accuracy of the frozen source model",
    ["Dataset", "Accuracy (%)", "Macro F1 (%)"],
    [
        ["MNLI (matched)", "87.65", "87.61"],
        ["MNLI (mismatched)", "87.59", "87.54"],
        ["WANLI", "60.88", "59.66"],
        ["ANLI R1", "31.30", "31.00"],
        ["ANLI R2", "30.10", "29.78"],
        ["ANLI R3", "28.58", "27.64"],
    ],
)

heading2("5.2", "Drift profile stability")
body_para(
    "Across N=250 to N=950, the layer-wise MMD profile varies by at most 13% (relative) and Sinkhorn by at most "
    "1.1%, with the argmax and argmin layers unchanged across sample sizes (Fig. 5.1 shows the Sinkhorn profile "
    "at N=950). This indicates both metrics’ *relative, layer-wise ordering* is stable at this sample-size "
    "range, though rank stability does not establish that either estimator’s *absolute magnitude* has "
    "converged: our biased, V-statistic MMD estimator (Sec. 3.3) is consistent as n→∞, whereas the Sinkhorn "
    "cost carries an entropic bias set by λ that sample size alone cannot remove."
)
add_figure(
    f"{BASE}/paper/figures/sinkhorn_layers.png",
    "Figure 5.1: Layer-wise Sinkhorn drift profile (N=950) for all four targets. The non-monotonic shape (a dip "
    "around layers 2–3, then a rise to a maximum at layer 12) is shared across targets, consistent with the "
    "sample-size-stability result above; the four lines track closely despite the targets’ very different "
    "zero-shot accuracies (Table 5.1).",
)

heading2("5.3", "MMD and Sinkhorn are preprocessing-sensitive, not reliably correlated")
body_para(
    "Table 5.2 reports the Spearman correlation between the two metrics’ layer-wise profiles for each target: "
    "before correcting the attention-mask pooling bug described in Sec. 3.2 (pre-fix), after correcting it "
    "(post-fix, raw MMD), and after additionally recomputing MMD on the same L2-normalized representations "
    "Sinkhorn uses (Sec. 3.3), to test whether this instability survives matched normalization as well as "
    "pooling correction."
)
add_table(
    "Table 5.2: MMD–Sinkhorn Spearman correlation (layer-wise, N=950): pre-fix, post-fix (raw MMD), and "
    "post-fix with MMD on L2-normalized representations",
    ["Target", "Pre-fix", "Post-fix (raw)", "Post-fix (norm.)"],
    [
        ["WANLI", "−0.32 (n.s.)", "+0.08 (n.s.)", "+0.25 (n.s.)"],
        ["ANLI R1", "−0.66 (p<0.05)", "−0.63 (p<0.05)", "−0.34 (n.s., p=0.26)"],
        ["ANLI R2", "−0.65 (p<0.05)", "−0.40 (n.s., p=0.17)", "−0.18 (n.s., p=0.57)"],
        ["ANLI R3", "−0.41 (n.s.)", "+0.54 (n.s., p=0.055)", "+0.55 (n.s., p=0.052)"],
    ],
)
add_para("n.s. = not significant (p ≥ 0.05).", italic=True, size=9, space_after=8)

body_para(
    "Only ANLI R1’s significant anti-correlation survives the pooling correction unchanged; ANLI R2 loses "
    "significance, and ANLI R3 flips sign entirely, moving from a non-significant negative correlation to a "
    "borderline-significant positive one. We interpret this as evidence that whichever drift metric is chosen "
    "is not an interchangeable implementation detail: this preprocessing sensitivity is not uniform across "
    "domains, and even the correlation’s *direction* can flip with a representation-extraction detail (pooling) "
    "that might otherwise be treated as a minor implementation choice."
)
body_para(
    "*Normalization ablation.* MMD and Sinkhorn are, by convention, computed under different normalization "
    "(Sec. 3.3); the post-fix (norm.) column of Table 5.2 tests whether that instability survives once this "
    "asymmetry is removed, and the result is mixed. ANLI R1’s correlation, the single significant finding that "
    "survived the pooling-bug fix, does *not* survive normalization-matching: it weakens from ρ = −0.63 "
    "(p < 0.05) to ρ = −0.34 (p = 0.26). ANLI R2 weakens similarly (−0.40 → −0.18, already non-significant "
    "either way), ANLI R3’s positive correlation is essentially unchanged (+0.54 → +0.55), and WANLI’s remains "
    "non-significant throughout. Under matched normalization, no target shows a significant MMD-Sinkhorn "
    "correlation at p < 0.05; the one significant result in this paper was itself sensitive to a second "
    "methodological choice beyond pooling, pointing to preprocessing sensitivity rather than a demonstrated "
    "disagreement, and reinforcing our view that so sensitive a signal should not be trusted as an "
    "adaptation-planning prior without the controlled validation in Sec. 6."
)
body_para(
    "This difference is not just a statistical abstraction: it produces concretely different rank allocations "
    "for the same target, regardless of whether their correlation reaches significance. Table 5.3 shows the "
    "actual per-layer allocation computed for ANLI R1 under each metric. Drift-MMD stays close to the uniform "
    "baseline (ranks 6–9 at every layer), whereas Drift-Sinkhorn is sharply non-uniform, falling to 5 at layers "
    "2–5 and rising to the maximum allowed rank of 16 at layer 12. Both allocations satisfy Σℓrℓ = 96 exactly "
    "(Sec. 3.4), so this is a genuine, descriptive difference about *where* to spend an identical budget, not an "
    "artifact of different total capacity."
)
add_table(
    "Table 5.3: Per-layer LoRA rank allocation for ANLI R1 (R_total=96 throughout)",
    ["Layer", "Uniform", "Drift-MMD", "Drift-Sinkhorn"],
    [
        ["1", "8", "8", "8"], ["2", "8", "9", "5"], ["3", "8", "8", "5"], ["4", "8", "8", "5"],
        ["5", "8", "8", "5"], ["6", "8", "9", "6"], ["7", "8", "9", "6"], ["8", "8", "8", "8"],
        ["9", "8", "8", "10"], ["10", "8", "8", "10"], ["11", "8", "7", "12"], ["12", "8", "6", "16"],
    ],
)

heading2("5.4", "Drift magnitude dissociates from zero-shot difficulty")
body_para(
    "We use zero-shot accuracy as our operational measure of difficulty throughout this subsection; it indexes "
    "how hard a target is for the *frozen, untrained* model, not how much a target benefits from fine-tuning, a "
    "distinct quantity this study does not separately measure. Table 5.4 reports mean drift (layers 1–12) for "
    "each target alongside its zero-shot accuracy. ANLI R3 is the hardest target by a clear margin (28.6% "
    "accuracy, the lowest of all four) yet shows the *lowest* Sinkhorn drift of all four targets, lower than "
    "WANLI, the easiest target by a wide margin. Fig. 5.2 plots the same relationship: under either metric, "
    "drift magnitude and zero-shot difficulty are not monotonically related across the four targets, with ANLI "
    "R3 the clearest outlier in both panels."
)
add_table(
    "Table 5.4: Mean layer-wise drift vs. zero-shot accuracy (N=950)",
    ["Target", "Mean MMD", "Mean Sinkhorn", "Accuracy (%)"],
    [
        ["WANLI", "0.0281", "0.4936", "60.88"],
        ["ANLI R1", "0.2095", "0.5075", "31.30"],
        ["ANLI R2", "0.2067", "0.5064", "30.10"],
        ["ANLI R3", "0.0975", ("0.4834", True), ("28.58", True)],
    ],
)
add_figure(
    f"{BASE}/paper/figures/drift_vs_difficulty.png",
    "Figure 5.2: Mean layer-wise drift (MMD, left; Sinkhorn, right) vs. zero-shot accuracy, all four targets; "
    "ANLI R3 is hardest yet shows the lowest Sinkhorn drift and lower MMD than ANLI R1/R2 (though WANLI’s MMD is "
    "lowest overall), contrary to a drift-tracks-difficulty prediction.",
)
body_para(
    "A plausible, though unverified, explanation is benchmark construction rather than metric failure: ANLI’s "
    "difficulty is adversarially engineered, with annotators tasked with fooling a live model [5], which may "
    "produce examples that are representationally unremarkable to a frozen model yet still defeat its "
    "reasoning; WANLI, by contrast, is built via dataset-cartography-guided generation matching challenging "
    "*patterns* [4], which may produce a larger surface shift without a matching rise in reasoning difficulty. "
    "This suggests drift and zero-shot difficulty are related but distinct constructs, and that "
    "adversarially-constructed benchmarks are a meaningful stress test, not a case to exclude."
)

heading2("5.5", "Parameter budget verification")
body_para(
    "Verification against the trained checkpoint confirmed that per-layer ranks are applied exactly as "
    "specified (24 of 24 modules matched), that only the intended query/value modules receive LoRA parameters "
    "(24 found, as expected), and that the LoRA-only count for a representative non-uniform allocation matches "
    "the allocator’s prediction of 294,912 exactly, once the classifier head’s 592,899 parameters are added "
    "separately (Sec. 3.4). This was reproduced on two PEFT versions (0.17.0, 0.20.0), confirming the "
    "887,811-parameter budget claim is not an artifact of one library version."
)

heading2("5.6", "Multi-seed comparative evaluation on real LoRA training")
body_para(
    "Table 5.5 reports a 3-seed (42, 123, 2024) application of each method to real LoRA training on WANLI, ANLI "
    "R1, and ANLI R2, the three targets with a complete 6-method matrix at writing time; ANLI R3 remains "
    "single-seed (Sec. 7). One configuration, Drift-MMD on ANLI R1 at seed 42, was run on two different "
    "computing environments (local Mac, Google Colab; an unplanned cross-environment check, not a repeat on "
    "identical hardware) and differed by 0.5 points (44.3% vs. 43.8%), comparable to several method-to-method "
    "differences in the table; we average the two runs into one seed-42 value, so the three-seed statistics "
    "below reflect three seeds per method, not four raw runs, and flag the swing as a reminder that the "
    "hardware/software stack, not just the seed, can introduce noise at this scale. Across all three targets, "
    "neither drift-guided strategy (Drift-MMD or Drift-Sinkhorn) consistently outperformed uniform LoRA across "
    "the tested settings, nor did either reliably beat its own inverse-drift control; this is stated narrowly "
    "because the comparison carries the α/r scaling confound disclosed in Sec. 3.4, and because the reported "
    "mean ± standard-deviation ranges in Table 5.5 are descriptive summaries of 3 seeds, not inferential "
    "confidence intervals: three seeds give more statistical power than the single-seed check this table "
    "replaces, but not enough to rule out a small real effect, and not enough to support a formal significance "
    "claim either way. Fig. 5.3 shows this graphically: Drift-MMD and Drift-Sinkhorn’s ±1-std range always "
    "overlaps the uniform baseline; the only non-overlapping ranges belong to the inverse-drift controls "
    "(Inverse-Sinkhorn above uniform on WANLI, Inverse-MMD/Sinkhorn below it on ANLI R2), with the direction "
    "inconsistent across targets rather than the uniform-vs-drift-guided separation a reliable signal would "
    "predict."
)

peft_rows = [
    ["Uniform (baseline)", "73.12 ± 0.15", "71.09 ± 0.20"],
    ["Drift-MMD", "73.14 ± 0.14", "71.09 ± 0.23"],
    ["Drift-Sinkhorn", "73.16 ± 0.18", "71.14 ± 0.24"],
    ["Random", "73.21 ± 0.20", "71.17 ± 0.33"],
    ["Inverse-MMD", "73.15 ± 0.24", "71.05 ± 0.14"],
    ["Inverse-Sinkhorn", "73.41 ± 0.10", "71.32 ± 0.10"],
    ["Uniform (baseline)", "44.20 ± 0.92", "43.76 ± 0.99"],
    ["Drift-MMD", "43.92 ± 0.37", "43.52 ± 0.38"],
    ["Drift-Sinkhorn", "44.27 ± 0.23", "43.88 ± 0.22"],
    ["Random", "43.93 ± 0.25", "43.59 ± 0.24"],
    ["Inverse-MMD", "44.03 ± 0.25", "43.65 ± 0.16"],
    ["Inverse-Sinkhorn", "44.17 ± 0.21", "43.80 ± 0.25"],
    ["Uniform (baseline)", "40.90 ± 0.00", "39.82 ± 0.06"],
    ["Drift-MMD", "40.97 ± 0.57", "39.92 ± 0.47"],
    ["Drift-Sinkhorn", "40.77 ± 0.50", "39.52 ± 0.65"],
    ["Random", "40.70 ± 0.92", "39.63 ± 0.81"],
    ["Inverse-MMD", "40.53 ± 0.35", "39.51 ± 0.43"],
    ["Inverse-Sinkhorn", "40.60 ± 0.26", "39.51 ± 0.21"],
]
targets_marker = [0, 6, 12]
target_names = {0: "WANLI", 6: "ANLI R1", 12: "ANLI R2"}
rows_with_target = []
for i, row in enumerate(peft_rows):
    tname = target_names.get(i, "")
    rows_with_target.append([tname, row[0], row[1], row[2]])

add_table(
    "Table 5.5: 3-seed (42, 123, 2024) LoRA comparison on WANLI, ANLI R1, and ANLI R2; mean ± std "
    "(descriptive, not inferential) across seeds, 887,811 trainable parameters per method. ANLI R3 and AdaLoRA "
    "remain outstanding (Sec. 7).",
    ["Target", "Method", "Accuracy (%)", "Macro F1 (%)"],
    rows_with_target,
)
add_figure(
    f"{BASE}/paper/figures/peft_comparison.png",
    "Figure 5.3: 3-seed LoRA accuracy (mean ± std, descriptive) by allocation method, one panel per target; the "
    "dashed line marks the uniform baseline. Drift-MMD and Drift-Sinkhorn always overlap it; where a method’s "
    "range does not, it is an inverse-drift control, and the direction differs by target (Sec. 5.6).",
)

# ============================================================
# 6 Discussion
# ============================================================
heading1("6", "Discussion")
body_para(
    "Secs. 5.3 and 5.4 together treat “measuring domain shift” as a nontrivial methodological question, not a "
    "solved step: computing the MMD–Sinkhorn correlation for ANLI R2 before fixing the pooling bug would have "
    "found a significant anti-correlation (ρ = −0.65, p < 0.05) that disappears after the fix (ρ = −0.40, "
    "p = 0.17); significance here concerns the correlation between the two metrics, not either metric’s own "
    "magnitude, and the change reflects a measurement artifact, not a real effect. One assuming drift tracks "
    "difficulty would separately be misled on ANLI R3, a result plausibly explained by its adversarial "
    "construction rather than metric fault, though unverified. Sec. 5.6 reinforces this: naive ante-hoc drift "
    "priors do not reliably beat uniform allocation across the three targets, and neither metric can be assumed "
    "to track reasoning difficulty. This motivates validating drift metrics against a measured ground truth, "
    "such as MNLI’s five annotated genres (fiction, government, slate, telephone, travel), against which MMD, "
    "Sinkhorn, CKA, and a classifier-based H-divergence [15] could be checked on equal footing before trusting "
    "any for deployment on benchmarks like ANLI/WANLI, where the true shift magnitude is unknown; that "
    "validation is our next priority (Sec. 7)."
)

# ============================================================
# 7 Conclusion
# ============================================================
heading1("7", "Conclusion")
body_para(
    "This paper’s contribution is comparative, not a new state-of-the-art method: across six rank-allocation "
    "strategies for LoRA, two ante-hoc drift-guided methods are measured against uniform, random, and "
    "inverse-drift baselines under a verified, parameter-budget-matched pipeline, run entirely on free-tier "
    "compute (local workstation and Google Colaboratory). The central findings are about the measurement "
    "itself: MMD and Sinkhorn profiles are highly preprocessing-sensitive, with no significant correlation "
    "surviving correction though their rank allocations still differ descriptively, and drift magnitude does "
    "not reliably track zero-shot difficulty, particularly for adversarially-constructed benchmarks. A 3-seed "
    "comparison of all six strategies on real LoRA training across WANLI, ANLI R1, and ANLI R2 shows that "
    "neither drift-guided strategy consistently outperformed uniform LoRA across the tested settings, and "
    "neither reliably beat its own inverse-drift control either; this narrow framing reflects both the limited "
    "statistical power of 3 seeds and the α/r scaling confound disclosed in Sec. 3.4, and reinforces rather than "
    "independently supports the measurement-level finding. We do *not* claim that drift-guided allocation helps "
    "or hurts fine-tuning, only that the underlying signal is unstable across metrics and preprocessing "
    "choices, does not track zero-shot difficulty, and has not been shown to beat uniform allocation under this "
    "protocol."
)
body_para(
    "For ANLI R3, only the uniform baseline has been run, at seed 42 (1 of the 18 method-by-seed combinations "
    "the other three targets have in full); the remaining five methods and two uniform seeds are outstanding. "
    "The same 3-seed, 6-method treatment would have needed more free-tier GPU time than this project’s schedule "
    "allowed, so we disclose this single point rather than hold back the comparison the other three targets "
    "support. WANLI and ANLI are stylistic, adversarially-constructed shifts within one general NLI task, not "
    "across semantically distinct domains (e.g., legal, biomedical, financial), so we call this *distribution "
    "shift* adaptation, not *domain* adaptation in the cross-topic sense. We also reiterate, as disclosed in "
    "Sec. 3.4, that the ANLI drift-estimation split overlaps with its LoRA checkpoint-selection and evaluation "
    "split, an identified limitation specific to ANLI that a follow-up study should remove before drawing any "
    "stronger conclusion from those three targets."
)
body_para(
    "We argue that establishing *which* drift metric, if any, can be trusted, ideally via the genre-level "
    "protocol in Sec. 6, should precede any claim that drift-guided allocation helps adaptation, including any "
    "comparison against the in-training paradigm (AdaLoRA and successors), scoped outside this paper’s own "
    "comparison: we have worked out the parameter-budget accounting such a comparison needs (Sec. 3.5), but the "
    "full 4-target, 3-seed AdaLoRA comparison and a causal test of single-layer rank capacity remain future "
    "work."
)

# ============================================================
# Conflict of Interest
# ============================================================
heading_star("Conflict of Interest")
body_para("The authors declare no conflicts of interest.")

# ============================================================
# Declaration of AI Use in Manuscript Preparation
# ============================================================
heading_star("Declaration of AI Use in Manuscript Preparation")
body_para(
    "The authors used Anthropic Claude and other large language models for research support, and Anthropic "
    "Claude Code to assist with coding and building the project. OpenAI ChatGPT assisted with adapting the "
    "manuscript to the IJSSIC LaTeX template and reviewing the draft for submission readiness."
)

# ============================================================
# References
# ============================================================
heading_star("References")
references = [
    "E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen, “Lora: Low-rank "
    "adaptation of large language models,” in International Conference on Learning Representations (ICLR), 2022.",
    "Q. Zhang, M. Chen, A. Bukharin, N. Karampatziakis, P. He, Y. Cheng, W. Chen, and T. Zhao, “Adalora: "
    "Adaptive budget allocation for parameter-efficient fine-tuning,” in International Conference on Learning "
    "Representations (ICLR), 2023.",
    "A. Williams, N. Nangia, and S. Bowman, “A broad-coverage challenge corpus for sentence understanding "
    "through inference,” in Proceedings of the 2018 Conference of the North American Chapter of the Association "
    "for Computational Linguistics: Human Language Technologies, Volume 1 (Long Papers). Association for "
    "Computational Linguistics, 2018, pp. 1112–1122.",
    "A. Liu, S. Swayamdipta, N. A. Smith, and Y. Choi, “Wanli: Worker and ai collaboration for natural "
    "language inference dataset creation,” in Findings of the Association for Computational Linguistics: "
    "EMNLP 2022, 2022, pp. 6826–6847.",
    "Y. Nie, A. Williams, E. Dinan, M. Bansal, J. Weston, and D. Kiela, “Adversarial nli: A new benchmark for "
    "natural language understanding,” in Proceedings of the 58th Annual Meeting of the Association for "
    "Computational Linguistics. Association for Computational Linguistics, 2020, pp. 4885–4901.",
    "J. Gu, J. Yuan, J. Cai, X. Zhou, and L. Fan, “La-lora: Parameter-efficient fine-tuning with layer-wise "
    "adaptive low-rank adaptation,” Neural Networks, vol. 194, p. 108095, 2026.",
    "A. Tripathi, S. D. Singh, P. Sahoo, and S. Saha, “Laara: Layer-aware adaptive rank allocation for "
    "parameter-efficient fine-tuning,” arXiv preprint arXiv:2607.19391, 2026.",
    "H. Chang, Z. Ma, M. Ma, Z. Qi, A. Sabot, H. Jiang, and H. T. Kung, “Elalora: Elastic & learnable low-rank "
    "adaptation for efficient model fine-tuning,” arXiv preprint arXiv:2504.00254, 2025.",
    "Z. Duan, Y. Wang, J. Fu, Z. Yue, B. Chen, and Z. Xu, “Bara: Bayesian adaptive rank allocation for "
    "parameter-efficient fine-tuning,” arXiv preprint arXiv:2606.29184, 2026.",
    "C. Zhang, K. Wang, and Y. Gu, “Beyond low-rank tuning: Model prior-guided rank allocation for effective "
    "transfer in low-data and large-gap regimes,” in Proceedings of the IEEE/CVF International Conference on "
    "Computer Vision (ICCV), 2025.",
    "J. Shen, Y. Qu, W. Zhang, and Y. Yu, “Wasserstein distance guided representation learning for domain "
    "adaptation,” in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 32, 2018.",
    "J. Su, “Wasserstein distance guided cross-domain learning,” arXiv preprint arXiv:1910.07676, 2019, "
    "master’s thesis, submitted to arXiv.",
    "W. Wang, H. Li, Z. Ding, and Z. Wang, “Rethink maximum mean discrepancy for domain adaptation,” arXiv "
    "preprint arXiv:2007.00689, 2020.",
    "S. Kornblith, M. Norouzi, H. Lee, and G. Hinton, “Similarity of neural network representations revisited,"
    "” in Proceedings of the 36th International Conference on Machine Learning (ICML), vol. 97, 2019, "
    "pp. 3519–3529.",
    "S. Ben-David, J. Blitzer, K. Crammer, A. Kulesza, F. Pereira, and J. W. Vaughan, “A theory of learning "
    "from different domains,” Machine Learning, vol. 79, no. 1-2, pp. 151–175, 2010.",
]
for i, ref in enumerate(references, start=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.left_indent = Inches(0.3)
    p.paragraph_format.first_line_indent = Inches(-0.3)
    add_runs(p, [(f"[{i}]  ", False, False)] + parse_inline(ref))
    for run in p.runs:
        run.font.size = Pt(10)
        run.font.name = FONT

doc.save(OUT)
print("saved:", OUT)
