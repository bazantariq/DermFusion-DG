#!/usr/bin/env python3
"""
Build the final thesis v3 — matches original formatting exactly:
- BodyText style with line spacing 312, indent 461/583, justified
- Proper inline image XML with effectExtent, cNvGraphicFramePr, cstate
- Times New Roman throughout tables
- Proper heading styles
"""

import zipfile, shutil, os, csv, re
from lxml import etree
from PIL import Image

# ── Namespaces ──
W   = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
R   = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
WP  = 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'
A   = 'http://schemas.openxmlformats.org/drawingml/2006/main'
PIC = 'http://schemas.openxmlformats.org/drawingml/2006/picture'
RT  = 'http://schemas.openxmlformats.org/package/2006/relationships'
CT  = 'http://schemas.openxmlformats.org/package/2006/content-types'
XML = 'http://www.w3.org/XML/1998/namespace'

TABLE_WIDTH_DXA = 8306
IMG_TYPE = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/image'

# ── Formatting constants matching original thesis ──
BODY_LINE_SPACING = '312'       # 1.3x line spacing
BODY_LINE_RULE    = 'auto'
BODY_BEFORE       = '220'       # ~11pt space before
BODY_IND_LEFT     = '461'
BODY_IND_RIGHT    = '583'
BODY_FONT         = 'Times New Roman'
BODY_FONT_SZ      = '24'       # 12pt
TABLE_FONT_SZ     = '20'       # 10pt for table content
TABLE_HDR_FONT_SZ = '20'       # 10pt for table headers

# ═══════════════════════════════════════════════════
# ELEMENT BUILDERS
# ═══════════════════════════════════════════════════

def body_paragraph(text, bold=False, italic=False, first_para=False):
    """Create a BodyText paragraph matching original thesis formatting."""
    p = etree.Element(f'{{{W}}}p')
    pPr = etree.SubElement(p, f'{{{W}}}pPr')
    pStyle = etree.SubElement(pPr, f'{{{W}}}pStyle')
    pStyle.set(f'{{{W}}}val', 'BodyText')

    sp = etree.SubElement(pPr, f'{{{W}}}spacing')
    sp.set(f'{{{W}}}line', BODY_LINE_SPACING)
    sp.set(f'{{{W}}}lineRule', BODY_LINE_RULE)
    sp.set(f'{{{W}}}before', BODY_BEFORE)

    ind = etree.SubElement(pPr, f'{{{W}}}ind')
    ind.set(f'{{{W}}}left', BODY_IND_LEFT)
    ind.set(f'{{{W}}}right', BODY_IND_RIGHT)

    jc = etree.SubElement(pPr, f'{{{W}}}jc')
    jc.set(f'{{{W}}}val', 'both')

    if text.strip():
        r = etree.SubElement(p, f'{{{W}}}r')
        rPr = etree.SubElement(r, f'{{{W}}}rPr')
        if bold:
            etree.SubElement(rPr, f'{{{W}}}b')
            etree.SubElement(rPr, f'{{{W}}}bCs')
        if italic:
            etree.SubElement(rPr, f'{{{W}}}i')
            etree.SubElement(rPr, f'{{{W}}}iCs')
        t = etree.SubElement(r, f'{{{W}}}t')
        t.set(f'{{{XML}}}space', 'preserve')
        t.text = text

    return p


def rich_body_paragraph(parts):
    """Create a BodyText paragraph with mixed bold/normal runs.
    parts = [(text, bold, italic), ...]
    """
    p = etree.Element(f'{{{W}}}p')
    pPr = etree.SubElement(p, f'{{{W}}}pPr')
    pStyle = etree.SubElement(pPr, f'{{{W}}}pStyle')
    pStyle.set(f'{{{W}}}val', 'BodyText')

    sp = etree.SubElement(pPr, f'{{{W}}}spacing')
    sp.set(f'{{{W}}}line', BODY_LINE_SPACING)
    sp.set(f'{{{W}}}lineRule', BODY_LINE_RULE)
    sp.set(f'{{{W}}}before', BODY_BEFORE)

    ind = etree.SubElement(pPr, f'{{{W}}}ind')
    ind.set(f'{{{W}}}left', BODY_IND_LEFT)
    ind.set(f'{{{W}}}right', BODY_IND_RIGHT)

    jc = etree.SubElement(pPr, f'{{{W}}}jc')
    jc.set(f'{{{W}}}val', 'both')

    for text, bold, italic in parts:
        if not text:
            continue
        r = etree.SubElement(p, f'{{{W}}}r')
        rPr = etree.SubElement(r, f'{{{W}}}rPr')
        if bold:
            etree.SubElement(rPr, f'{{{W}}}b')
            etree.SubElement(rPr, f'{{{W}}}bCs')
        if italic:
            etree.SubElement(rPr, f'{{{W}}}i')
            etree.SubElement(rPr, f'{{{W}}}iCs')
        t = etree.SubElement(r, f'{{{W}}}t')
        t.set(f'{{{XML}}}space', 'preserve')
        t.text = text

    return p


def heading_paragraph(text, level):
    """Create Heading1/2/3 matching original thesis."""
    style_map = {1: 'Heading1', 2: 'Heading2', 3: 'Heading3'}
    p = etree.Element(f'{{{W}}}p')
    pPr = etree.SubElement(p, f'{{{W}}}pPr')
    pStyle = etree.SubElement(pPr, f'{{{W}}}pStyle')
    pStyle.set(f'{{{W}}}val', style_map[level])

    if text.strip():
        r = etree.SubElement(p, f'{{{W}}}r')
        rPr = etree.SubElement(r, f'{{{W}}}rPr')
        t = etree.SubElement(r, f'{{{W}}}t')
        t.set(f'{{{XML}}}space', 'preserve')
        t.text = text

    return p


def empty_paragraph():
    """Empty BodyText paragraph for spacing."""
    p = etree.Element(f'{{{W}}}p')
    pPr = etree.SubElement(p, f'{{{W}}}pPr')
    pStyle = etree.SubElement(pPr, f'{{{W}}}pStyle')
    pStyle.set(f'{{{W}}}val', 'BodyText')
    sp = etree.SubElement(pPr, f'{{{W}}}spacing')
    sp.set(f'{{{W}}}before', '120')
    return p


def centered_paragraph(text, bold=False, italic=False, font_sz=BODY_FONT_SZ):
    """Centered paragraph for figure captions and table titles."""
    p = etree.Element(f'{{{W}}}p')
    pPr = etree.SubElement(p, f'{{{W}}}pPr')
    pStyle = etree.SubElement(pPr, f'{{{W}}}pStyle')
    pStyle.set(f'{{{W}}}val', 'BodyText')
    sp = etree.SubElement(pPr, f'{{{W}}}spacing')
    sp.set(f'{{{W}}}before', '120')
    sp.set(f'{{{W}}}after', '120')
    jc = etree.SubElement(pPr, f'{{{W}}}jc')
    jc.set(f'{{{W}}}val', 'center')

    if text.strip():
        r = etree.SubElement(p, f'{{{W}}}r')
        rPr = etree.SubElement(r, f'{{{W}}}rPr')
        if bold:
            etree.SubElement(rPr, f'{{{W}}}b')
            etree.SubElement(rPr, f'{{{W}}}bCs')
        if italic:
            etree.SubElement(rPr, f'{{{W}}}i')
            etree.SubElement(rPr, f'{{{W}}}iCs')
        sz = etree.SubElement(rPr, f'{{{W}}}sz')
        sz.set(f'{{{W}}}val', font_sz)
        szCs = etree.SubElement(rPr, f'{{{W}}}szCs')
        szCs.set(f'{{{W}}}val', font_sz)
        t = etree.SubElement(r, f'{{{W}}}t')
        t.set(f'{{{XML}}}space', 'preserve')
        t.text = text

    return p


def rich_centered_paragraph(parts, font_sz=BODY_FONT_SZ):
    """Centered paragraph with mixed runs for captions like 'Figure 4.1: description'."""
    p = etree.Element(f'{{{W}}}p')
    pPr = etree.SubElement(p, f'{{{W}}}pPr')
    pStyle = etree.SubElement(pPr, f'{{{W}}}pStyle')
    pStyle.set(f'{{{W}}}val', 'BodyText')
    sp = etree.SubElement(pPr, f'{{{W}}}spacing')
    sp.set(f'{{{W}}}before', '120')
    sp.set(f'{{{W}}}after', '240')
    jc = etree.SubElement(pPr, f'{{{W}}}jc')
    jc.set(f'{{{W}}}val', 'center')

    for text, bold, italic in parts:
        if not text:
            continue
        r = etree.SubElement(p, f'{{{W}}}r')
        rPr = etree.SubElement(r, f'{{{W}}}rPr')
        if bold:
            etree.SubElement(rPr, f'{{{W}}}b')
            etree.SubElement(rPr, f'{{{W}}}bCs')
        if italic:
            etree.SubElement(rPr, f'{{{W}}}i')
            etree.SubElement(rPr, f'{{{W}}}iCs')
        sz = etree.SubElement(rPr, f'{{{W}}}sz')
        sz.set(f'{{{W}}}val', font_sz)
        szCs = etree.SubElement(rPr, f'{{{W}}}szCs')
        szCs.set(f'{{{W}}}val', font_sz)
        t = etree.SubElement(r, f'{{{W}}}t')
        t.set(f'{{{XML}}}space', 'preserve')
        t.text = text

    return p


def parse_bold_text(text):
    """Parse markdown-style **bold** into parts list."""
    parts = []
    segments = re.split(r'(\*\*[^*]+\*\*)', text)
    for seg in segments:
        if seg.startswith('**') and seg.endswith('**'):
            parts.append((seg[2:-2], True, False))
        else:
            parts.append((seg, False, False))
    return parts


def make_image_paragraph(rId, width_emu, height_emu, img_id, name, caption):
    """Create a properly-formatted inline image paragraph matching original thesis.
    Returns list of elements: [image_para, caption_para]
    """
    elements = []

    # Image paragraph - centered, matching original structure
    p_img = etree.Element(f'{{{W}}}p')
    pPr = etree.SubElement(p_img, f'{{{W}}}pPr')
    sp = etree.SubElement(pPr, f'{{{W}}}spacing')
    sp.set(f'{{{W}}}line', '240')
    sp.set(f'{{{W}}}lineRule', 'auto')
    sp.set(f'{{{W}}}before', '240')
    ind = etree.SubElement(pPr, f'{{{W}}}ind')
    ind.set(f'{{{W}}}left', BODY_IND_LEFT)
    jc = etree.SubElement(pPr, f'{{{W}}}jc')
    jc.set(f'{{{W}}}val', 'center')
    rPr_p = etree.SubElement(pPr, f'{{{W}}}rPr')
    sz_p = etree.SubElement(rPr_p, f'{{{W}}}sz')
    sz_p.set(f'{{{W}}}val', '20')

    r = etree.SubElement(p_img, f'{{{W}}}r')
    rPr = etree.SubElement(r, f'{{{W}}}rPr')
    sz = etree.SubElement(rPr, f'{{{W}}}sz')
    sz.set(f'{{{W}}}val', '20')

    drawing = etree.SubElement(r, f'{{{W}}}drawing')

    inline = etree.SubElement(drawing, f'{{{WP}}}inline')
    inline.set('distT', '0')
    inline.set('distB', '0')
    inline.set('distL', '0')
    inline.set('distR', '0')

    extent = etree.SubElement(inline, f'{{{WP}}}extent')
    extent.set('cx', str(width_emu))
    extent.set('cy', str(height_emu))

    effectExtent = etree.SubElement(inline, f'{{{WP}}}effectExtent')
    effectExtent.set('l', '0')
    effectExtent.set('t', '0')
    effectExtent.set('r', '0')
    effectExtent.set('b', '0')

    docPr = etree.SubElement(inline, f'{{{WP}}}docPr')
    docPr.set('id', str(img_id))
    docPr.set('name', name)
    docPr.set('descr', f'{caption} - {caption}')

    cNvGraphicFramePr = etree.SubElement(inline, f'{{{WP}}}cNvGraphicFramePr')
    etree.SubElement(cNvGraphicFramePr, f'{{{A}}}graphicFrameLocks')

    graphic = etree.SubElement(inline, f'{{{A}}}graphic')
    graphicData = etree.SubElement(graphic, f'{{{A}}}graphicData')
    graphicData.set('uri', PIC)

    pic_el = etree.SubElement(graphicData, f'{{{PIC}}}pic')

    nvPicPr = etree.SubElement(pic_el, f'{{{PIC}}}nvPicPr')
    cNvPr = etree.SubElement(nvPicPr, f'{{{PIC}}}cNvPr')
    cNvPr.set('id', str(img_id))
    cNvPr.set('name', name)
    cNvPr.set('descr', f'{caption} - {caption}')
    etree.SubElement(nvPicPr, f'{{{PIC}}}cNvPicPr')

    blipFill = etree.SubElement(pic_el, f'{{{PIC}}}blipFill')
    blip = etree.SubElement(blipFill, f'{{{A}}}blip')
    blip.set(f'{{{R}}}embed', rId)
    blip.set('cstate', 'print')
    stretch = etree.SubElement(blipFill, f'{{{A}}}stretch')
    etree.SubElement(stretch, f'{{{A}}}fillRect')

    spPr = etree.SubElement(pic_el, f'{{{PIC}}}spPr')
    xfrm = etree.SubElement(spPr, f'{{{A}}}xfrm')
    off = etree.SubElement(xfrm, f'{{{A}}}off')
    off.set('x', '0')
    off.set('y', '0')
    ext_el = etree.SubElement(xfrm, f'{{{A}}}ext')
    ext_el.set('cx', str(width_emu))
    ext_el.set('cy', str(height_emu))

    prstGeom = etree.SubElement(spPr, f'{{{A}}}prstGeom')
    prstGeom.set('prst', 'rect')
    etree.SubElement(prstGeom, f'{{{A}}}avLst')

    elements.append(p_img)

    # Caption paragraph - centered, bold label + italic description
    cap_parts = [(f'{caption}', True, True)]
    p_cap = rich_centered_paragraph(cap_parts, font_sz='22')
    elements.append(p_cap)

    return elements


def make_table(headers, rows, col_widths=None, caption=None):
    """Create a properly formatted Word table with Times New Roman font."""
    num_cols = len(headers)

    if col_widths is None:
        col_widths = compute_col_widths(headers, rows)

    elements = []

    # Table caption above table (centered, bold)
    if caption:
        elements.append(centered_paragraph(caption, bold=True, font_sz='22'))

    tbl = etree.Element(f'{{{W}}}tbl')

    # Table properties
    tblPr = etree.SubElement(tbl, f'{{{W}}}tblPr')

    tblW = etree.SubElement(tblPr, f'{{{W}}}tblW')
    tblW.set(f'{{{W}}}w', str(sum(col_widths)))
    tblW.set(f'{{{W}}}type', 'dxa')

    jc = etree.SubElement(tblPr, f'{{{W}}}jc')
    jc.set(f'{{{W}}}val', 'center')

    tblBorders = etree.SubElement(tblPr, f'{{{W}}}tblBorders')
    for side in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV']:
        border = etree.SubElement(tblBorders, f'{{{W}}}{side}')
        border.set(f'{{{W}}}val', 'single')
        border.set(f'{{{W}}}sz', '4')
        border.set(f'{{{W}}}space', '0')
        border.set(f'{{{W}}}color', '000000')

    tblLayout = etree.SubElement(tblPr, f'{{{W}}}tblLayout')
    tblLayout.set(f'{{{W}}}type', 'fixed')

    tblLook = etree.SubElement(tblPr, f'{{{W}}}tblLook')
    tblLook.set(f'{{{W}}}val', '04A0')
    tblLook.set(f'{{{W}}}firstRow', '1')
    tblLook.set(f'{{{W}}}lastRow', '0')
    tblLook.set(f'{{{W}}}firstColumn', '1')
    tblLook.set(f'{{{W}}}lastColumn', '0')
    tblLook.set(f'{{{W}}}noHBand', '0')
    tblLook.set(f'{{{W}}}noVBand', '1')

    tblGrid = etree.SubElement(tbl, f'{{{W}}}tblGrid')
    for w in col_widths:
        gc = etree.SubElement(tblGrid, f'{{{W}}}gridCol')
        gc.set(f'{{{W}}}w', str(w))

    def make_cell(text, width, is_header=False):
        tc = etree.Element(f'{{{W}}}tc')
        tcPr = etree.SubElement(tc, f'{{{W}}}tcPr')
        tcW = etree.SubElement(tcPr, f'{{{W}}}tcW')
        tcW.set(f'{{{W}}}w', str(width))
        tcW.set(f'{{{W}}}type', 'dxa')

        if is_header:
            shd = etree.SubElement(tcPr, f'{{{W}}}shd')
            shd.set(f'{{{W}}}val', 'clear')
            shd.set(f'{{{W}}}color', 'auto')
            shd.set(f'{{{W}}}fill', 'D9E2F3')

        vAlign = etree.SubElement(tcPr, f'{{{W}}}vAlign')
        vAlign.set(f'{{{W}}}val', 'center')

        p = etree.SubElement(tc, f'{{{W}}}p')
        pPr = etree.SubElement(p, f'{{{W}}}pPr')
        pSp = etree.SubElement(pPr, f'{{{W}}}spacing')
        pSp.set(f'{{{W}}}before', '40')
        pSp.set(f'{{{W}}}after', '40')
        pSp.set(f'{{{W}}}line', '240')
        pSp.set(f'{{{W}}}lineRule', 'auto')
        pJc = etree.SubElement(pPr, f'{{{W}}}jc')
        pJc.set(f'{{{W}}}val', 'center')

        clean = str(text).replace('**', '')
        is_bold = str(text).startswith('**') or is_header

        r = etree.SubElement(p, f'{{{W}}}r')
        rPr = etree.SubElement(r, f'{{{W}}}rPr')
        rFonts = etree.SubElement(rPr, f'{{{W}}}rFonts')
        rFonts.set(f'{{{W}}}ascii', BODY_FONT)
        rFonts.set(f'{{{W}}}hAnsi', BODY_FONT)
        rFonts.set(f'{{{W}}}cs', BODY_FONT)
        if is_bold:
            etree.SubElement(rPr, f'{{{W}}}b')
            etree.SubElement(rPr, f'{{{W}}}bCs')
        fsz = TABLE_HDR_FONT_SZ if is_header else TABLE_FONT_SZ
        sz = etree.SubElement(rPr, f'{{{W}}}sz')
        sz.set(f'{{{W}}}val', fsz)
        szCs = etree.SubElement(rPr, f'{{{W}}}szCs')
        szCs.set(f'{{{W}}}val', fsz)

        t_el = etree.SubElement(r, f'{{{W}}}t')
        t_el.set(f'{{{XML}}}space', 'preserve')
        t_el.text = clean

        return tc

    # Header row
    tr = etree.SubElement(tbl, f'{{{W}}}tr')
    trPr = etree.SubElement(tr, f'{{{W}}}trPr')
    etree.SubElement(trPr, f'{{{W}}}tblHeader')
    for i, h in enumerate(headers):
        tr.append(make_cell(h.replace('**',''), col_widths[i], is_header=True))

    # Data rows
    for row_data in rows:
        tr = etree.SubElement(tbl, f'{{{W}}}tr')
        for i in range(num_cols):
            cell_text = row_data[i] if i < len(row_data) else ''
            tr.append(make_cell(cell_text, col_widths[i], is_header=False))

    elements.append(tbl)
    elements.append(empty_paragraph())

    return elements


def compute_col_widths(headers, rows, total=TABLE_WIDTH_DXA):
    """Compute column widths based on content length."""
    num_cols = len(headers)
    max_lens = []
    for i in range(num_cols):
        col_max = len(headers[i].replace('**',''))
        for row in rows:
            if i < len(row):
                col_max = max(col_max, len(str(row[i]).replace('**','')))
        max_lens.append(max(col_max, 3))

    total_chars = sum(max_lens)
    widths = [max(600, int(total * ml / total_chars)) for ml in max_lens]
    s = sum(widths)
    widths = [int(w * total / s) for w in widths]
    widths[-1] = total - sum(widths[:-1])
    return widths


def read_csv_table(csv_path):
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        headers = next(reader)
        rows = list(reader)
    return headers, rows


# ═══════════════════════════════════════════════════
# MARKDOWN TO ELEMENTS CONVERTER
# ═══════════════════════════════════════════════════

def convert_chapter_md(md_text, fig_rids, figures_dir, is_chapter4=True):
    """Convert markdown chapter text to Word XML elements with proper formatting."""
    elements = []
    lines = md_text.split('\n')
    i = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Skip empty lines (don't add excessive blank paras)
        if not stripped:
            i += 1
            continue

        # Chapter heading (# CHAPTER ...)
        if stripped.startswith('# ') and not stripped.startswith('## '):
            elements.append(heading_paragraph(stripped[2:], 1))
            i += 1
            continue

        # Section heading (## 4.1 ...)
        if stripped.startswith('## ') and not stripped.startswith('### '):
            elements.append(heading_paragraph(stripped[3:], 2))
            i += 1
            continue

        # Subsection heading (### 4.3.1 ...)
        if stripped.startswith('### '):
            elements.append(heading_paragraph(stripped[4:], 3))
            i += 1
            continue

        # Markdown table detection
        if stripped.startswith('|') and i + 1 < len(lines) and lines[i+1].strip().startswith('|---'):
            table_lines = [stripped]
            i += 1
            while i < len(lines) and lines[i].strip().startswith('|'):
                if not lines[i].strip().startswith('|---'):
                    table_lines.append(lines[i].strip())
                i += 1

            headers = [c.strip() for c in table_lines[0].split('|')[1:-1]]
            rows = []
            for tl in table_lines[1:]:
                row = [c.strip() for c in tl.split('|')[1:-1]]
                rows.append(row)

            tbl_elements = make_table(headers, rows)
            elements.extend(tbl_elements)
            continue

        # Figure reference: **Figure 4.X** ... (insert actual image)
        fig_match = re.match(r'\*\*Figure (4\.\d)\*\*\s*(.*)', stripped)
        if fig_match and is_chapter4:
            fig_id_str = fig_match.group(1)
            fig_id = float(fig_id_str)
            fig_description = fig_match.group(2)

            if fig_id in fig_rids:
                rid, img_name, fig_file, fig_cap = fig_rids[fig_id]

                img_path = os.path.join(figures_dir, fig_file)
                with Image.open(img_path) as img:
                    px_w, px_h = img.size

                # Scale to fit: max ~5.5 inches wide
                MAX_WIDTH_EMU = 5486400
                aspect = px_h / px_w
                width_emu = MAX_WIDTH_EMU
                height_emu = int(width_emu * aspect)

                img_id = 100 + int(fig_id * 10)
                img_elements = make_image_paragraph(
                    rid, width_emu, height_emu,
                    img_id, f'Figure {fig_id_str}',
                    f'Figure {fig_id_str}: {fig_cap}'
                )
                elements.extend(img_elements)

            # Also add the description text as a body paragraph
            full_text = f'Figure {fig_id_str} {fig_description}'
            parts = parse_bold_text(f'**Figure {fig_id_str}** {fig_description}')
            elements.append(rich_body_paragraph(parts))
            i += 1
            continue

        # Numbered list item (1. ... )
        if re.match(r'^\d+\.', stripped):
            parts = parse_bold_text(stripped)
            elements.append(rich_body_paragraph(parts))
            i += 1
            continue

        # Bullet point (- ...)
        if stripped.startswith('- '):
            parts = parse_bold_text(stripped)
            elements.append(rich_body_paragraph(parts))
            i += 1
            continue

        # Regular paragraph with possible bold markers
        parts = parse_bold_text(stripped)
        elements.append(rich_body_paragraph(parts))
        i += 1

    return elements


# ═══════════════════════════════════════════════════
# MAIN BUILD
# ═══════════════════════════════════════════════════

THESIS_PATH = '/mnt/user-data/uploads/5f55b04a-THESIS_IZZA.docx'
OUTPUT_PATH = '/home/claude/izza_thesis/final_thesis_v3.docx'
WORK_DIR    = '/home/claude/izza_thesis/build_v3'
FIGURES_DIR = '/home/claude/izza_thesis/kaggle/results/thesis_figures'
CH4_MD      = '/home/claude/izza_thesis/chapter4_complete.md'
CH5_MD      = '/home/claude/izza_thesis/chapter5_complete.md'

FIGURES = [
    (4.1, 'fig_4_1_p1_macro_f1.png', 'Macro F1 of all P1 models with error bars'),
    (4.2, 'fig_4_2_per_class_f1.png', 'Per-class F1 performance of DermFusion-DG'),
    (4.3, 'fig_4_3_delta_f1_heatmap.png', 'Heatmap of ΔF1 (model × class) relative to Impute Zero'),
    (4.4, 'fig_4_4_lodo_macro_f1.png', 'Leave-one-dataset-out macro F1 with and without domain generalisation'),
    (4.5, 'fig_4_5_calibration.png', 'Calibration metrics comparison across all six models'),
    (4.6, 'fig_4_6_skin_tone.png', 'Skin-tone subgroup performance (Fitzpatrick I-II vs III-IV)'),
    (4.7, 'fig_4_7_training_summary.png', 'Training summary: best epoch vs validation F1 and generalisation gap'),
]

# ── Step 1: Extract ──
print("Step 1: Extracting original thesis...")
if os.path.exists(WORK_DIR):
    shutil.rmtree(WORK_DIR)
os.makedirs(WORK_DIR)
with zipfile.ZipFile(THESIS_PATH) as z:
    z.extractall(WORK_DIR)

# ── Step 2: Merge runs ──
print("Step 2: Merging runs...")
os.system(f"python3 /root/.claude/skills/synced/20f88b70-ceba-4266-8948-ca4231ad57b2_74ceb4df-c7a2-4d4f-96dd-73bd9decf5ed/docx/scripts/merge_runs.py {WORK_DIR}/")

# ── Step 3: Parse and find boundaries ──
print("Step 3: Finding chapter boundaries...")
parser = etree.XMLParser(huge_tree=True, recover=True)
tree = etree.parse(os.path.join(WORK_DIR, 'word/document.xml'), parser)
root = tree.getroot()
body = root.find(f'{{{W}}}body')
children = list(body)

ch4_idx = ch5_idx = ref_idx = None
for i, child in enumerate(children):
    pPr = child.find(f'{{{W}}}pPr')
    if pPr is None: continue
    pStyle = pPr.find(f'{{{W}}}pStyle')
    if pStyle is None: continue
    if pStyle.get(f'{{{W}}}val') != 'Heading1': continue
    text = ''.join(t.text or '' for t in child.iter(f'{{{W}}}t')).upper()
    if 'CHAPTER 4' in text: ch4_idx = i
    elif 'CHAPTER 5' in text: ch5_idx = i
    elif text.startswith('REFERENCE'): ref_idx = i

print(f"  CH4: {ch4_idx}, CH5: {ch5_idx}, REFS: {ref_idx}")
assert all(x is not None for x in [ch4_idx, ch5_idx, ref_idx])

# ── Step 4: Prepare figure rIds ──
print("Step 4: Setting up figure relationships...")
fig_rids = {}
next_rid = 35
next_img_num = 26
for fig_num, fig_file, fig_cap in FIGURES:
    rid = f'rId{next_rid}'
    img_name = f'image{next_img_num}.png'
    fig_rids[fig_num] = (rid, img_name, fig_file, fig_cap)
    next_rid += 1
    next_img_num += 1

# ── Step 5: Build Chapter 4 ──
print("Step 5: Building Chapter 4...")
with open(CH4_MD, 'r') as f:
    ch4_md = f.read()
ch4_elements = convert_chapter_md(ch4_md, fig_rids, FIGURES_DIR, is_chapter4=True)
print(f"  Built {len(ch4_elements)} Chapter 4 elements")

# ── Step 6: Build Chapter 5 ──
print("Step 6: Building Chapter 5...")
with open(CH5_MD, 'r') as f:
    ch5_md = f.read()
ch5_elements = convert_chapter_md(ch5_md, fig_rids, FIGURES_DIR, is_chapter4=False)
print(f"  Built {len(ch5_elements)} Chapter 5 elements")

# ── Step 7: Splice ──
print("Step 7: Splicing chapters into thesis...")
before = children[:ch4_idx]
after = children[ref_idx:]

for child in list(body):
    body.remove(child)

for el in before:
    body.append(el)
for el in ch4_elements:
    body.append(el)
for el in ch5_elements:
    body.append(el)
for el in after:
    body.append(el)

print(f"  New body: {len(before)} + {len(ch4_elements)} + {len(ch5_elements)} + {len(after)} = {len(list(body))}")

# ── Step 8: Remove xml:space from root, fix pgMar ──
print("Step 8: Fixing XML attributes...")
if root.get(f'{{{XML}}}space'):
    del root.attrib[f'{{{XML}}}space']

for sectPr in body.iter(f'{{{W}}}sectPr'):
    pgMar = sectPr.find(f'{{{W}}}pgMar')
    if pgMar is not None:
        if not pgMar.get(f'{{{W}}}header'):
            pgMar.set(f'{{{W}}}header', '720')
        if not pgMar.get(f'{{{W}}}footer'):
            pgMar.set(f'{{{W}}}footer', '720')

# Fix footers
for fn in ['footer1.xml', 'footer2.xml']:
    fp = os.path.join(WORK_DIR, f'word/{fn}')
    if os.path.exists(fp):
        ftree = etree.parse(fp, parser)
        froot = ftree.getroot()
        if froot.get(f'{{{XML}}}space'):
            del froot.attrib[f'{{{XML}}}space']
        ftree.write(fp, xml_declaration=True, encoding='UTF-8', standalone=True)

# ── Step 9: Write document.xml ──
print("Step 9: Writing document.xml...")
tree.write(os.path.join(WORK_DIR, 'word/document.xml'),
           xml_declaration=True, encoding='UTF-8', standalone=True)

# ── Step 10: Copy figure images ──
print("Step 10: Copying figure images...")
media_dir = os.path.join(WORK_DIR, 'word/media')
os.makedirs(media_dir, exist_ok=True)
for fig_num, fig_file, fig_cap in FIGURES:
    rid, img_name, _, _ = fig_rids[fig_num]
    src = os.path.join(FIGURES_DIR, fig_file)
    dst = os.path.join(media_dir, img_name)
    shutil.copy2(src, dst)
    print(f"  {fig_file} -> {img_name}")

# ── Step 11: Add image relationships ──
print("Step 11: Adding image relationships...")
rels_path = os.path.join(WORK_DIR, 'word/_rels/document.xml.rels')
rels_tree = etree.parse(rels_path)
rels_root = rels_tree.getroot()

for fig_num, fig_file, fig_cap in FIGURES:
    rid, img_name, _, _ = fig_rids[fig_num]
    rel = etree.SubElement(rels_root, 'Relationship')
    rel.set('Id', rid)
    rel.set('Type', IMG_TYPE)
    rel.set('Target', f'media/{img_name}')

rels_tree.write(rels_path, xml_declaration=True, encoding='UTF-8', standalone=True)

# ── Step 12: Repackage ──
print("Step 12: Repackaging...")
if os.path.exists(OUTPUT_PATH):
    os.remove(OUTPUT_PATH)
os.system(f'cd {WORK_DIR} && zip -XrDy {OUTPUT_PATH} . >/dev/null 2>&1')

# ── Step 13: Validate ──
print("Step 13: Validating...")
validate_script = '/root/.claude/skills/synced/20f88b70-ceba-4266-8948-ca4231ad57b2_74ceb4df-c7a2-4d4f-96dd-73bd9decf5ed/docx/scripts/office/validate.py'
os.system(f'python3 {validate_script} {OUTPUT_PATH} --auto-repair 2>&1 | tail -10')

size = os.path.getsize(OUTPUT_PATH)
print(f"\n✅ Final thesis v3: {OUTPUT_PATH}")
print(f"   Size: {size/1024/1024:.1f} MB")

# Verify content
tree2 = etree.parse(os.path.join(WORK_DIR, 'word/document.xml'), parser)
body2 = tree2.getroot().find(f'{{{W}}}body')
tables = len(body2.findall(f'.//{{{W}}}tbl'))
images = len(body2.findall(f'.//{{{WP}}}inline'))
print(f"   Tables: {tables}")
print(f"   Inline images: {images} (7 new figures + {images-7} original)")
