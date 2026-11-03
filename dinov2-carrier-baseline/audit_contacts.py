"""Read-only, deterministic contact sheets for dataset review (no model inference)."""

from __future__ import annotations

import csv
import hashlib
import html
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps


CELL_WIDTH = 320
IMAGE_HEIGHT = 280
CAPTION_HEIGHT = 114
HEADER_HEIGHT = 74
MAX_CELLS_PER_PAGE = 60
COLORS = {"approved": "#147544", "excluded": "#a52b32", "review_required": "#986400"}


def _font(size: int) -> tuple[Any, bool]:
    """Use a CJK font on Linux/macOS; HTML/CSV retain full names on fallback."""
    cjk_candidates = (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    )
    for candidate in cjk_candidates:
        try:
            return ImageFont.truetype(candidate, size=size), True
        except OSError:
            pass
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size), False
    except OSError:
        return ImageFont.load_default(size=size), False


def _rgb(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image)
    if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: Any, width: int, max_lines: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for char in text:
        if current and draw.textlength(current + char, font=font) > width:
            lines.append(current)
            current = char
            if len(lines) == max_lines:
                lines[-1] = lines[-1][:-2] + "…"
                return lines
        else:
            current += char
    if current:
        lines.append(current)
    return lines or [""]


def _filename(label: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", label).strip(".")
    if not safe or safe != label:
        safe = (safe[:64] or "id") + "_" + hashlib.sha256(label.encode()).hexdigest()[:10]
    return safe


def generate_contact_sheets(
    rows: list[dict[str, Any]], data_root: Path, output_dir: Path
) -> dict[str, str]:
    """Render every inventory entry, including failures, and an offline HTML index.

    The return value maps each source label to its first sheet relative to output_dir.
    Extra pages (only for IDs above 60 entries) are all linked in index.html.
    contact_index.csv maps every cell to its full original relative path and hash.
    No images are excluded or approved by this visualization function.
    """
    root = Path(data_root).resolve(strict=True)
    output = Path(output_dir).resolve()
    if output == root or root in output.parents or output in root.parents:
        raise ValueError("Contact output and data root must not overlap")
    try:
        import pillow_heif
    except ImportError:
        pass
    else:
        pillow_heif.register_heif_opener()
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["source_label"])].append(row)
    sheets = output / "contact_sheets"
    sheets.mkdir(parents=True, exist_ok=False)
    font, unicode_font = _font(15)
    title_font, _ = _font(22)
    mapping: dict[str, str] = {}
    cells: list[dict[str, Any]] = []
    sections: list[str] = []
    for label, entries in sorted(groups.items()):
        entries = sorted(entries, key=lambda r: str(r["relative_path"]))
        pages: list[str] = []
        table_rows: list[str] = []
        for start in range(0, len(entries), MAX_CELLS_PER_PAGE):
            page = entries[start : start + MAX_CELLS_PER_PAGE]
            page_number = start // MAX_CELLS_PER_PAGE + 1
            columns = min(4, max(1, math.ceil(math.sqrt(len(page)))))
            grid_rows = math.ceil(len(page) / columns)
            sheet = Image.new(
                "RGB", (columns * CELL_WIDTH, HEADER_HEIGHT + grid_rows * (IMAGE_HEIGHT + CAPTION_HEIGHT)), "white"
            )
            draw = ImageDraw.Draw(sheet)
            draw.text((12, 6), f"{label} | {len(entries)} files | page {page_number}", font=title_font, fill="black")
            draw.text((12, 39), "Decode OK does not verify physical identity.", font=font, fill="#555555")
            suffix = "" if len(entries) <= MAX_CELLS_PER_PAGE else f"_{page_number:03d}"
            relative_sheet = f"contact_sheets/{_filename(label)}{suffix}.png"
            pages.append(relative_sheet)
            mapping.setdefault(label, relative_sheet)
            for local_index, row in enumerate(page):
                index = start + local_index + 1
                x = (local_index % columns) * CELL_WIDTH
                y = HEADER_HEIGHT + (local_index // columns) * (IMAGE_HEIGHT + CAPTION_HEIGHT)
                decision = str(row.get("decision", "review_required"))
                color = COLORS.get(decision, "#555555")
                draw.rectangle((x + 3, y + 3, x + CELL_WIDTH - 4, y + IMAGE_HEIGHT - 2), fill="#eeeeee")
                render_error = ""
                try:
                    relative = Path(str(row["relative_path"]))
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ValueError("Unsafe relative path")
                    source = root / relative
                    resolved = source.resolve(strict=True)
                    if root not in resolved.parents or source.is_symlink():
                        raise ValueError("Unsafe source path")
                    if row.get("decode_status") not in {"ok", "normal", "decoded", "success"}:
                        raise ValueError(str(row.get("decode_status", "unverified")))
                    with Image.open(source) as image:
                        image.seek(0)
                        rgb = _rgb(image)
                        rgb.load()
                    rgb.thumbnail((CELL_WIDTH - 16, IMAGE_HEIGHT - 16), Image.Resampling.LANCZOS)
                    sheet.paste(rgb, (x + (CELL_WIDTH - rgb.width) // 2, y + (IMAGE_HEIGHT - rgb.height) // 2))
                    rgb.close()
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    render_error = f"{type(exc).__name__}: {exc}"
                    draw.text((x + 14, y + 90), "IMAGE UNAVAILABLE", font=font, fill="#a52b32")
                    for line_number, line in enumerate(_wrap(draw, render_error, font, CELL_WIDTH - 28, 3)):
                        draw.text((x + 14, y + 118 + 20 * line_number), line, font=font, fill="#555555")
                caption_y = y + IMAGE_HEIGHT + 4
                draw.text((x + 9, caption_y), f"#{index:03d} {row.get('session', '')} | {decision}", font=font, fill=color)
                draw.text((x + 9, caption_y + 22), f"decode={row.get('decode_status', 'unverified')}", font=font, fill="#333333")
                name = Path(str(row["relative_path"])).name
                display_name = name if unicode_font or name.isascii() else "[Full Unicode filename: HTML / CSV]"
                for line_number, line in enumerate(_wrap(draw, display_name, font, CELL_WIDTH - 18, 3)):
                    draw.text((x + 9, caption_y + 44 + line_number * 20), line, font=font, fill="#333333")
                draw.rectangle((x + 1, y + 1, x + CELL_WIDTH - 2, y + IMAGE_HEIGHT + CAPTION_HEIGHT - 2), outline=color, width=2)
                cells.append({
                    "source_label": label, "image_index": index, "sheet_path": relative_sheet,
                    "relative_path": row["relative_path"], "session": row.get("session", ""),
                    "decode_status": row.get("decode_status", ""), "decision": decision,
                    "sha256": row.get("sha256", ""), "render_error": render_error,
                })
                table_rows.append("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in (
                    index, row.get("session", ""), row["relative_path"], decision,
                    row.get("reason", ""), render_error,
                )) + "</tr>")
            sheet.save(output / relative_sheet, format="PNG", compress_level=6)
            sheet.close()
        images_html = "".join(
            f'<a href="{html.escape(path, quote=True)}"><img loading="lazy" src="{html.escape(path, quote=True)}" alt="{html.escape(label, quote=True)}" /></a>'
            for path in pages
        )
        sections.append(
            f'<section id="{html.escape(_filename(label), quote=True)}"><h2>{html.escape(label)} — {len(entries)} files</h2>'
            + images_html + "<table><thead><tr><th>#</th><th>Session</th><th>Original relative path</th><th>Decision</th><th>Review reason</th><th>Render error</th></tr></thead><tbody>"
            + "".join(table_rows) + "</tbody></table></section>"
        )
    with (output / "contact_index.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["source_label", "image_index", "sheet_path", "relative_path", "session", "decode_status", "decision", "sha256", "render_error"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(cells)
    navigation = " ".join(f'<a href="#{html.escape(_filename(label), quote=True)}">{html.escape(label)}</a>' for label in sorted(groups))
    document = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Carrier dataset review</title>'
        '<style>body{font:16px system-ui,sans-serif;margin:24px}img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #ccc;padding:6px;text-align:left;overflow-wrap:anywhere}section{margin-top:38px}nav a{display:inline-block;padding:4px}</style>'
        '<h1>Carrier dataset review contact sheets</h1><p>Listing/source labels are provisional. Visual similarity and successful decoding do not verify the same physical suitcase. Review decisions belong in the audit CSV.</p>'
        f'<p>{len(rows)} inventory entries in {len(groups)} source labels. Every entry has a numbered cell, including decode failures.</p><nav>{navigation}</nav>'
        + "".join(sections) + "</html>"
    )
    (output / "index.html").write_text(document, encoding="utf-8")
    return mapping
