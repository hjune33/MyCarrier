"""Render matched-cohort Proxy figures from the frozen comparison CSV."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker


MODELS = {
    "frozen": ("Frozen DINOv2", "#566679", "o", "-"),
    "head_only": ("Head-only", "#1772AE", "s", "--"),
    "lora": ("LoRA", "#A55317", "^", "-."),
    "last2": ("Last2 (11/18)", "#7746A6", "D", ":"),
    "last2_epoch4": ("Last2 Epoch 4 (12/01)", "#007E76", "P", "-"),
}
PANELS = {
    "main_1to3": (3, "주 비교 · 1–3장 등록"),
    "common_1to4": (4, "별도 공통 집합 · 1–4장 등록"),
    "sensitivity_1to5": (5, "소표본 탐색 · 1–5장 등록"),
}
METRICS = {"top1": "Top-1 Accuracy", "mAP": "mAP", "fpir": "FPIR", "fnir": "FNIR"}
COUNT_COLUMNS = ("gallery_ids", "known_queries", "unknown_queries")
COHORT_DIGESTS = ("gallery_sha256", "query_sha256")
BAR_PHOTOS = 2
FIGURE_SIZE = (40 / 3, 7.5)
INK = "#122640"
SUBTLE = "#44586F"
GRID = "#DCE5EE"
BG = "#FFFFFF"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_proxy_rows(path):
    expected = {"panel", "split", "model", "photos", *METRICS, *COUNT_COLUMNS, *COHORT_DIGESTS}
    panels = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not expected <= set(reader.fieldnames or ()):
            raise ValueError("Metric CSV lacks required plot columns")
        for row in reader:
            if row["split"] != "proxy":
                continue
            panel, model, photos = row["panel"], row["model"], int(row["photos"])
            if panel not in PANELS or model not in MODELS:
                raise ValueError(f"Unknown Proxy panel/model: {panel}/{model}")
            group = panels.setdefault(panel, {})
            key = model, photos
            if key in group:
                raise ValueError(f"Duplicate metric row: {panel}/{model}/{photos}")
            values = {field: float(row[field]) for field in METRICS}
            if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
                raise ValueError(f"Expected finite fractional metrics: {panel}/{model}/{photos}")
            group[key] = {**values, **{col: int(row[col]) for col in COUNT_COLUMNS},
                          **{col: row[col] for col in COHORT_DIGESTS}}

    if "main_1to3" not in panels or "sensitivity_1to5" not in panels:
        raise ValueError("Expected the main 1–3 and sensitivity 1–5 Proxy panels")
    for panel, group in panels.items():
        maximum = PANELS[panel][0]
        if set(group) != {(m, k) for m in MODELS for k in range(1, maximum + 1)}:
            raise ValueError(f"Incomplete model/photo grid in {panel}")
        counts = {tuple(row[c] for c in COUNT_COLUMNS) for row in group.values()}
        if len(counts) != 1 or min(next(iter(counts))) < 1:
            raise ValueError(f"Evaluation denominators vary or are empty in {panel}")
        for field in COHORT_DIGESTS:
            digests = {row[field] for row in group.values()}
            if len(digests) != 1:
                raise ValueError(f"Evaluation membership digest varies in {panel}: {field}")
            digest = next(iter(digests))
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"Expected SHA-256 membership digest in {panel}: {field}")
        _, known, unknown = next(iter(counts))
        for row in group.values():
            for field, n in (("top1", known), ("fnir", known), ("fpir", unknown)):
                if not math.isclose(row[field] * n, round(row[field] * n), abs_tol=5e-4):
                    raise ValueError(f"{field} is inconsistent with its denominator in {panel}")
    return panels


def choose_font():
    families = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic", "Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
        if name in families:
            return name
    raise RuntimeError("Korean figures require Malgun Gothic, Noto Sans CJK KR, Apple SD Gothic Neo or NanumGothic")


def denominators(group):
    row = group[next(iter(MODELS)), 1]
    return tuple(row[col] for col in COUNT_COLUMNS)


def scope_label(group):
    gallery, known, unknown = denominators(group)
    return f"12/01 신규 Proxy  ·  Gallery {gallery} ID  /  Known {known}장  /  Unknown {unknown}장"


def title(fig, heading, subtitle):
    fig.text(.07, .938, heading, color=INK, fontsize=27, weight="bold", va="top")
    fig.text(.07, .862, subtitle, color=SUBTLE, fontsize=13, va="top")


def tune_axis(ax):
    ax.set_axisbelow(True)
    ax.tick_params(which="both", length=0, pad=8, labelcolor=SUBTLE, labelsize=11)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(color=GRID, linewidth=.8)


def top1_bars(group):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    fig.subplots_adjust(left=.243, right=.91, top=.773, bottom=.205)
    labels, colors, _, _ = zip(*MODELS.values())
    scores = [100 * group[model, BAR_PHOTOS]["top1"] for model in MODELS]
    ax.barh(range(len(scores)), scores, height=.54, color=colors)
    ax.invert_yaxis()
    ax.set_yticks(range(len(labels)), labels, color=INK, fontsize=14)
    ax.set_xlim(0, 114)
    ax.set_xticks((0, 25, 50, 75, 100))
    ax.xaxis.set_major_formatter(ticker.PercentFormatter(100, decimals=0))
    tune_axis(ax)
    ax.yaxis.grid(False)
    ax.tick_params(axis="y", labelsize=14, labelcolor=INK)
    known = denominators(group)[1]
    for i, value in enumerate(scores):
        ax.text(value + 2, i, f"{value:.2f}%", color=INK, fontsize=14, weight="bold", va="center")
    title(fig, f"{BAR_PHOTOS}장 등록의 모델별 Top-1 Accuracy", scope_label(group))
    fig.text(.07, .109, f"동일한 Known Query {known}장에서 정답 ID를 1위로 검색한 비율", color=SUBTLE, fontsize=12)
    fig.text(.07, .067, "주 비교 공통 집합  ·  Mean Pooling  ·  등록 사진·Query 선택은 모델 공통", color=SUBTLE, fontsize=12)
    return fig


def count_trends(panel, group):
    maximum, heading = PANELS[panel]
    counts = list(range(1, maximum + 1))
    fig, axes = plt.subplots(2, 2, figsize=FIGURE_SIZE)
    fig.subplots_adjust(left=.095, right=.953, top=.735, bottom=.176, wspace=.19, hspace=.51)
    title(fig, heading, scope_label(group))
    handles = []
    for ax, (field, label) in zip(axes.flat, METRICS.items()):
        is_fpir = field == "fpir"
        values = [[100 * group[model, k][field] for k in counts] for model in MODELS]
        for index, ((name, color, marker, linestyle), values_for_model) in enumerate(zip(MODELS.values(), values)):
            shift = (index - (len(MODELS) - 1) / 2) * .04
            marker_positions = [k + shift for k in counts]
            line, = ax.plot(marker_positions, values_for_model, linestyle=linestyle, marker=marker, color=color,
                            markerfacecolor=BG, markeredgewidth=1.6, linewidth=1.9, markersize=6.4, label=name)
            if ax is axes[0, 0]:
                handles.append(line)
        tune_axis(ax)
        ax.xaxis.grid(False)
        ax.set_title(label, loc="left", pad=11, fontsize=15, color=INK, weight="bold")
        ax.set_xlim(.78, maximum + .22)
        ax.set_xticks(counts, [f"{n}장" for n in counts])
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(100, decimals=0))
        if is_fpir:
            peak = max(max(ys) for ys in values)
            top = min(103, max(12, 5 * math.ceil((peak + 1) / 5) + 2))
            ax.set_ylim(-.8, top)
            ax.yaxis.set_major_locator(ticker.MultipleLocator(5 if top <= 37 else 10 if top <= 67 else 20))
            ax.axhline(5, color=SUBTLE, linestyle=(0, (3, 3)), linewidth=1, zorder=1)
        else:
            ax.set_ylim(-3, 105)
            ax.set_yticks((0, 25, 50, 75, 100))
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.502, .787), ncol=len(MODELS),
               frameon=False, fontsize=11, handlelength=2.4, columnspacing=1.7)
    fig.text(.07, .104, "Gallery·Query 고정 · 장수별 점은 좌우로 배치 · FPIR 점선 5% · 임계값은 Validation에서 고정",
             color=SUBTLE, fontsize=11.2)
    if maximum == 5:
        known = denominators(group)[1]
        fig.text(.07, .061, f"Known {known}장 소표본 탐색 · 보정 Validation에는 Known Query가 없어 Unknown FPIR만 사용",
                 color=SUBTLE, fontsize=11.2)
    else:
        fig.text(.07, .061, "Proxy의 관측 FPIR은 Validation 보정 기준과 달라질 수 있음", color=SUBTLE, fontsize=11.2)
    return fig


def render(metrics, output):
    digest = sha256(metrics)
    panels = load_proxy_rows(metrics)
    family = choose_font()
    output.mkdir(parents=True, exist_ok=False)
    artifacts = []
    with plt.rc_context({"font.family": family, "figure.facecolor": BG, "axes.facecolor": BG,
                         "text.color": INK, "svg.fonttype": "none", "svg.hashsalt": "mycarrier-proxy-2026-12-07"}):
        figures = {"top1-model-comparison": top1_bars(panels["main_1to3"])}
        figures.update({f"registration-{name.replace('_', '-')}": count_trends(name, panels[name])
                        for name in PANELS if name in panels})
        for name, fig in figures.items():
            for extension in ("png", "svg"):
                target = output / f"{name}.{extension}"
                fig.savefig(target, dpi=180, metadata={"Date": None} if extension == "svg" else None)
                artifacts.append({"file": target.name, "sha256": sha256(target), "bytes": target.stat().st_size})
            plt.close(fig)
    if sha256(metrics) != digest:
        raise ValueError("Metric CSV changed while rendering")
    manifest = {"schema": "model-family-proxy-figures-v1", "input": {"file": metrics.name, "sha256": digest},
                "split": "proxy", "model_order": list(MODELS),
                "cohorts": {name: dict(zip(COUNT_COLUMNS, denominators(group))) for name, group in panels.items()},
                "top1_bar": {"panel": "main_1to3", "photos": BAR_PHOTOS}, "font": family, "plots": artifacts}
    (output / "figure-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = render(args.metrics, args.output)
    print(json.dumps({"figure_files": len(receipt["plots"]), "output": str(args.output)}))


if __name__ == "__main__":
    main()
