#!/usr/bin/env python3
"""The README's benchmark pictures: docs/assets/bench-*.svg from the rows below, light and dark, English and Korean.

    python3 docs/assets/readme-bench.py [OUT_DIR]

A phone shows the README about 360 px wide, half of the 720 drawn here: nothing is set smaller than 24 (12 on the phone).
Every number is a row of docs/numbers.md."""
import sys
from html import escape
W, PAD, C1, C2 = 720, 28, 560, 692          # the width, the margin, the right edges of the two number columns
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Apple SD Gothic Neo','Malgun Gothic','Noto Sans KR','Noto Sans',Helvetica,Arial,sans-serif"
INK = {"light": dict(bg="#ffffff", edge="#e4e0dc", ink="#1b1715", dim="#665f5a", hot="#d9541e"),
       "dark": dict(bg="#161210", edge="#3a322d", ink="#f3eeea", dim="#a89f98", hot="#f0713a")}
T = {"en": dict(write="Writes", read="Reads", unit="tok/s", fit="Fits on the card", big="Bigger than the card, with system RAM", spark="DGX Spark", mac="Mac, measured with 0.3.9 to 0.4.2"),
     "ko": dict(write="쓰기", read="읽기", unit="tok/s", fit="카드에 다 들어가는 모델", big="카드보다 큰 모델, 시스템 RAM과 함께", spark="DGX Spark", mac="Mac, 0.3.9–0.4.2에서 잰 값")}
def L(en, ko): return {"en": en, "ko": ko}
# model, what ran, generation, a 4K prompt
PICTURES = {
    "rtx5090": (L("RTX 5090", "RTX 5090"), [
        ("fit", [
            ("Qwen4-35B-A3B", L("DFlash 2 draft", "DFlash 2 드래프트"), "493", "11,760"),
            ("Nemotron Cascade 3 30B", L("no draft", "드래프트 없음"), "431", "20,713"),
            ("Muse Glimmer 1.5 30B", L("DFlash 2 draft", "DFlash 2 드래프트"), "261", "6,989")]),
        ("big", [
            ("Mistral 5 Nano 95B", L("default draft", "기본 드래프트"), "290", "7,258"),
            ("Qwen3.8-Flash-Next", L("default draft", "기본 드래프트"), "115", "1,821"),
            ("DeepSeek-V4.1-Flash", L("no draft", "드래프트 없음"), "91", "519"),
            ("Hy4.1-flash", L("our file, default draft", "직접 만든 파일, 기본 드래프트"), "64", "1,104"),
            ("NemoChonk-Flash 422B", L("default draft", "기본 드래프트"), "34", "772"),
            ("GLM-5.4 754B", L("our file, no draft", "직접 만든 파일, 드래프트 없음"), "13", "269"),
            ("Ling 3.3 Flash 560B", L("default draft", "기본 드래프트"), "59", "675")])]),
    "spark-mac": (L("DGX Spark and Mac", "DGX Spark와 Mac"), [
        ("spark", [
            ("Qwen4-35B-A3B", L("DFlash 2 draft", "DFlash 2 드래프트"), "154", "4,006"),
            ("Nemotron Cascade 3 30B", L("no draft", "드래프트 없음"), "64", "4,456"),
            ("Muse Glimmer 1.5 30B", L("DFlash 2 draft", "DFlash 2 드래프트"), "44", "550"),
            ("Hy4.1-flash", L("our file, default draft", "직접 만든 파일, 기본 드래프트"), "28", "1,266"),
            ("Mistral 5 Nano 95B", L("no draft", "드래프트 없음"), "26", "851")]),
        ("mac", [
            ("Qwen3.6-35B-A3B", L("M5 Ultra", "M5 Ultra"), "211", "5,972"),
            ("Qwen3.6-35B-A3B", L("M3 Ultra", "M3 Ultra"), "141", "3,300"),
            ("Qwen3.6-35B-A3B", L("M4 Pro", "M4 Pro"), "101", "1,077"),
            ("Qwen4-35B-A3B", L("M4 Pro, 2K prompt", "M4 Pro, 2K 프롬프트"), "51", "406"),
            ("Inkling 2 Mini", L("M4 Pro, 512-token prompt", "M4 Pro, 512토큰 프롬프트"), "40", "450"),
            ("LFM3-1.7B", L("M1 Pro", "M1 Pro"), "141", "1,138")])]),
}
def draw(name, lang, mode):
    title, groups = PICTURES[name]; c, t, o = INK[mode], T[lang], []
    def text(x, y, s, size, fill="ink", weight=400, end=False):
        o.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{c[fill]}"' + (' text-anchor="end"' if end else "") + f">{escape(s)}</text>")
    y = 62; text(PAD, y, title[lang], 38, weight=700)
    text(C1, y - 12, t["write"], 26, weight=600, end=True); text(C2, y - 12, t["read"], 26, weight=600, end=True)
    text(C1, y + 16, t["unit"], 24, "dim", end=True); text(C2, y + 16, t["unit"], 24, "dim", end=True)
    y += 40
    for key, rows in groups:
        y += 40; o.append(f'<rect x="{PAD}" y="{y - 17}" width="14" height="14" rx="3" fill="{c["hot"]}"/>'); text(PAD + 26, y - 1, t[key], 25, "dim", 600); y += 18
        for i, (model, what, w, r) in enumerate(rows):
            if i: o.append(f'<path d="M{PAD} {y}H{W - PAD}" stroke="{c["edge"]}" stroke-width="2"/>')
            text(PAD, y + 41, model, 31, weight=600); text(PAD, y + 74, what[lang], 24, "dim")
            text(C1, y + 57, w, 42, weight=700, end=True); text(C2, y + 57, r, 32, "dim", 500, end=True); y += 94
    H = y + 14
    alt = f"{title[lang]}. " + "; ".join(f"{m} ({w[lang]}): {t['write']} {a}, {t['read']} {b} tok/s" for _, rows in groups for m, w, a, b in rows)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{escape(alt, True)}" font-family="{FONT}" style="font-variant-numeric:tabular-nums">'
            f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="20" fill="{c["bg"]}" stroke="{c["edge"]}" stroke-width="2"/>' + "".join(o) + "</svg>\n")
if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "docs/assets"
    for name in PICTURES:
        for lang in T:
            for mode in INK:
                open(f"{out}/bench-{name}{'' if lang == 'en' else '-ko'}{'' if mode == 'light' else '-dark'}.svg", "w").write(draw(name, lang, mode))
