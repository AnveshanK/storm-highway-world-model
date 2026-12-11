'''
Demo video v2: inference comparison of two frozen agents on the same unseen traffic, side by side.
Segments: (1) STORM vs STORM with GRU, light  (2) STORM vs DreamerV3, light  (3) STORM vs STORM + ensemble, dense.
Episodes are chosen from evaluation/video_clips/out_video (frames of 60 recorded episodes per agent) to illustrate the
300-episode result of each pair; the segment card shows those 300-episode numbers.

usage (from the repo root):  python evaluation/make_demo_v2.py
'''
import json
import os

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
CLIPS = os.path.join(HERE, "video_clips", "out_video")
STATS = os.path.join(HERE, "results_300")
OUT = os.path.join(HERE, "demo", "storm_highway_demo.mp4")

NAMES = {"storm": "STORM (Transformer)", "gru": "STORM with GRU", "dreamer": "DreamerV3",
         "ens": "STORM + ensemble (our ablation)"}
SHORT = {"storm": "STORM", "gru": "STORM with GRU", "dreamer": "DreamerV3", "ens": "STORM + ensemble"}
COLORS = {"storm": (37, 125, 224), "dreamer": (230, 100, 35), "gru": (0, 150, 120), "ens": (200, 135, 0)}
BG, INK, INK2 = (244, 246, 248), (20, 33, 61), (63, 74, 90)
W, H, PANEL, FPS = 1280, 720, 480, 6
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# (left, right, traffic, checkpoint step, winner, number of episodes)
# last field: recorded episode indices shown, in order
SEGMENTS = [("storm", "gru", "light", 50000, "storm", [31, 158, 95], "out_video_gru"),
            ("storm", "dreamer", "light", 50000, "storm", [23, 36, 26], "out_video"),
            ("storm", "ens", "dense", 100000, "ens", [10, 9, 7], "out_video")]


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def fit(draw, text, size, bold, max_w):
    '''largest font <= size that keeps text within max_w'''
    while size > 10:
        f = font(size, bold)
        if draw.textlength(text, font=f) <= max_w:
            return f
        size -= 1
    return font(size, bold)


def centered(draw, y, text, size, bold=False, fill=INK, max_w=W - 120):
    f = fit(draw, text, size, bold, max_w)
    draw.text(((W - draw.textlength(text, font=f)) / 2, y), text, font=f, fill=fill)


def card(lines, seconds):
    '''lines: list of (text, size, bold, color, gap_after)'''
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    total = sum(s + g for _, s, _, _, g in lines)
    y = (H - total) / 2
    for t, s, b, c, g in lines:
        centered(d, y, t, s, b, c)
        y += s + g
    return [np.array(img)] * int(FPS * seconds)


def stats(m, traffic, step):
    e = json.load(open(f"{STATS}/{m}_{traffic}_{step}.json"))
    return np.mean([x["return"] for x in e]), 100 * np.mean([x["crashed"] for x in e])


def choose(a, b, traffic, step, winner, k, CLIPS):
    '''episodes where the winner's advantage is visible: winner finishes while the other crashes first,
    then the largest return gaps'''
    sa = json.load(open(f"{CLIPS}/{a}_{traffic}_{step}.json"))
    sb = json.load(open(f"{CLIPS}/{b}_{traffic}_{step}.json"))
    win, lose = (sa, sb) if winner == a else (sb, sa)
    scored = []
    for i, (w, l) in enumerate(zip(win, lose)):
        gap = w["return"] - l["return"]
        if gap <= 0.5:
            continue
        clear = (l["crashed"] and (not w["crashed"] or w["length"] >= l["length"] + 3))
        scored.append((clear, gap, i))
    scored.sort(reverse=True)
    picked = sorted(i for _, _, i in scored[:k])
    return picked


def panel(frame, info_row, m, t, n, crashed):
    img = Image.fromarray(frame).resize((PANEL, PANEL), Image.NEAREST)
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, 0, PANEL, 46], fill=(255, 255, 255, 225))
    d.rectangle([0, 0, 8, 46], fill=COLORS[m] + (255,))
    d.text((18, 10), NAMES[m], font=fit(d, NAMES[m], 22, True, PANEL - 30), fill=INK)
    _, ret, speed = info_row
    d.rectangle([0, PANEL - 42, PANEL, PANEL], fill=(255, 255, 255, 225))
    d.text((14, PANEL - 33), f"step {min(t, n):2d}/30     {3.6*speed:4.0f} km/h     return {ret:5.1f}",
           font=font(19), fill=INK2)
    if crashed and t >= n:
        d.rectangle([0, 0, PANEL - 1, PANEL - 1], outline=(220, 38, 38), width=6)
        f = font(44, True)
        w = d.textlength("CRASHED", font=f)
        d.rectangle([(PANEL - w) / 2 - 14, PANEL / 2 - 34, (PANEL + w) / 2 + 14, PANEL / 2 + 30], fill=(220, 38, 38, 235))
        d.text(((PANEL - w) / 2, PANEL / 2 - 30), "CRASHED", font=f, fill="white")
    elif t >= n:
        d.rectangle([0, 0, PANEL - 1, PANEL - 1], outline=(22, 163, 74), width=6)
        f = font(30, True)
        w = d.textlength("FINISHED", font=f)
        d.rectangle([(PANEL - w) / 2 - 12, 60, (PANEL + w) / 2 + 12, 104], fill=(22, 163, 74, 225))
        d.text(((PANEL - w) / 2, 64), "FINISHED", font=f, fill="white")
    return np.array(img)


def clip(a, b, traffic, step, ep, idx, total, CLIPS):
    data = []
    for m in (a, b):
        z = np.load(f"{CLIPS}/{m}_{traffic}_{step}_frames.npz")
        s = json.load(open(f"{CLIPS}/{m}_{traffic}_{step}.json"))[ep]
        fr, inf = z[f"f{ep}"], z[f"i{ep}"]
        data.append((m, fr, inf, len(fr) - 1, s["crashed"]))
    T = max(d[3] for d in data) + 5
    frames = []
    for t in range(T + 1):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        centered(d, 24, f"Episode {idx} / {total}   ·   {traffic.capitalize()} traffic   ·   same unseen traffic layout for both agents",
                 24, True)
        for k, (m, fr, inf, n, crashed) in enumerate(data):
            i = min(t, n)
            img.paste(Image.fromarray(panel(fr[i], inf[i], m, t, n, crashed)), (100 + k * (PANEL + 120), 92))
        centered(d, H - 62, "Green car = the agent (frozen policy, no learning). It sees a 64x64 version of this view "
                            "and picks one of 5 driving actions.", 17, fill=INK2)
        frames.append(np.array(img))
    return frames


if __name__ == "__main__":
    frames = card([("Inference comparison of two trained agents", 46, True, INK, 26),
                   ("Frozen policies drive the same unseen highway traffic, side by side", 26, False, INK2, 18),
                   ("STORM (stochastic Transformer world model) on highway-env", 22, False, (47, 93, 138), 0)], 4)
    for si, (a, b, traffic, step, winner, eps, sub) in enumerate(SEGMENTS, 1):
        cdir = os.path.join(HERE, "video_clips", sub)
        ra, ca = stats(a, traffic, step)
        rb, cb = stats(b, traffic, step)
        frames += card([(f"{si}.  {SHORT[a]}  vs  {SHORT[b]}", 44, True, INK, 22),
                        (f"{traffic.capitalize()} traffic ({'10' if traffic == 'light' else '50'} cars)", 28, False, INK2, 30),
                        (f"300 unseen episodes:  {SHORT[a]} return {ra:.1f}, {ca:.0f}% crashes   |   "
                         f"{SHORT[b]} return {rb:.1f}, {cb:.0f}% crashes", 22, False, (47, 93, 138), 0)], 3)
        print(f"segment {si}: episodes {eps}")
        for j, ep in enumerate(eps, 1):
            frames += clip(a, b, traffic, step, ep, j, len(eps), cdir)
    imageio.mimwrite(OUT, frames, fps=FPS, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=8)
    print("wrote", OUT, f"({len(frames)/FPS:.0f} s)")
