"""Draw data-backed, GitHub-safe SVGs and embed the three sample replays."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
MINT, PAPER, FAINT, GOLD, RED = "#48f1c5", "#eff6ff", "#a4bbd1", "#ffc359", "#ff786f"
GRID = "#253e55"
BG = "#091728"


def read(name):
    return json.loads((RESULTS / name).read_text())


def label(x, y, msg, size=20, color=PAPER, bold=400, align="start"):
    return (f'<text x="{x}" y="{y}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{size}" text-anchor="{align}" font-weight="{bold}" fill="{color}">{msg}</text>')


def line(x, y, a, b, color=GRID, w=1):
    return f'<path d="M{x} {y}L{a} {b}" fill="none" stroke="{color}" stroke-width="{w}"/>'


def save(name, height, title, shapes):
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 {height}" width="1280" height="{height}">',
           f'<title>{title}</title>', f'<rect width="1280" height="{height}" fill="{BG}" rx="18"/>']
    (DOCS/name).write_text("\n".join(svg + shapes + ["</svg>"]), encoding="utf-8")


def hero(clip):
    run = clip["runs"]["drop"]
    x = lambda t: 112+1110*t/(len(clip["best"])-1)
    y = lambda b: 452-230*b/63
    shapes = [label(52, 49, "BEAMQUEUE    /    60 GHz    •    MEASUREMENT REPLAY", 18, MINT, 700),
              label(1225, 49, "S8-01    /    LINK 1", 18, FAINT, 700, "end"),
              label(50, 118, "Four vehicles. One beam sweep.", 54, PAPER, 700),
              label(52, 163, "A vehicle moves across the codebook while the receiver waits for its next report.", 24, FAINT),
              label(52, 203, "BEAM ID", 15, FAINT, 700)]
    for b in [0, 16, 32, 48, 63]:
        shapes += [label(88, y(b)+7, str(b), 18, FAINT, 400, "end"), line(111, y(b), 1223, y(b))]
    for t in range(0, len(clip["best"]), 6):
        shapes += [line(x(t), 222, x(t), 452), label(x(t), 529, str(t), 18, FAINT, 400, "middle")]
    for t, row in enumerate(clip["best"]):
        if t:
            i, j = x(t-1), x(t)
            h = y(run["held"][t-1][0])
            shapes += [line(i, y(clip["best"][t-1][0]), j, y(row[0]), MINT, 4),
                       line(i, h, j, h, GOLD, 4), line(j, h, j, y(run["held"][t][0]), GOLD, 4)]
            color = RED if run["regret"][t][0] > 3 else GRID
            shapes.append(f'<rect x="{j-12}" y="474" width="24" height="16" rx="3" fill="{color}"/>')
    shapes += [label(88, 488, "MISS", 15, FAINT, 700, "end"),
               label(664, 555, "Sample step", 18, FAINT, 400, "middle")]
    for i, (name, color) in enumerate([("Best measured beam", MINT), ("Beam held by drop + age", GOLD),
                                       ("More than 3 dB behind", RED)]):
        pos = 89+i*402
        shapes += [line(pos, 606, pos+35, 606, color, 6), label(pos+50, 613, name, 21)]
    save("tracking.svg", 655, "A measured beam track and delayed decisions for one recorded pass", shapes)


def forest(cases):
    shapes = [label(48, 52, "PAIRED COMPARISON    /    58 REPLAY GROUPS", 17, MINT, 700),
              label(48, 108, "When does the learned rule help?", 44, PAPER, 700),
              label(48, 151, "Reduction in misses versus drop + age, in percentage points. Bars show 95% bootstrap intervals.", 22, FAINT)]
    x = lambda v: 440 + v*107
    for v in range(-1, 7):
        shapes += [line(x(v), 192, x(v), 598, FAINT if v == 0 else GRID, 2 if v == 0 else 1),
                   label(x(v), 628, str(v), 18, FAINT, 400, "middle")]
    names = ["Primary", "No report loss", "Two-step delay", "Three-step delay", "30% report loss",
             "Two sweeps", "Common fade"]
    for i, (name, rec) in enumerate(zip(names, cases.values(), strict=True)):
        y, p = 220+58*i, rec["paired"]
        color = MINT if p["lo"] > 0 else GOLD
        mid, lo, hi = [x(p[k]) for k in ("improvement_pp", "lo", "hi")]
        shapes += [label(48, y+7, name, 22), line(lo,y,hi,y,color,4),
                   line(lo,y-8,lo,y+8,color,3), line(hi,y-8,hi,y+8,color,3),
                   f'<circle cx="{mid}" cy="{y}" r="8" fill="{color}"/>',
                   label(1226,y+7, f'{p["improvement_pp"]:+.2f}', 22,color,700,"end")]
    shapes.append(label(712, 675, "Positive values favour learned risk", 20, FAINT, 400, "middle"))
    save("effect.svg", 710, "Effect of learned risk versus the conventional rule", shapes)


if __name__ == "__main__":
    clips = read("demo.json")
    cases = read("summary.json")["comparisons"]
    hero(clips["S8-01"])
    forest(cases)
    template = (DOCS/"replay.template").read_text(encoding="utf-8")
    (ROOT/"BeamQueue.html").write_text(template.replace("@DATA@", json.dumps(clips, separators=(",", ":")))
                                      .replace("@CASES@", json.dumps(cases)), encoding="utf-8")
