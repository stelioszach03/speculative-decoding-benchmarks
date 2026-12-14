"""Plot nonoverlapping prompt means from the public performance records."""
import argparse
from collections import defaultdict
from pathlib import Path

from crosscheck_followup import transformers, vllm

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/paired-decoding-v2"


def render():
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 458" role="img">',
           '<title>Mean wall time for each prompt</title>',
           '<desc>One dot per prompt, averaged over four repeats. Transformers assistance takes longer for all twelve prompts. EAGLE-3 takes less time for all twenty-four.</desc>',
           '<rect width="1000" height="458" fill="#f7f9fc" rx="9"/>',
           '<g font-family="system-ui,sans-serif" fill="#152a42">']

    def text(x, y, s, size=16, weight=400, align="start", color="#152a42"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-weight="{weight}" fill="{color}">{s}</text>')

    text(32, 40, "Generation time by prompt", 25, 700)
    text(32, 69, "Each row is one prompt averaged over four repeats. Shorter time is better.", 16)
    for j, (loader, folder, label, color) in enumerate([
        (transformers, "transformers", "Transformers  /  64 tokens", "#a13a23"),
        (vllm, "vllm", "vLLM with EAGLE-3  /  128 tokens", "#006b67")
    ]):
        x0 = 34 + j * 495
        text(x0, 111, label, 19, 650)
        groups = defaultdict(list)
        for _, _, pid, a, b in loader(RUN / folder):
            key = "elapsed_ns" if j else "wall_ns"
            groups[pid].append((a[key], b[key]))
        means = sorted(((sum(a for a, b in rows)/4e9, sum(b for a, b in rows)/4e9)
                        for rows in groups.values()), key=lambda pair: pair[1])
        for tick in range(6):
            x = x0 + 85*tick
            svg.append(f'<path d="M{x} 134V366" stroke="#d1dce6"/>')
            text(x, 391, f"{tick} s", 14, 450, "middle", "#475d72")
        for i, (a, b) in enumerate(means):
            y = 138 + i*224/(len(means)-1)
            left, right = x0+a*85, x0+b*85
            if not 0 < min(a,b) <= max(a,b) <= 5:
                raise ValueError("Unexpected latency outside the displayed scale")
            svg.extend([
                f'<path d="M{left:.2f} {y:.2f}H{right:.2f}" stroke="{color}" stroke-opacity=".50" stroke-width="2"/>',
                f'<circle cx="{left:.2f}" cy="{y:.2f}" r="3.5" fill="white" stroke="#344e69" stroke-width="1.7"/>',
                f'<circle cx="{right:.2f}" cy="{y:.2f}" r="3.9" fill="{color}"/>'])
    for x, color, label in ((36,"white","Target only"), (259,"#a13a23","External draft"), (568,"#006b67","EAGLE-3")):
        stroke = "#344e69" if color == 'white' else color
        svg.append(f'<circle cx="{x}" cy="426" r="5" fill="{color}" stroke="{stroke}" stroke-width="2"/>')
        text(x+14,432,label,16,600)
    svg.append("</g></svg>")
    return "\n".join(svg)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = RUN/"paired-latency.svg"
    if args.check:
        if out.read_text() != render():
            raise ValueError("Rebuild paired-latency.svg")
    else:
        out.write_text(render())
