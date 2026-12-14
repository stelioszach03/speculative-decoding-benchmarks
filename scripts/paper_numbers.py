"""Recompute both complete studies and emit LaTeX. No inference or network."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crosscheck_followup import summarize

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts" / "paired-decoding-v2"
OUT = ROOT / "paper" / "generated"


def emit(path, value, check):
    if check:
        if path.read_bytes() != value.encode("utf-8"):
            raise ValueError(f"Rebuild {path.name} from the committed evidence.")
    else:
        path.write_bytes(value.encode("utf-8"))


def chart(items):
    lines = [r"\begin{center}\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\small]"]
    for j,(key, label) in enumerate([("H","Transformers / 64 tokens"),("E","vLLM / 128 tokens")]):
        d = items[key]["overall"]
        for i,mode in enumerate(["baseline","candidate"]):
            t = d[mode+"_mean_s"]
            y = 2.55 - j*1.36 - i*.5
            color = "slate" if not i else ("rust" if d["ratio"]<1 else "sea")
            if not i:
                lines.append(fr"\node[anchor=west,text=ink,font=\sffamily\bfseries\small] at (0,{y-.25:.3f}) {{{label}}};")
            arm = "A" if not i else "B"
            lines.append(fr"\node[text={color}] at (4.55,{y:.2f}) {{{arm}}};")
            lines.append(fr"\fill[{color}] (5,{y-.14:.2f}) rectangle ({5+2*t:.4f},{y+.14:.2f});")
            lines.append(fr"\node[anchor=west,text=ink] at ({5.04+2*t:.4f},{y:.2f}) {{{t:.3f}}};")
        lines.append(fr"\node[text={color},font=\sffamily\bfseries] at (14.25,{2.30-j*1.36:.3f}) {{{d['ratio']:.3f}$\times$}};")
    lines += [r"\draw[grid] (5,.22)--(5,2.86);",
              r"\node[anchor=west,text=slate] at (0,3.17) {A: target-only \quad B: speculative};",
              r"\node[text=slate] at (14.25,3.17) {A/B};", r"\end{tikzpicture}\end{center}"]
    return "\n".join(lines)+"\n"


def table(header, align, rows):
    return "\n".join([r"\begin{center}\small",r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"+align+r"@{}}",
                      r"\toprule"," & ".join(header)+r"\\",r"\midrule",
                      *[" & ".join(row)+r"\\" for row in rows],r"\bottomrule",r"\end{tabular*}\end{center}"])+"\n"


def generate(check):
    if not check:
        OUT.mkdir(exist_ok=True)
    tex, timing, repeats = [], [], []
    results={}
    names = {"H":"Transformers","E":"vLLM"}
    for key,stack in (("H","transformers"),("E","vllm")):
        report = summarize(RUN/stack,stack)
        results[key]=report
        s=report["overall"]
        if (key=="H" and s["ratio"]>=1) or (key=="E" and s["ratio"]<=1):
            raise ValueError("Revise the direction of the manuscript findings")
        for var,value in dict(change=f"{abs(s['latency_reduction_pct']):.1f}",match=s["token_matches"],
                              base=f"{s['baseline_mean_s']:.3f}",spec=f"{s['candidate_mean_s']:.3f}",
                              ratio=f"{s['ratio']:.3f}").items():
            tex.append(r"\newcommand{\%s%s}{%s}" % (key,var,value))
        for mode,arm in (("baseline","A"),("candidate","B")):
            timing.append([names[key]+" "+arm,str(s["pairs"])]+[f"{s[mode+'_'+m]:.3f}" for m in
                ("mean_s","median_s","p95_s")]+[f"{s[mode+'_tps']:.2f}"])
        band=report["resampling"]
        repeats.append([names[key]]+[f"{r['ratio']:.3f}" for r in report["by_repeat"]]+
            [f"{report['vanilla_repeat_1_vs_2']['ratio']:.3f}",f"{band['p025']:.3f}--{band['p975']:.3f}"])
    e=results["E"]
    counters=e["proposal_counters"]
    for key,value in dict(math=f"{e['by_task']['math_reasoning']['ratio']:.3f}",
                          sum=f"{e['by_task']['summarization']['ratio']:.3f}",
                          accepted=f"{counters['num_accepted_tokens']:,}",
                          proposed=f"{counters['num_draft_tokens']:,}",
                          acceptpct=f"{100*counters['acceptance']:.2f}").items():
        tex.append(r"\newcommand{\E%s}{%s}"%(key,value))
    emit(OUT/"values.tex","\n".join(tex)+"\n",check)
    emit(OUT/"overview.tex",chart(results),check)
    emit(OUT/"timing.tex",table(["Mode","Calls","Mean","Median","p95","Output tokens/s"],"lrrrrr",timing),check)
    emit(OUT/"repeats.tex",table(["Stack","AB","BA","BA","AB","A1/A2","Prompt sensitivity"],"lrrrrrr",repeats),check)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    generate(parser.parse_args().check)
