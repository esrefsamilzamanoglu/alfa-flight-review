"""Secondary analysis of cross-model agreement on the GA condition.

Run python analyses/agreement.py. Optionally pass --output <directory>
to write an audit table and two flight profiles (requires matplotlib).
This is a comparison of recorded answers, without a fresh model call.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "llm_paper/data"
MODELS = ("deepseek", "qwen", "gemma")


def analyze():
    cases = list(csv.DictReader((DATA / "cases.csv").read_text().splitlines()))
    packets = {r["case"]: r for r in json.loads((DATA / "packets.json").read_text())}
    selected = {}
    for line in (DATA / "decisions.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["condition"] == "GA":
            key = (r["case"], r["model"])
            assert key not in selected
            selected[key] = r["answer"]
    assert len(selected) == 246
    rows, examples, times = [], {}, Counter()
    for case in cases:
        k = case["case"]
        lines = packets[k]["table"].splitlines()
        fields = lines[0].split()[1:]
        log = {int(x[0]): dict(zip(fields, map(float, x[1:]), strict=True))
               for x in map(str.split, lines[1:])}
        answers = [selected[k, m] for m in MODELS]
        times.update(a["t"] for a in answers)
        valid = all(a["t"] in log and a["channel"] in fields and
                    log[a["t"]][a["channel"]] == a["value"] for a in answers)
        row = dict(case=k, reference=case["label"], valid=valid,
                   timestamps=len({a["t"] for a in answers}),
                   cells=len({(a["t"], a["channel"]) for a in answers}) if valid else None,
                   classes=len({a["label"] for a in answers}),
                   all_final=all(a["t"] == 0 for a in answers),
                   unanimous_correct=all(a["label"] == case["label"] for a in answers),
                   any_defer=any(a["defer"] for a in answers))
        for m, answer in zip(MODELS, answers):
            for field in ("t", "channel", "value", "label", "defer"):
                row[m + "_" + field] = answer[field]
        rows.append(row)
        if k in ("2e1a595a3c", "0b57e66322"):
            examples[k] = (log, float(case["offset_s"]), answers)
    valid = [r for r in rows if r["valid"]]
    common = [r for r in valid if r["classes"] == 1]
    assert len(rows) == 82 and len(valid) == 81 and len(common) == 60
    assert times[0] == 208 and sum(r["all_final"] for r in rows) == 51
    assert sum(r["unanimous_correct"] for r in common) == 43
    assert sum(r["any_defer"] for r in common) == 19
    assert sum(r["any_defer"] and not r["unanimous_correct"] for r in common) == 13
    assert Counter(r["cells"] for r in valid) == {1: 14, 2: 42, 3: 25}
    print("All citations by second:", dict(sorted(times.items())))
    print("One row per complete triplet. Classes are forced best guesses even on deferral.")
    print("n_cells,triplets,one_class,two_classes,three_classes,unanimous_correct,unanimous_with_deferral")
    for n in [1, 2, 3]:
        part = [r for r in valid if r["cells"] == n]
        print(n, len(part), *(sum(r["classes"] == q for r in part) for q in (1, 2, 3)),
              sum(r["unanimous_correct"] for r in part),
              sum(r["classes"] == 1 and r["any_defer"] for r in part), sep=",")
    print("Reference, unanimous label, any deferral:", Counter(
        (r["reference"], r["deepseek_label"], r["any_defer"]) for r in common))
    last = [r for r in valid if r["all_final"]]
    print("All report the final second, by cell and class counts:",
          Counter((r["cells"], r["classes"]) for r in last))
    assert len(last) == 50 and sum(r["cells"] > 1 and r["classes"] == 1 for r in last) == 26
    return rows, examples


def make_plot(examples, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 2, figsize=(7.35, 4.15), sharex=True, sharey="row")
    for j, (case, title) in enumerate([("2e1a595a3c", "(a) Kumanda yüzeyi arızası"),
                                       ("0b57e66322", "(b) Motor gücü kaybı")]):
        log, offset, answers = examples[case]
        t = sorted(log)
        axes[0, j].set_title(title, fontsize=10.4, pad=7)
        for i, (var, cmd, lab, step, bounds) in enumerate([
            ("R", "RC", "Yatış (°)", 20, (-21, 51)),
            ("P", "PC", "Yunuslama (°)", 5, (-10, 12)),
            ("G", None, "Yer hızı (m/s)", 3, (13.6, 22.6))]):
            ax = axes[i, j]
            ax.set_xlim(-8.1, .25)
            ax.set_ylim(*bounds)
            ax.yaxis.set_major_locator(MultipleLocator(step))
            ax.tick_params(length=2.3, labelsize=8.8, pad=3)
            ax.grid(axis="y", color=".88", linewidth=.45)
            ax.axvline(-offset, ls=":", color=".38", lw=1)
            for v, ls, color in [(var, "-", "#12293e"), (cmd, "--", "#865429")]:
                if v is None:
                    continue
                ax.plot(t, [log[x][v] for x in t], ls, color=color, lw=1.25)
                if any(a["channel"] == v for a in answers):
                    ax.plot([0], [log[0][v]], marker="o", ms=5.1, mec="black",
                            mew=1, mfc="white", zorder=4)
            if j == 0:
                ax.set_ylabel(lab, fontsize=9.0)
            if i == 2:
                ax.set_xticks([-8, -6, -4, -2, 0])
    legend = [Line2D([], [], color="#12293e", lw=1.3, label="Ölçülen"),
              Line2D([], [], color="#865429", ls="--", lw=1.3, label="Hedef"),
              Line2D([], [], color=".38", ls=":", label="İlk arıza işareti"),
              Line2D([], [], marker="o", ms=5, mec="black", mfc="white", ls="", label="Aktarılan değer")]
    fig.subplots_adjust(left=.096, bottom=.207, right=.987, top=.923, hspace=.18, wspace=.08)
    fig.text(.54, .10, "Değerlendirme anına göre zaman (s)", ha="center")
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, fontsize=9.2)
    for ext in ("pdf", "png"):
        fig.savefig(out / ("profiles." + ext), dpi=500)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result, examples = analyze()
    if args.output:
        args.output.mkdir(exist_ok=True, parents=True)
        with (args.output / "agreement.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(result)
        make_plot(examples, args.output)
