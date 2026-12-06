"""
Summarise the CSV log: people per colour, per trial and overall, plus an optional bar chart.

    colour-report colour_log.csv --chart counts.png
"""

import argparse
import csv
from collections import Counter, defaultdict

from .colours import SWATCH_BGR


def load_counts(path):
    per_trial = defaultdict(Counter)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            per_trial[int(row["trial_id"])][row["shirt_color"]] += 1
    return dict(per_trial)


def format_table(per_trial):
    colours = sorted({c for cnt in per_trial.values() for c in cnt})
    total = sum(per_trial.values(), Counter())
    head = ["trial"] + colours + ["total"]
    rows = [[str(t)] + [str(cnt[c]) for c in colours] + [str(sum(cnt.values()))] for t, cnt in sorted(per_trial.items())]
    rows.append(["all"] + [str(total[c]) for c in colours] + [str(sum(total.values()))])
    widths = [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]
    fmt = lambda r: "  ".join(v.rjust(w) for v, w in zip(r, widths))
    return "\n".join([fmt(head), fmt(["-" * w for w in widths])] + [fmt(r) for r in rows])


def save_chart(per_trial, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    total = sum(per_trial.values(), Counter())
    names = [n for n, _ in total.most_common()]
    rgb = [tuple(v / 255 for v in reversed(SWATCH_BGR.get(n, (0, 0, 0)))) for n in names]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(names, [total[n] for n in names], color=rgb, edgecolor="#333")
    ax.set_ylabel("people counted")
    ax.set_title(f"Clothing colours across {len(per_trial)} trial(s)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Summarise a colour-counter CSV log.")
    parser.add_argument("log", nargs="?", default="colour_log.csv")
    parser.add_argument("--chart", help="save a bar chart to this PNG")
    args = parser.parse_args(argv)
    per_trial = load_counts(args.log)
    print(format_table(per_trial))
    if args.chart:
        save_chart(per_trial, args.chart)
        print(f"chart saved to {args.chart}")


if __name__ == "__main__":
    main()
