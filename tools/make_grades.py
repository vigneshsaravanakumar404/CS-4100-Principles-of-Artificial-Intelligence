"""Render GRADES.md from grades.csv (standard library only).

Usage: python tools/make_grades.py   (run from anywhere)
"""
import csv
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def fmt(x):
    return f"{x:g}"


def main():
    with open(ROOT / "grades.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    cats = OrderedDict()
    for r in rows:
        cats.setdefault(r["category"], []).append(r)

    out = ["# Grades", "",
           "CS 4100, Fall 2026. Generated from [`grades.csv`](grades.csv) by "
           "[`tools/make_grades.py`](tools/make_grades.py); edit the CSV and rerun the script.", "",
           "## Summary by category", "",
           "| Category | Weight | Graded | Average % |",
           "|---|---|---|---|"]
    for cat, items in cats.items():
        graded = [r for r in items if r["score"] and float(r["out_of"] or 0) > 0]
        if graded:
            pct = 100 * sum(float(r["score"]) for r in graded) / sum(float(r["out_of"]) for r in graded)
            avg = f"{pct:.1f}"
        else:
            avg = "-"
        out.append(f"| {cat} | {items[0]['weight'] or '-'} | {len(graded)} of {len(items)} | {avg} |")

    out += ["", "Category averages are total points earned over total points possible for the graded items.", "",
            "## All items", "",
            "| Category | Item | Score | Percent | Source |",
            "|---|---|---|---|---|"]
    for r in rows:
        name = f"[{r['item']}]({r['folder']})" if r["folder"] else r["item"]
        if r["score"]:
            score = f"{fmt(float(r['score']))} / {fmt(float(r['out_of']))}"
            pct = f"{float(r['percent']):.1f}%" if r["percent"] else "-"
        else:
            score = f"- / {fmt(float(r['out_of']))}" if r["out_of"] else "-"
            pct = "-"
        out.append(f"| {r['category']} | {name} | {score} | {pct} | {r['source']} |")

    out += ["", "**Final grade:** In progress", "",
            "Notes:",
            "- Scores marked Gradescope were entered manually from Gradescope. "
            "Where Canvas and Gradescope both had a score, Gradescope is used.",
            "- `pending` means submitted but not graded yet, or not yet held (final exam).",
            "- Weights are from the Canvas assignment groups. The syllabus weights the midterm and final exam equally "
            "within Exams.",
            ""]
    (ROOT / "GRADES.md").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
