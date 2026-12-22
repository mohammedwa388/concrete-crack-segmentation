"""Build the report PDF: fills report/numbers.tex from the CSV files, then runs pdflatex.

Every number in the report text that comes from a result file is read here, so the
report always matches the repository. Run from the project folder:
    python report/build_report.py
Needs pdflatex (TeX Live or MiKTeX).
"""

import csv
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
REPORT = ROOT / "report"


def read_csv(name):
    with open(EXP / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


lines = []


def define(name, value):
    lines.append("\\newcommand{\\" + name + "}{" + str(value) + "}")


log = read_csv("log.csv")
define("numRuns", len(log))

ratios = [float(row["rle_ratio"]) for row in read_csv("compression.csv")]
define("rleMean", round(sum(ratios) / len(ratios), 1))
define("rleMin", round(min(ratios), 1))
define("rleMax", round(max(ratios), 1))

path = EXP / "test_measurements.csv"
if path.exists():
    rows = read_csv("test_measurements.csv")
    right = sum(row["C_decision"] == row["true_decision"] for row in rows)
    missed = sum(row["C_decision"] == "no action" and row["true_decision"] != "no action"
                 for row in rows)
    extra = sum(row["C_decision"] != "no action" and row["true_decision"] == "no action"
                for row in rows)
    needs = sum(row["true_decision"] != "no action" for row in rows)
    define("haveMeasurements", "true")
    define("decRight", right)
    define("decMissed", missed)
    define("decExtra", extra)
    define("decNeeds", needs)
    table = []
    for row in rows:
        table.append(" & ".join([row["name"].replace("_", "\\_"), row["trivial_iou"],
                                 row["simple_iou"], row["C_iou"], row["C_recall"],
                                 row["C_pieces"], row["C_area_percent"],
                                 row["true_area_percent"],
                                 "inspect" if row["C_decision"] != "no action" else "none",
                                 "inspect" if row["true_decision"] != "no action" else "none"])
                     + " \\\\")
    head = ["\\onecolumn", "\\appendix", "\\section*{Appendix: Every Test Image}",
            "Metrics of both baselines and Pipeline C, and the measurement and decision of",
            "Pipeline C, for every test image (\\texttt{experiments/test\\_measurements.csv}).",
            "``inspect'' means the crack covers more than 0.5\\,\\% of the image.",
            "{\\scriptsize", "\\begin{longtable}{lccccccccc}", "\\toprule",
            "Image & Trivial IoU & Simple IoU & C IoU & C recall & Pieces & C area \\% &"
            " True area \\% & C decision & True decision\\\\", "\\midrule", "\\endhead"]
    tail = ["\\bottomrule", "\\end{longtable}}"]
    (REPORT / "appendix.tex").write_text("\n".join(head + table + tail) + "\n",
                                         encoding="utf-8")
else:
    define("haveMeasurements", "false")

(REPORT / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
for _ in range(2):
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "report.tex"], cwd=REPORT,
                   check=True, stdout=subprocess.DEVNULL)
print("Built report/report.pdf")
