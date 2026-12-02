"""Builds final_submission.zip for Gradescope: all code, the small data files, the results,
the figures, and the paper. Progress reports and the working checklist are left out."""
import glob
import os
import zipfile

PATTERNS = ["*.py", "README.md", "*_results.txt", "final_report.tex", "final_report.pdf",
            "data/*.csv", "data/*.epd", "data/*.json", "figures/*.pdf"]

if __name__ == "__main__":
    files = sorted({f for pattern in PATTERNS for f in glob.glob(pattern)})
    with zipfile.ZipFile("final_submission.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, os.path.join("chess_engine", f))
    size = os.path.getsize("final_submission.zip")
    print(f"{len(files)} files, {size / 1024:.0f} KB")
    for f in files:
        print("  ", f)
