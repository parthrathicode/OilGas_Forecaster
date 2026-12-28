"""Documents must match the results, the slides and the files they point to."""
import re
import sys

import pytest

from config import ROOT

DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]


def test_performance_document_matches_the_results():
    sys.path.insert(0, str(ROOT / "src" / "training"))
    from write_performance import TARGET, document
    assert TARGET.read_text(encoding="utf-8") == document(), "run: python src/training/write_performance.py"


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_local_links_exist(path):
    for target in re.findall(r"\]\((?!https?://|#)([^)#]+)", path.read_text(encoding="utf-8")):
        assert (path.parent / target).exists(), target


def test_guide_and_slides_have_the_same_timing():
    slides = [int(s) for s in re.findall(r"seconds: (\d+), note", (ROOT / "frontend/src/pages/Present.tsx").read_text(encoding="utf-8"))]
    guide = [int(s) for s in re.findall(r"^\| \d+\. [^|]+\| (\d+) \|", (ROOT / "docs/PRESENTATION_GUIDE.md").read_text(encoding="utf-8"), re.M)]
    assert slides == guide and len(slides) == 20 and sum(slides) == 600


def test_viva_questions_are_numbered():
    numbers = [int(n) for n in re.findall(r"^\*\*(\d+)\. ", (ROOT / "docs/VIVA_QUESTIONS.md").read_text(encoding="utf-8"), re.M)]
    assert numbers == list(range(1, 51))


def test_quoted_headline_figures(reports):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    s, n = reports["short_term"], reports["nlp"]
    for value in (f"${s['metrics']['ensemble']['30']['rmse']:.2f}", f"${s['metrics']['v3_lstm']['30']['rmse']:.2f}", f"${s['metrics']['random_walk']['30']['rmse']:.2f}",
                  f"{s['intervals']['v4_95']['mean_coverage']:.1f}%", f"{s['intervals']['v4_80']['winkler'][29]:.2f}", f"{n['independent']['v4']['accuracy']:.1f}%",
                  f"{n['independent']['v3']['accuracy']:.1f}%", f"{s['protocol']['n_test']} trading days"):
        assert value in readme, value
