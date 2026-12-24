import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_local_link_in_the_documents_points_to_a_file():
    missing = []
    for page in [ROOT / "README.md", *ROOT.glob("docs/**/*.md"), *ROOT.glob("corpus/*.md")]:
        for target in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8")):
            path = target.split("#")[0]
            if path and "://" not in target and not (page.parent / path).exists():
                missing.append(f"{page.name}: {target}")
    assert not missing


def test_every_risk_has_a_severity_and_status_and_a_release_effect():
    text = (ROOT / "docs" / "nist-ai-rmf.md").read_text(encoding="utf-8")
    rows = [
        [c.strip() for c in line.strip("|").split("|")] for line in text.splitlines() if re.match(r"\| [IDCA]\d ", line)
    ]
    assert len(rows) == len({r[0] for r in rows}) == 16
    for row in rows:
        assert len(row) == 8 and all(row)
        assert row[5] in {"High", "Medium", "Low", "Unknown"} and row[6] in {"Open", "Limited", "Controlled"}
