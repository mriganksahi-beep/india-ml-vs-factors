"""Release probing asks for each weekday's file and its _1, _2 ... suffixes, and resumes."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("probe", ROOT / "scripts" / "probe_index_releases.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class FakeResult:
    def __init__(self, ok):
        self.status, self.content, self.detail = ("ok", b"%PDF-1.4 x", None) if ok else ("missing", None, "HTTP 404")


def run(tmp_path, monkeypatch, existing):
    asked = []

    class FakeClient:
        def __init__(self, **kw):
            pass

        def get(self, url):
            name = url.rsplit("/", 1)[-1]
            asked.append(name)
            return FakeResult(name in existing or name == probe.KNOWN)

    monkeypatch.setattr(probe, "PoliteClient", FakeClient)
    pdf_dir = tmp_path / "pdf"
    pdf_dir.mkdir(exist_ok=True)
    probe.probe("2012-03-05", "2012-03-07", pdf_dir, tmp_path / "log.csv")
    return asked, sorted(p.name for p in pdf_dir.glob("*.pdf"))


def test_probe_finds_suffixes_and_resumes(tmp_path, monkeypatch):
    existing = {"ind_prs05032012.pdf", "ind_prs05032012_1.pdf", "ind_prs07032012_1.pdf"}
    asked, files = run(tmp_path, monkeypatch, existing)
    assert files == sorted(existing)
    # 5 Mar: base, _1, _2 (missing, stop). 6 Mar: base, _1. 7 Mar: base (missing), _1 (found), _2.
    assert asked[1:] == ["ind_prs05032012.pdf", "ind_prs05032012_1.pdf", "ind_prs05032012_2.pdf",
                         "ind_prs06032012.pdf", "ind_prs06032012_1.pdf",
                         "ind_prs07032012.pdf", "ind_prs07032012_1.pdf", "ind_prs07032012_2.pdf"]
    asked_again, _ = run(tmp_path, monkeypatch, existing)
    assert asked_again[1:] == []          # everything logged or on disk: nothing asked twice
