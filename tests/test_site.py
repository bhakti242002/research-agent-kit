"""Online demo: build the static site and check everything the page will fetch."""

from __future__ import annotations

import json

from demos.genomics.build_site import build


def test_static_site_has_every_recording(tmp_path):
    site = tmp_path / "site"
    built = build(site, pace=0.2)
    assert [b["id"] for b in built] == ["cell-populations", "ms4a1-cluster", "qc-report", "privacy-probe"]
    assert all(b["answered"] for b in built)

    page = (site / "index.html").read_text()
    assert 'data-mode="static"' in page
    assert '"/static/' not in page and '"/api/' not in page  # relative URLs only, so a GitHub Pages subpath works
    config = json.loads((site / "config.json").read_text())
    assert config["static"] is True and config["pace"] == 0.2 and len(config["examples"]) == 4
    assert (site / ".nojekyll").exists()
    assert (site / "static" / "fonts" / "source-serif-4-latin-wght-normal.woff2").exists()

    for b in built:
        folder = site / "recordings" / b["id"]
        events = json.loads((folder / "events.json").read_text())
        assert events[0]["kind"] == "start" and events[-1]["kind"] == "done"
        for name in events[-1]["files"]:
            assert (folder / name).is_file(), name

    probe = json.loads((site / "recordings" / "privacy-probe" / "events.json").read_text())
    assert probe[-1]["guard"] == {"checked": 2, "blocked": 1}
    assert '"expression"' not in json.dumps(probe)  # the blocked rows were never recorded


def test_site_recorded_from_a_model_says_so(tmp_path):
    from agentkit import ScriptedClient
    from demos.genomics.scripted import plan

    # Any client works here; the scripted plans stand in for a real model's replies.
    site = tmp_path / "site"
    build(site, client_factory=lambda ex: ScriptedClient(plan(ex["plan"]), model="some-model"))
    config = json.loads((site / "config.json").read_text())
    assert config["recorded_with"] == "live model" and config["model"] == "some-model"
    events = json.loads((site / "recordings" / "ms4a1-cluster" / "events.json").read_text())
    assert events[0]["model"] == "some-model" and events[-1]["model"] == "some-model"
    assert not (site / ".recordings-new").exists()


def test_failed_recording_keeps_the_previous_site(tmp_path):
    import pytest

    site = tmp_path / "site"
    build(site)
    before = (site / "recordings" / "qc-report" / "events.json").read_text()

    def broken(ex):
        raise RuntimeError("model endpoint unreachable")

    with pytest.raises(RuntimeError):
        build(site, client_factory=broken)
    assert (site / "recordings" / "qc-report" / "events.json").read_text() == before
    assert not (site / ".recordings-new").exists()


def test_site_records_the_dataset_it_was_given(tmp_path):
    from demos.genomics.synthetic import make_synthetic_pbmc

    adata, _ = make_synthetic_pbmc(n_cells=600, seed=1)
    path = tmp_path / "sample.h5ad"
    adata.write_h5ad(path)
    site = tmp_path / "site"
    build(site, data=str(path))
    config = json.loads((site / "config.json").read_text())
    assert config["data"] == "sample.h5ad" and config["data_label"] == "the dataset sample.h5ad"
    events = json.loads((site / "recordings" / "qc-report" / "events.json").read_text())
    load = next(e for e in events if e["kind"] == "tool" and e["name"] == "load_dataset")
    assert load["output"]["source"] == "local .h5ad file" and load["output"]["n_cells"] == 600
