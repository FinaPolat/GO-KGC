"""`go-kgc run --config FILE`: every file in configs/pipeline/ loads, the command line
overrides it, and wrong names, choices or flags are rejected. No model or network needed.

    python tests/test_config.py
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from go_kgc import pipeline  # noqa: E402

BASE = ["run", "docs/", "--ontology", "onto.ttl", "--out_dir", "out"]


def parse(argv):
    parser = pipeline.build_parser()
    pipeline.apply_config(parser, argv)
    return parser.parse_args(argv)


def fails(argv):
    with contextlib.redirect_stderr(io.StringIO()) as err:
        try:
            parse(argv)
        except SystemExit:
            return err.getvalue()
    return None


def main():
    configs = sorted((ROOT / "configs" / "pipeline").glob("*.yaml"))
    assert configs, "no configs"
    for f in configs:
        a = parse(BASE + ["--config", str(f)])
        cfg = pipeline.load_config(f)
        for k, v in cfg.items():
            assert getattr(a, k) == v, (f.name, k, getattr(a, k), v)
        assert a.kb in ("dictionary", "wikipedia"), f.name
    main_cfg = str(ROOT / "configs" / "pipeline" / "go-kgc.yaml")
    a = parse(BASE + ["--config", main_cfg])
    assert (a.kb, a.top_k, a.window, a.seed, a.concurrency) == ("dictionary", 10, 2, 13, 24)
    a = parse(BASE + ["--config", main_cfg, "--top_k", "5", "--kb", "none"])    # the command line wins
    assert (a.top_k, a.kb) == (5, "none")
    a = parse(BASE[:1] + ["--config=" + main_cfg] + BASE[1:])                  # --config=FILE, anywhere
    assert a.kb == "dictionary"
    assert fails(BASE) and "--kb" in fails(BASE), "without a config --kb stays required"

    with tempfile.TemporaryDirectory() as tmp:
        def cfg(d, name="c.json"):
            p = Path(tmp, name)
            p.write_text(json.dumps(d))
            return str(p)
        assert "unknown or not allowed option 'top-k'" in fails(BASE + ["--config", cfg({"kb": "none", "top-k": 5})])
        assert "not allowed option 'out_dir'" in fails(BASE + ["--config", cfg({"out_dir": "x"})])
        assert "kb must be one of" in fails(BASE + ["--config", cfg({"kb": "dbpedia"})])
        assert "is a flag" in fails(BASE + ["--config", cfg({"kb": "none", "no_shuffle": "yes"})])
        assert "not found" in fails(BASE + ["--config", str(Path(tmp, "missing.yaml"))])
        a = parse(BASE + ["--config", cfg({"kb": "none", "top_k": "7", "no_shuffle": True})])
        assert (a.top_k, a.no_shuffle) == (7, True)                             # types converted
    print(f"PASS ({len(configs)} configs: {', '.join(f.stem for f in configs)})")


if __name__ == "__main__":
    main()
