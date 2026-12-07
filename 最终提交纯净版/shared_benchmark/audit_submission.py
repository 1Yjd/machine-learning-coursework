"""Check the final package layout, records, and optional server assets."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parent.parent
SHARED=ROOT/"shared_benchmark"
BLOCKED={".md",".markdown",".rst",".doc",".docx",".odt",".ppt",".pptx",".pdf",".zip",".pyc"}
OLD=re.compile(r"(?:^|[_.-])(?:v[123]|stage[123])(?:$|[_.-])",re.I)
BANNED_DIRS={"docs","论文与汇报","stage3_snapshot","__pycache__",".git"}
EXEC_OLD=re.compile(r"stage[234]_runner|v[123]_[a-z][a-z_]+",re.I)


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for data in iter(lambda:f.read(1<<20),b""):
            h.update(data)
    return h.hexdigest()


def count_csv(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return len(list(csv.DictReader(f)))


def audit(server_assets=False):
    paths=list(ROOT.rglob("*"))
    docs=[p for p in paths if p.is_file() and p.suffix.lower() in BLOCKED]
    old=[p for p in paths if OLD.search(p.name) or p.name.lower() in BANNED_DIRS or "备份" in p.name]
    links=[p for p in paths if p.is_symlink()]
    assert not (docs or old or links), [[str(p) for p in x] for x in (docs,old,links)]
    roots={p.name for p in ROOT.iterdir()}
    assert len(roots)==5 and "shared_benchmark" in roots
    for i in range(4):
        folder,=[p for p in ROOT.glob(f"0{i}_*") if p.is_dir()]
        if i:
            code=folder/"code"
            assert count_csv(folder/"results/final_results_36settings.csv")==36
            assert count_csv(folder/"results/multiseed_results.csv")==72
            assert count_csv(folder/"results/validation_gate_diagnostics.csv")==84
            assert (folder/"figures/final_results.png").is_file()
            for p in code.glob("*.py"):
                text=p.read_text(encoding="utf-8")
                assert not EXEC_OLD.search(text),p
        else:
            p=folder/"DLinear-ETTh1"
            assert count_csv(p/"main_table_results.csv")==36
            assert count_csv(p/"structured_forecast/标准测试逐项结果.csv")==36
    assert count_csv(SHARED/"final_comparison_36settings.csv")==36
    assert (SHARED/"final_comparison_36settings.png").is_file()
    index=json.loads((SHARED/"checkpoints.json").read_text(encoding="utf-8"))["runs"]
    assert set(index)=={"v0","1","2","3"}
    for group in index.values():
        assert len(group)==84
        for row in group.values():
            result,weight=[(ROOT/row[k]).resolve() for k in ("record","weight")]
            assert ROOT in result.parents and ROOT in weight.parents and result.is_file(),row
            if server_assets:
                assert sha(weight)==row["sha256"],weight
    if server_assets:
        a,=ROOT.glob("00_*")
        contract=json.loads((SHARED/"data_contract.json").read_text(encoding="utf-8"))
        for record in contract.values():
            data=a/"DLinear-ETTh1"/"LTSF-Linear"/"dataset"/record["file"]
            assert sha(data)==record["sha256"],data
    return dict(files=sum(p.is_file() for p in paths),documents=0,intermediate_paths=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server-assets",action="store_true")
    a=p.parse_args()
    print(json.dumps(audit(a.server_assets),ensure_ascii=False))
