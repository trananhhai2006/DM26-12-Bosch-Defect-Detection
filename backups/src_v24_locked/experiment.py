"""Thứ tự phụ thuộc và dữ liệu đầu vào của thí nghiệm."""
from pathlib import Path
from src.study_stage import stage
from src.study_data import prepare

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data/processed/week1"


def development(root, data=DATA, only_prepare=False):
    source = ROOT/"src"
    prep = stage(root,"prepare",{
        "train":data/"train.parquet","validation":data/"validation.parquet",
        "code":source/"study_data.py","route":source/"feature_engineering.py",
    },lambda work:prepare(data,work))
    if only_prepare:
        return
    from src.study_models import train_models
    from src.study_mining import investigate
    stage(root,"models",{"prep":prep/"manifest.json","code":source/"study_models.py",
          **{n:source/(n+".py") for n in ("isolation_forest","lof","baseline","evaluation")}},
          lambda work:train_models(data,prep,work))
    stage(root,"mining",{"prep":prep/"manifest.json","code":source/"study_mining.py"},
          lambda work:investigate(data,prep,work))


def final(root,data=DATA):
    from src.study_models import final_scores
    from src.study_mining import cases
    def evaluate(work):
        final_scores(data,root/"prepare",root/"models",work)
        cases(data,root/"prepare",work)
    stage(root,"final",{"prep":root/"prepare/manifest.json","lock":root/"models/manifest.json",
          "rules":root/"mining/manifest.json","test":data/"test.parquet",
          "model_code":ROOT/"src/study_models.py","case_code":ROOT/"src/study_mining.py"},evaluate)
