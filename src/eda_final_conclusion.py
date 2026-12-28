# -*- coding: utf-8 -*-
"""Finalize Bosch EDA from existing CSV/JSON outputs. No raw data, no model fit.

Run: python -u src/eda_final_conclusion.py
Optional: --snapshot PATH --strict --root PATH
A partial report is produced if evidence is missing or inconsistent.
Feature actions are advisory only: no raw columns or prior results are edited.
"""
import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

import pandas as pd

STAGES = [
    "Dataset Overview", "Missing Analysis", "Line Analysis",
    "Station Analysis", "Production Flow Analysis", "Numeric Analysis",
    "Categorical Analysis", "Date Analysis", "Cross-Modality Analysis",
    "Data Leakage Analysis",
]
MODS = ["numeric", "categorical", "date"]
RAW_FEATURE = re.compile(r"^(L\d+_S\d+)_[FD]\d+$")


def log(s):
    print(time.strftime("[%H:%M:%S]"), s, flush=True)


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def truth(x):
    return str(x).strip().lower() in ("true","1","1.0","yes")


def fmt(x, digits=4):
    n = num(x)
    return "N/A" if n is None else f"{n:,.{digits}f}"


def whole(x):
    return fmt(x,0)


def mdtable(rows, cols):
    def esc(x):
        if x is None or (not isinstance(x, (str,list,dict)) and pd.isna(x)):
            return "N/A"
        return str(x).replace("|",r"\|").replace("\n"," ")
    header="| "+" | ".join(cols)+" |"
    sep="| "+" | ".join(["---"]*len(cols))+" |"
    return "\n".join([header,sep]+["| "+" | ".join(esc(r.get(c)) for c in cols)+" |" for r in rows])


def write_csv(out,name,rows,columns=None):
    df=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows,columns=columns)
    p=out/(name+".csv")
    tmp=p.with_suffix(".tmp.csv")
    df.to_csv(tmp,index=False,encoding="utf-8-sig")
    tmp.replace(p)
    return df


def write_text(path,content):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(content,encoding="utf-8")
    tmp.replace(path)


class Evidence:
    """Read only explicitly named report files; retain provenance for every input."""
    def __init__(self,base):
        self.base=base.resolve()
        self.records=[]
        self.cache={}
        self.issues=[]

    def rel(self,path):
        try:return str(path.resolve().relative_to(self.base))
        except ValueError:return str(path.resolve())

    def get(self,key,path,kind,required_columns=()):
        if key in self.cache:return self.cache[key]
        rec=dict(key=key,path=self.rel(path),status="MISSING",rows=None,sha256=None,detail="")
        obj=None
        if path.is_file():
            try:
                # Do not parse caches or raw data. All filenames are explicit reports.
                if kind=="json":
                    obj=json.loads(path.read_text(encoding="utf-8-sig"))
                    if not isinstance(obj,dict):raise ValueError("JSON object expected")
                    missing=set(required_columns)-set(obj)
                    if missing:raise ValueError("Missing keys: "+", ".join(sorted(missing)))
                    rec["rows"]=1
                else:
                    obj=pd.read_csv(path,encoding="utf-8-sig")
                    missing=set(required_columns)-set(obj.columns)
                    if missing:raise ValueError("Missing columns: "+", ".join(sorted(missing)))
                    rec["rows"]=len(obj)
                h=hashlib.sha256()
                with path.open("rb") as fh:
                    for b in iter(lambda:fh.read(1024*1024),b""):h.update(b)
                rec.update(status="OK",sha256=h.hexdigest())
            except (ValueError,TypeError,OSError,pd.errors.ParserError) as e:
                rec.update(status="INVALID",detail=str(e))
                obj=None
        self.records.append(rec)
        self.cache[key]=obj
        return obj

    def csv(self,key,path,cols=()):
        return self.get(key,path,"csv",cols)

    def js(self,key,path,keys=()):
        return self.get(key,path,"json",keys)

    def issue(self,msg):
        self.issues.append(msg)
        log("WARNING: "+msg)


def snapshot_dir(base,explicit):
    if explicit:
        p=explicit.resolve()
        if not p.is_dir():raise FileNotFoundError(str(p))
        return p
    # Earlier EDA used YYYYMMDD_HHMMSS snapshot folders. Select just one.
    candidates=[]
    if (base/"dataset_summary.csv").is_file():candidates.append(base)
    for p in base.iterdir():
        if p.is_dir() and re.fullmatch(r"\d{8}_\d{6}",p.name) and (p/"dataset_summary.csv").is_file():
            candidates.append(p)
    if candidates:
        # Prefer newest dated snapshot over an undated flat directory.
        return max(candidates,key=lambda x:x.name if x!=base else "")
    return base


def load_inputs(base,snap,e):
    a={}
    for key,fn,cols in [
        ("dataset","dataset_summary.csv",["split","modality","rows","features","missing_rate"]),
        ("class","class_distribution.csv",["Response","Count"]),
        ("train_dict","train_data_dictionary.csv",["feature","modality","observed","missing","missing_rate"]),
        ("test_dict","test_data_dictionary.csv",["feature","modality","observed","missing","missing_rate"]),
        ("missing_class","missing_summary_by_class.csv",["data_type","Response","missing_rate_pct"]),
        ("missing_rows","missing_total_row_coverage.csv",["observed_features","products","products_y1"]),
    ]:
        a[key]=e.csv(key,snap/fn,cols)
    for m in MODS:
        a["missing_"+m]=e.csv("missing_"+m,snap/f"missing_{m}_features.csv",
            ["name","observed_count","missing_count","missing_difference_pp"])
    for key,fn,cols in [
        ("lines","line_analysis/02_line_summary.csv",["line","products","defects","defect_rate_pct"]),
        ("line_routes","line_analysis/06_line_routes.csv",["route","products","defects","defect_rate_pct"]),
        ("stations","station_analysis/03_station_summary.csv",["Station","Products","Defects","DefectRate"]),
        ("s32_groups","station_analysis/extra/21_s32_groups.csv",["group","products","defects","rate_pct"]),
        ("transitions","station_production_flow/06_transition_summary.csv",["transition","products","defects","defect_rate_pct"]),
        ("routes","station_production_flow/08_high_risk_routes.csv",["route","products","defects","defect_rate_pct"]),
        ("ties","station_production_flow/14_timestamp_tie_analysis.csv",["number_of_tied_groups","products"]),
        ("numeric_rank","numeric_analysis/09_numeric_feature_ranking.csv",["feature","abs_cohens_d"]),
        ("numeric_duplicates","numeric_analysis/extra/review/06_confirmed_train_duplicates.csv",[]),
        ("numeric_bins","numeric_analysis/extra/review/07_full_bin_verification.csv",["feature","full_n","full_defects","full_rate_pct"]),
        ("cat_equiv","categorical_analysis_extra/07_confirmed_equivalence.csv",["feature_a","feature_b","same_missing_train","same_missing_test"]),
        ("cat_stats","categorical_analysis/01_feature_statistics.csv",["feature","all_mi"]),
        ("cat_risk","categorical_analysis_extra/02_S32_category_risk.csv",["feature","category","train_count","defects","defect_rate_pct"]),
        ("date_stats","date_analysis/02_relative_date_statistics.csv",["feature","mode","weighted_value_mi"]),
        ("date_risk","date_analysis/03_relative_date_risk_bins.csv",["feature","mode","delay_bin","train_count","defects","rate_pct"]),
        ("cross_single","cross_modality_analysis/02_single_signals.csv",["combination","late_ap","late_ap_gain_over_missing"]),
        ("cross_pair","cross_modality_analysis/03_pair_interactions.csv",["combination","late_ap","late_ap_gain_over_reference"]),
        ("cross_triple","cross_modality_analysis/04_triple_interactions.csv",["combination","late_ap","late_ap_gain_over_reference"]),
        ("leak_models","data_leakage_analysis/05_model_split_ablation.csv",["protocol","scenario","ap","ap_lift","recall_at_budget","precision_at_budget"]),
        ("leak_availability","data_leakage_analysis/07_availability_inventory.csv",["feature","availability_status"]),
        ("leak_horizon","data_leakage_analysis/06_prediction_horizon.csv",["horizon_date_units","s32_future_share_observed_pct"]),
    ]:
        a[key]=e.csv(key,base/fn,cols)
    for key,fn,keys in [
        ("numeric_review","numeric_analysis/extra/review/00_numeric_review_summary.json",["verification","correlation_sample"]),
        ("cat_summary","categorical_analysis/00_categorical_summary.json",["train_rows","train_defects","features"]),
        ("cat_extra","categorical_analysis_extra/00_summary.json",["status","train_rows","train_defects"]),
        ("date_summary","date_analysis/00_summary.json",["status","train_rows","train_defects","date_features"]),
        ("cross_summary","cross_modality_analysis/00_summary.json",["status","train_rows","train_defects","test_rows","numeric_features","categorical_features","date_features"]),
        ("leak_summary","data_leakage_analysis/00_summary.json",["status","train_rows","train_defects","test_rows","model_runs","model_comparison"]),
    ]:
        a[key]=e.js(key,base/fn,keys)
    return a


def identity(a,e):
    """Use report counts; never silently choose a contradictory population."""
    candidates=[]
    for key in ["cross_summary","leak_summary","cat_summary","cat_extra","date_summary"]:
        s=a[key]
        if s and s.get("status","DONE")=="DONE":
            candidates.append((key,s.get("train_rows"),s.get("train_defects"),s.get("test_rows")))
    sd=a["dataset"];cl=a["class"]
    if sd is not None:
        r=sd[sd.split.astype(str).str.lower()=="train"].rows
        t=sd[sd.split.astype(str).str.lower()=="test"].rows
        if r.nunique()!=1 or t.nunique()!=1:
            e.issue("dataset_summary has inconsistent Train/Test modality row counts")
        else:
            k=None
            if cl is not None:
                f=cl.loc[pd.to_numeric(cl.Response,errors="coerce")==1,"Count"]
                if len(f)==1:k=int(f.iloc[0])
                if int(cl.Count.sum())!=int(r.iloc[0]):e.issue("class_distribution count differs from dataset_summary")
            candidates.append(("dataset_summary",int(r.iloc[0]),k,int(t.iloc[0])))
    if not candidates:
        e.issue("No usable population counts")
    result={}
    for i,key in [(1,"train_rows"),(2,"train_defects"),(3,"test_rows")]:
        v={int(c[i]) for c in candidates if num(c[i]) is not None}
        if len(v)>1:
            e.issue(f"Conflicting {key}: "+str(sorted(v)))
            result[key]=None
        else:result[key]=next(iter(v),None)
    n,k=result["train_rows"],result["train_defects"]
    if n is not None and k is not None and not 0<=k<=n:
        e.issue("Invalid Train class totals");result["train_defects"]=None;k=None
    result["baseline_pct"]=100*k/n if n and k is not None else None
    return result


def stage_status(a):
    def ok(*keys):return all(a[k] is not None for k in keys)
    def done(k):return a[k] is not None and a[k].get("status")=="DONE"
    verification=(a["numeric_review"] or {}).get("verification",{})
    ce=a["cat_extra"] or {}
    lk=a["leak_summary"] or {}
    checks=[
        (ok("dataset","class","train_dict","test_dict"),["dataset","class","train_dict","test_dict"]),
        (ok("missing_class","missing_rows",*["missing_"+m for m in MODS]),["missing_class","missing_rows",*["missing_"+m for m in MODS]]),
        (ok("lines","line_routes"),["lines","line_routes"]),
        (ok("stations","s32_groups"),["stations","s32_groups"]),
        (ok("transitions","routes","ties"),["transitions","routes","ties"]),
        (ok("numeric_rank","numeric_review","numeric_duplicates","numeric_bins") and isinstance(verification,dict) and verification.get("pairs_verified",0)>0,["numeric_rank","numeric_review","numeric_duplicates","numeric_bins"]),
        (ok("cat_summary","cat_stats","cat_extra","cat_equiv","cat_risk") and done("cat_extra") and bool(ce.get("pair_review_completed")) and bool(ce.get("temporal_review_completed")),["cat_summary","cat_stats","cat_extra","cat_equiv","cat_risk"]),
        (done("date_summary") and ok("date_stats","date_risk"),["date_summary","date_stats","date_risk"]),
        (done("cross_summary") and ok("cross_single","cross_pair","cross_triple"),["cross_summary","cross_single","cross_pair","cross_triple"]),
        (done("leak_summary") and not lk.get("models_skipped",True) and lk.get("model_runs")==24 and ok("leak_availability","leak_horizon","leak_models"),["leak_summary","leak_models","leak_availability","leak_horizon"]),
    ]
    return [dict(stage=i+1,name=name,status="EVIDENCE_PRESENT" if passed else "NEEDS_REVIEW",
        evidence_keys="; ".join(keys),missing_keys="; ".join(k for k in keys if a[k] is None))
        for i,(name,(passed,keys)) in enumerate(zip(STAGES,checks))]


def combine_dictionary(a,pop,e):
    tr,te=a["train_dict"],a["test_dict"]
    fields=["modality","feature"]
    if tr is None:return pd.DataFrame()
    tr=tr.copy()
    for name,d in [("Train",tr),("Test",te)]:
        if d is not None and (d.duplicated(fields).any() or not set(d.modality)<=set(MODS)):
            e.issue(name+" dictionary has duplicate keys or unexpected modalities")
            return pd.DataFrame()
    tr["train_observed"]=pd.to_numeric(tr.observed,errors="coerce")
    tr["train_missing"]=pd.to_numeric(tr.missing,errors="coerce")
    tr["train_missing_pct"]=100*pd.to_numeric(tr.missing_rate,errors="coerce")
    n=pop.get("train_rows")
    if n is not None and ((tr.train_observed+tr.train_missing)!=n).any():
        e.issue("Train dictionary row totals disagree with Train population")
    tr["test_observed"]=None;tr["test_missing_pct"]=None
    if te is not None:
        k=te[fields+["observed","missing","missing_rate"]].copy()
        k=k.rename(columns={"observed":"test_observed","missing":"test_missing","missing_rate":"test_missing_rate"})
        nt=pop.get("test_rows")
        if nt is not None and ((pd.to_numeric(k.test_observed,errors="coerce")+pd.to_numeric(k.test_missing,errors="coerce"))!=nt).any():
            e.issue("Test dictionary row totals disagree with Test population")
        if set(map(tuple,tr[fields].to_numpy()))!=set(map(tuple,k[fields].to_numpy())):
            e.issue("Train/Test dictionary feature sets differ")
        tr=tr.drop(columns=["test_observed","test_missing_pct"]).merge(k,on=fields,how="left",validate="one_to_one")
        tr["test_missing_pct"]=100*pd.to_numeric(tr.test_missing_rate,errors="coerce")
    if a["dataset"] is not None:
        reported=a["dataset"];reported=reported[reported.split.astype(str).str.lower()=="train"]
        for m in MODS:
            r=reported[reported.modality.astype(str).str.lower()==m]
            if len(r)!=1 or int(r.features.iloc[0])!=int((tr.modality==m).sum()):
                e.issue("Dictionary count disagrees with dataset_summary for "+m)
    return tr


def duplicate_list(a):
    rows=[]
    n=a["numeric_duplicates"]
    if n is not None:
        # numeric_analysis_review uses feature_a/feature_b (or a/b in older runs).
        pair=next((p for p in [("feature_a","feature_b"),("a","b"),("feature1","feature2"),("feature_i","feature_j")] if all(c in n for c in p)),None)
        if pair:
            for _,r in n.iterrows():
                if "exact_duplicate_train" in n and not truth(r.exact_duplicate_train):continue
                rows.append(dict(modality="numeric",feature_a=r[pair[0]],feature_b=r[pair[1]],
                    relationship="EXACT_TRAIN",scope="Full labeled Train only",
                    action="REVERIFY_FIT_FOLD_BEFORE_DEDUP"))
    c=a["cat_equiv"]
    if c is not None:
        for _,r in c.iterrows():
            lit=truth(r.get("exact_literal_train_test",False))
            bij=truth(r.get("bijection_train_test",False))
            lit_tr=truth(r.get("exact_literal_train",False))
            bij_tr=truth(r.get("bijection_train",False))
            sm=truth(r.same_missing_train)
            if lit:rel="EXACT_LITERAL_TRAIN_TEST"
            elif bij:rel="BIJECTION_TRAIN_TEST"
            elif lit_tr:rel="EXACT_LITERAL_TRAIN"
            elif bij_tr:rel="BIJECTION_TRAIN"
            elif sm:rel="SAME_MISSING_MASK_ONLY"
            else:continue
            rows.append(dict(modality="categorical",feature_a=r.feature_a,feature_b=r.feature_b,
                relationship=rel,scope="Prior EDA; Test is diagnostic only",
                action="REVERIFY_FIT_FOLD; DO_NOT_DROP_FROM_MASK_ALONE"))
    return rows


def feature_decisions(a,df,duplicates,args):
    cross=a["cross_summary"] or {}
    nf=set(cross.get("numeric_features",[]))
    cf=set(cross.get("categorical_features",[]))
    dfocus=set(cross.get("date_features",[]))
    sig={r.combination:r for r in a["cross_single"].itertuples()} if a["cross_single"] is not None else {}
    avail={str(r.feature):r.availability_status for r in a["leak_availability"].itertuples()} if a["leak_availability"] is not None else {}
    dup={}
    for r in duplicates:
        # A shared mask alone is not evidence of redundant observed values.
        for k,other in [(r["feature_a"],r["feature_b"]),(r["feature_b"],r["feature_a"])]:
            dup.setdefault((r["modality"],str(k)),[]).append(str(other)+":"+r["relationship"])
    miss={}
    for m in MODS:
        d=a["missing_"+m]
        if d is not None:
            miss.update({(m,str(r.name)):r.missing_difference_pp for r in d.itertuples()})
    raw=[]
    for _,r in df.iterrows():
        f,m=str(r.feature),str(r.modality)
        obs=num(r.train_observed);mp=num(r.train_missing_pct)
        cp=num(r.get("cardinality"))
        capped=truth(r.get("cardinality_capped",False))
        constant=(m=="categorical" and cp==1 and not capped) or (m!="categorical" and truth(r.get("constant_observed",False)))
        station=RAW_FEATURE.match(f)
        station=station.group(1) if station else ""
        focus=f in (nf|cf)
        priority="FOCUS_REVIEW" if focus or station in ["L3_S32","L1_S24","L1_S25"] else "STANDARD"
        tags=[]
        if obs==0:tags.append("FULL_TRAIN_EMPTY")
        if constant and obs and obs>0:tags.append("CONSTANT_OBSERVED")
        if mp is not None and mp>=args.sparse_pct:tags.append("HIGH_MISSING")
        if obs is not None and 0<obs<args.min_observed:tags.append("LOW_OBSERVED_SUPPORT")
        if dup.get((m,f)):tags.append("PAIR_REVIEW")
        if station=="L3_S32":tags.append("S32_AVAILABILITY_UNVERIFIED")
        if m=="date":tags.append("AS_OF_TIMESTAMP_REQUIRED")
        if focus:tags.append("PRIOR_FOCUS_SELECTED")
        # This is a REVIEW queue, not a drop/keep decision for future folds.
        if obs==0:action="RECHECK_EMPTY_ON_FIT; NO_VALUE_SIGNAL_IN_FULL_TRAIN"
        elif station=="L3_S32":action="QUARANTINE_UNTIL_PREDICTION_HORIZON_VERIFIED"
        elif m=="date":action="DERIVE_AS_OF_DATE_FEATURES; REVIEW_RAW_TIME"
        elif constant:action="REVIEW_VALUE_CONSTANT; PRESERVE_MISSING_MASK"
        elif mp is not None and mp>=args.sparse_pct:action="SPARSE_REVIEW; PRESERVE_PRESENCE_IF_AVAILABLE"
        elif dup.get((m,f)):action="REVERIFY_DUPLICATE_ON_FIT_FOLD"
        else:action="CANDIDATE_KEEP; FIT_FOLD_VALIDATION_REQUIRED"
        # Test statistics are diagnostic only, never used in the action logic.
        s=sig.get(f)
        raw.append(dict(feature=f,modality=m,station=station,feature_kind="RAW",priority=priority,
            advisory_action=action,risk_tags=";".join(tags),train_observed=obs,train_missing_pct=mp,
            test_observed=num(r.get("test_observed")),test_missing_pct=num(r.get("test_missing_pct")),
            observed_constant_full_train=constant,missing_difference_pp=num(miss.get((m,f))),
            prior_late_ap=num(getattr(s,"late_ap",None)),prior_late_ap_gain_over_missing=num(getattr(s,"late_ap_gain_over_missing",None)),
            equivalence_candidates=";".join(dup.get((m,f),[])),availability_status=avail.get(f,"UNVERIFIED_EVENT_MAPPING"),
            source="Train/Test data dictionary; prior numeric/categorical pair and cross/leakage audits"))
    # If the raw dictionary is absent, avoid inventing raw support counts.
    if not raw:
        for f in sorted(nf|cf):
            m="numeric" if f in nf else "categorical"
            s=sig.get(f)
            raw.append(dict(feature=f,modality=m,station=f.rsplit("_",1)[0],feature_kind="FOCUS_ONLY",
                priority="FOCUS_REVIEW",advisory_action="VERIFY_AVAILABILITY_AND_FIT_FOLD",
                risk_tags="RAW_DICTIONARY_MISSING",prior_late_ap=num(getattr(s,"late_ap",None)),
                availability_status=avail.get(f,"UNVERIFIED_EVENT_MAPPING"),source="cross_modality_analysis/00_summary.json"))
    for f in sorted(dfocus):
        s=sig.get(f)
        raw.append(dict(feature=f,modality="date",station=re.match(r"L\d+_S\d+",f).group() if re.match(r"L\d+_S\d+",f) else "",
            feature_kind="DERIVED_FOCUS",priority="FOCUS_REVIEW",advisory_action="VERIFY_AS_OF_AVAILABLE_BEFORE_USE",
            risk_tags="POTENTIAL_FUTURE_INFORMATION",prior_late_ap=num(getattr(s,"late_ap",None)),
            prior_late_ap_gain_over_missing=num(getattr(s,"late_ap_gain_over_missing",None)),
            availability_status=avail.get(f,"UNVERIFIED"),source="cross-modality and availability inventory"))
    for f,status,act in [
        ("Id","IDENTIFIER","JOIN_ONLY_BY_DEFAULT"),
        ("Response","TARGET","LABEL_ONLY_NEVER_INPUT"),
        ("product_last","FUTURE_FULL_ROUTE_AGGREGATE","EXCLUDE_FROM_EARLY_PREDICTION"),
        ("product_total_span","FUTURE_FULL_ROUTE_AGGREGATE","EXCLUDE_FROM_EARLY_PREDICTION"),
        ("product_first","TIME_ANCHOR","SPLIT_AND_AS_OF_ANCHOR; VERIFY_AVAILABILITY"),
        ("full_route_missing_flags","FUTURE_ROUTE_PROXY","DO_NOT_USE_FOR_EARLY_PREDICTION"),
        ("target_encoding","LABEL_DEPENDENT_TRANSFORM","FIT_WITHIN_TRAIN_FOLDS_ONLY"),
    ]:
        raw.append(dict(feature=f,modality="control",feature_kind="CONTROL",priority="GUARDRAIL",
            advisory_action=act,risk_tags=status,availability_status=avail.get(f,status),source="Data Leakage audit + proposed preparation rules"))
    return pd.DataFrame(raw)


def model_table(a,e):
    # Prefer full 24-row CSV. Summary fallback contains only 12 selected rows.
    m=a["leak_models"]
    if m is not None:
        m=m.copy()
        if m.duplicated(["protocol","scenario"]).any():
            e.issue("Model diagnostic has duplicate protocol/scenario rows")
        for col in ["ap","precision_at_budget","recall_at_budget"]:
            if not pd.to_numeric(m[col],errors="coerce").between(0,1).all():
                e.issue("Invalid model metric: "+col)
        if (a["leak_summary"] or {}).get("model_runs")!=len(m):
            e.issue("Model CSV row count differs from leakage summary")
        short=pd.DataFrame((a["leak_summary"] or {}).get("model_comparison",[]))
        if not short.empty:
            chk=short.merge(m,on=["protocol","scenario"],how="left",suffixes=("_json","_csv"),validate="one_to_one") if not m.duplicated(["protocol","scenario"]).any() else pd.DataFrame()
            if not chk.empty and (chk.ap_csv.isna().any() or ((chk.ap_json-chk.ap_csv).abs()>1e-10).any()):e.issue("Model AP differs between CSV and JSON")
        m["source"]="05_model_split_ablation.csv"
    else:
        m=pd.DataFrame((a["leak_summary"] or {}).get("model_comparison",[]))
        if not m.empty:m["source"]="00_summary.json (selected scenarios only)"
    return m


def preparation_plan():
    return [
        (1,"Freeze prediction definition","Define scoring point and label-available event. Candidate offline final inspection; no assumed F3854 semantics.","Process metadata or explicit documented limitation","REQUIRED_BEFORE_DEPLOYMENT"),
        (2,"Split before transformations","Order by earliest Date. Reserve late validation and later untouched final labeled holdout if possible; purge fit rows whose last recorded Date reaches boundary; check actual label arrival separately.","Id-disjoint split manifest; label availability check","REQUIRED"),
        (3,"Handle missing dates","Keep undated products in separate review cohort. Do not silently label as normal or delete from source.","Report undated row/defect counts","REQUIRED"),
        (4,"Missing handling","Distinguish zero and NaN; preserve fit-available missing masks; use tree-native missing support or fold-fitted imputation; no global mean fill.","Missing masks before imputation; fold-only statistics","REQUIRED"),
        (5,"Numeric preprocessing","Check empty/constant/low support within fit fold; do not auto-drop sparse informative features. Reverify exact duplicates per fit fold. Use robust scaling only for models that need it.","Audit before/after feature counts and duplicate decisions","REQUIRED"),
        (6,"Categorical encoding","Separate missing and unknown; code nominal categories; fit rare grouping/vocab on fit fold only. No arbitrary ordinal assumptions or label self-inclusion.","Unknown-rate audit; fold-safe encoder","REQUIRED"),
        (7,"Target encoding (optional)","For chronological evaluation use expanding/purged earlier-fold labels, smoothing, global-prior fallback. Never fit on validation/test; avoid unique Id encoding.","Unit test for own-label and future-label exclusion","OPTIONAL"),
        (8,"Date and flow engineering","Create as-of event counts, presence, elapsed times, supported station gaps, route prefixes. No full-route summaries at earlier horizons; simultaneous timestamps treated as tied groups.","Synthetic as-of tests; process availability metadata","REQUIRED"),
        (9,"S32 ablation and quarantine","Compare all-feature vs no-S32 and S32-only. Do not automatically retain/drop F3854/F3851/F3850/D3852 until prediction-time availability is reviewed.","Same validation rows and same budget in ablation","REQUIRED"),
        (10,"Class imbalance","Measure fold prevalence; compare class weights and unweighted baseline; resampling only inside fit fold (if used). Do not balance validation/test.","Natural validation prevalence preserved","REQUIRED"),
        (11,"Evaluation protocol","Use AP, AP lift, precision/recall/F1 at fixed inspection budget, number of true defects captured; report uncertainty and time-window stability.","Threshold/budget chosen before final evaluation","REQUIRED"),
        (12,"Reproducibility and memory","Record source fingerprints, split IDs, fit-only transformations and seeds. CSV/NPZ or available safe storage; chunk reads.","Deterministic tests, no full raw CSV load required for review","REQUIRED"),
    ]


def findings(a,pop,models,decisions,duplicates):
    rows=[]
    def add(area,metric,value,unit,src,classification="DESCRIPTIVE",note=""):
        if value is not None:
            rows.append(dict(area=area,metric=metric,value=value,unit=unit,source=src,
                evidence_type=classification,qualification=note))
    for key in ["train_rows","test_rows","train_defects","baseline_pct"]:
        add("Dataset",key,pop.get(key),"%" if key.endswith("pct") else "count","Population cross-check")
    if a["dataset"] is not None:
        d=a["dataset"]
        for r in d.itertuples():
            add("Missing",f"{r.split}_{r.modality}_missing",100*float(r.missing_rate),"%","dataset_summary.csv")
    if a["stations"] is not None:
        q=a["stations"];q=q[q.Station=="L3_S32"]
        if len(q)==1:
            r=q.iloc[0]
            for k,u in [("Products","count"),("Defects","count"),("DefectRate","%")]:
                add("Station","S32_"+k,r[k],u,"station_analysis/03_station_summary.csv",note="Date-observed station group; not proof of physical visit")
    n=(a["numeric_review"] or {}).get("verification",{})
    if isinstance(n,dict):
        add("Numeric","exact_duplicate_pairs_train",n.get("exact_duplicate_pairs_train"),"pairs","numeric review summary",note="Train only; not independent duplicate groups; no automatic removal")
        add("Numeric","pairs_verified",n.get("pairs_verified"),"pairs","numeric review summary")
    c=a["cat_summary"] or {}
    for k in ["features","all_missing_train","one_value_train","multiple_values_train","unseen_feature_category_pairs"]:
        add("Categorical",k,c.get(k),"count","categorical summary",note="Full-Train descriptive statistics; Test unknowns diagnostic")
    da=a["date_summary"] or {}
    for k in ["date_features","date_stations","train_no_finite_date","actual_time_bins"]:
        add("Date",k,da.get(k),"count","date summary",note="Anonymous Date units")
    cm=a["cross_summary"] or {}
    for k in ["singles","pairs","triples","supported_dev_groups","early_baseline_pct","late_baseline_pct"]:
        add("Cross-Modality",k,cm.get(k),"%" if k.endswith("pct") else "count","cross modality summary","EXPLORATORY",note="Prior full-Train EDA selected focus features")
    for key,metric in [("cross_pair","best_pair_ap_gain"),("cross_triple","best_triple_ap_gain")]:
        d=a[key]
        if d is not None and not d.empty:
            d=d.dropna(subset=["late_ap_gain_over_reference"])
            if len(d):
                r=d.loc[d.late_ap_gain_over_reference.idxmax()]
                add("Cross-Modality",metric,float(r.late_ap_gain_over_reference),"AP difference",key,"EXPLORATORY",str(r.combination)+"; early-selected reference")
    lk=a["leak_summary"] or {}
    for k in ["model_runs","early_products_crossing_cutoff","crossing_defects","purged_early_rows","undated_rows","undated_defects","train_test_id_overlap","id_first_date_spearman"]:
        add("Leakage",k,lk.get(k),"correlation" if k.endswith("spearman") else "count","data leakage summary","EXPLORATORY" if k.endswith("spearman") else "DESCRIPTIVE")
    add("Leakage","semantic_leakage_confirmation",lk.get("confirmed_leakage_from_bosch_semantics"),"status","data leakage summary","UNRESOLVED","Anonymized features cannot prove operational availability")
    if not models.empty:
        for r in models.itertuples():
            if r.protocol=="temporal_purged" and r.scenario in ["full_focus","S32_only","without_S32","missing_only"]:
                add("Ablation",r.scenario+"_AP",r.ap,"AP",r.source,"EXPLORATORY","Same late validation cohort; fixed diagnostic model")
    return pd.DataFrame(rows)


def make_report(a,pop,stages,decisions,duplicates,models,finds,plan,status,e,snap):
    s=a["cross_summary"] or {};l=a["leak_summary"] or {}
    d=a["dataset"];v=a["stations"];line=a["lines"]
    parts=["# TỔNG KẾT EDA — BOSCH PRODUCTION LINE","",
        f"**Trạng thái tổng hợp:** {status}",
        f"**Snapshot EDA nền:** `{e.rel(snap)}`",
        "",
        "> Báo cáo đọc từ các CSV/JSON kết quả đã có. Không đọc dữ liệu thô, không huấn luyện lại, không xóa cột. "
        "Các kết quả thống kê toàn Train và mô hình kiểm chứng đã dùng EDA chọn đặc trưng trước đó; chưa phải kiểm định độc lập. "
        "Không khẳng định nguyên nhân lỗi hoặc kết luận leakage nghiệp vụ chỉ từ liên hệ thống kê.","",
        "## 1. Tổng quan và tình trạng dữ liệu",
        f"- Train: {whole(pop.get('train_rows'))} sản phẩm, {whole(pop.get('train_defects'))} lỗi.",
        f"- Test không nhãn: {whole(pop.get('test_rows'))} sản phẩm.",
        f"- Baseline lỗi Train: {fmt(pop.get('baseline_pct'),6)}%.",
        ""]
    if d is not None:
        rows=[dict(Tập=r.split,Loại=r.modality,Số_cột=whole(r.features),
                   Missing_pct=fmt(100*r.missing_rate,4),ID_trùng=whole(getattr(r,"duplicate_ids",None))) for r in d.itertuples()]
        parts.append(mdtable(rows,["Tập","Loại","Số_cột","Missing_pct","ID_trùng"]))
        parts.extend(["","Missing rate là phần trăm ô thiếu; không được đánh đồng với số sản phẩm thiếu. Không thay NaN bằng 0 mặc định.",""])
    else:parts.extend(["Chưa có dataset_summary hợp lệ trong snapshot.",""])
    if a["missing_class"] is not None:
        t=a["missing_class"]
        parts.extend(["### Missing theo nhãn (mô tả)",
            mdtable([dict(Loại=r.data_type,Response=r.Response,Missing_pct=fmt(r.missing_rate_pct)) for r in t.itertuples()],["Loại","Response","Missing_pct"]),""])
    parts.append("## 2. Line, Station và Production Flow")
    if line is not None:
        parts.extend([mdtable([dict(Line=r.line,Sản_phẩm=whole(r.products),Lỗi=whole(r.defects),Tỷ_lệ_lỗi_pct=fmt(r.defect_rate_pct)) for r in line.itertuples()],
                              ["Line","Sản_phẩm","Lỗi","Tỷ_lệ_lỗi_pct"]),""])
    if v is not None:
        t=v[v.Station.isin(["L1_S24","L1_S25","L3_S32","L3_S33","L3_S34"])]
        parts.extend([mdtable([dict(Station=r.Station,Sản_phẩm=whole(r.Products),Lỗi=whole(r.Defects),Tỷ_lệ_lỗi_pct=fmt(r.DefectRate)) for r in t.itertuples()],
                              ["Station","Sản_phẩm","Lỗi","Tỷ_lệ_lỗi_pct"]),""])
    if a["line_routes"] is not None:
        t=a["line_routes"].nlargest(5,"products")
        parts.extend(["### Route theo độ phủ",mdtable([dict(Route=r.route,Sản_phẩm=whole(r.products),Lỗi=whole(r.defects),Tỷ_lệ_lỗi_pct=fmt(r.defect_rate_pct)) for r in t.itertuples()],["Route","Sản_phẩm","Lỗi","Tỷ_lệ_lỗi_pct"]),""])
    if a["routes"] is not None:
        t=a["routes"];t=t[(t.products>=100)&(t.defects>=10)].nlargest(5,"defect_rate_pct")
        if not t.empty:
            parts.extend(["### Route rủi ro cao có hỗ trợ (mô tả toàn Train; n≥100 và lỗi≥10)",mdtable([dict(Route=r.route,Sản_phẩm=whole(r.products),Lỗi=whole(r.defects),Tỷ_lệ_lỗi_pct=fmt(r.defect_rate_pct)) for r in t.itertuples()],["Route","Sản_phẩm","Lỗi","Tỷ_lệ_lỗi_pct"]),""])
    parts.extend(["Trạm và line có thể chồng lấn. Timestamp đồng thời là nhóm tie, không tự ép thứ tự vật lý. Route/last station toàn hành trình chưa được phép dùng để dự đoán sớm.","",
        "## 3. Numeric, Categorical và Date"])
    for area in ["Numeric","Categorical","Date"]:
        q=finds[finds.area==area] if not finds.empty else pd.DataFrame()
        parts.append("### "+area)
        if not q.empty:
            parts.extend([mdtable([dict(Chỉ_số=r.metric,Giá_trị=r.value,Đơn_vị=r.unit) for r in q.itertuples()],["Chỉ_số","Giá_trị","Đơn_vị"]),""])
        else:parts.extend(["Chưa có đủ bằng chứng tổng hợp.",""])
    # Show actually observed groups, not merely identical marginal scores.
    for key,label,rate,desc in [
        ("cat_risk","category","defect_rate_pct","Nhóm categorical S32 (giá trị quan sát)"),
        ("date_risk","delay_bin","rate_pct","Nhóm relative Date"),
    ]:
        t=a[key]
        if t is None or t.empty:continue
        t=t[(t.train_count>=100)&(t.defects>=10)]
        if key=="cat_risk" and "is_missing" in t:t=t[~t.is_missing.map(truth)]
        t=t.nlargest(5,rate)
        if not t.empty:
            parts.extend(["### "+desc+" — mô tả, n≥100 và lỗi≥10",
                mdtable([dict(Feature=r["feature"],Mode=r.get("mode","category"),Nhóm=r[label],
                    Sản_phẩm=whole(r["train_count"]),Lỗi=whole(r["defects"]),Tỷ_lệ_lỗi_pct=fmt(r[rate],4))
                    for _,r in t.iterrows()],["Feature","Mode","Nhóm","Sản_phẩm","Lỗi","Tỷ_lệ_lỗi_pct"]),""])
    if a["leak_horizon"] is not None:
        t=a["leak_horizon"]
        parts.extend(["### Mốc thời gian — độ phủ S32 D3852",
            mdtable([dict(Date_units=fmt(r.horizon_date_units,2),
                S32_còn_ở_tương_lai_pct=fmt(r.s32_future_share_observed_pct,3)) for r in t.itertuples()],
                ["Date_units","S32_còn_ở_tương_lai_pct"]),
            "Mẫu số: sản phẩm có D3852 quan sát được. Đây là độ phủ hồi cứu, không xác nhận thời điểm biết F3854/F3850.",""])
    parts.extend(["- Numeric: kiểm tra cột hằng trên phần quan sát, độ thưa, tương quan và trùng giá trị/mask; mọi loại bỏ phải tái kiểm chứng trong fit fold.",
        "- Categorical: mã là nominal; xử lý missing/unknown/rare bằng vocab fit-only; cột một giá trị quan sát vẫn có thể mang tín hiệu presence.",
        "- Date: timestamp ẩn danh; khoảng giữa các bản ghi không chắc là thời gian chờ. Chỉ dùng các sự kiện đã có ở thời điểm dự đoán.","",
        "## 4. Cross-Modality và Data Leakage",
        f"- Focus: {whole(s.get('singles'))} thuộc tính, {whole(s.get('pairs'))} cặp, {whole(s.get('triples'))} bộ ba. Nhóm đủ support Early: {whole(s.get('supported_dev_groups'))}.",
        f"- Early baseline {fmt(s.get('early_baseline_pct'),6)}%; Late baseline {fmt(s.get('late_baseline_pct'),6)}%.",
        f"- Mốc Date: {fmt(l.get('cutoff'),6)}; sản phẩm giao thoa: {whole(l.get('early_products_crossing_cutoff'))}, lỗi trong nhóm: {whole(l.get('crossing_defects'))}.",
        f"- Early sau purge: {whole(l.get('purged_early_rows'))}; Late: {whole(l.get('late_rows'))}; không Date: {whole(l.get('undated_rows'))} sản phẩm / {whole(l.get('undated_defects'))} lỗi.",
        f"- Số lượt model kiểm chứng: {whole(l.get('model_runs'))}; xác nhận leakage nghiệp vụ: {l.get('confirmed_leakage_from_bosch_semantics','N/A')}.",""])
    if any(a[k] is not None for k in ("cross_single","cross_pair","cross_triple")):
        for key,title in [("cross_single","Đơn"),("cross_pair","Cặp"),("cross_triple","Bộ ba")]:
            t=a[key]
            if t is None or t.empty:continue
            col="late_ap" if key=="cross_single" else "late_ap_gain_over_reference"
            t=t.nlargest(5,col)
            parts.extend(["### "+title+" nổi bật (khám phá)",mdtable([dict(Đặc_trưng=r["combination"],Late_AP=fmt(r["late_ap"],7),Chỉ_số_xếp_hạng=fmt(r[col],7)) for _,r in t.iterrows()],["Đặc_trưng","Late_AP","Chỉ_số_xếp_hạng"]),""])
    if not models.empty:
        parts.extend(["### Mô hình kiểm chứng — ngân sách kiểm tra "+fmt(100*float(l.get("inspection_budget",.01)),2)+"%",
            mdtable([dict(Split=r.protocol,Scenario=r.scenario,AP=fmt(r.ap,6),AP_lift=fmt(r.ap_lift,3),
                Precision_pct=fmt(100*r.precision_at_budget,3),Recall_pct=fmt(100*r.recall_at_budget,3),Lỗi=whole(getattr(r,"detected_defects",None))) for r in models.itertuples()],
                ["Split","Scenario","AP","AP_lift","Precision_pct","Recall_pct","Lỗi"]),""])
    parts.extend(["Random Split và Temporal Split khác cohort và prevalence; AP Lift giúp tham chiếu prevalence nhưng không chứng minh leakage. "
        "So sánh S32/full/no-S32 trên cùng Late cohort là ablation mô tả, không chứng minh nguyên nhân. "
        "Purging dùng last recorded Date làm proxy; thời điểm biết Response vẫn chưa xác minh.","",
        "## 5. Feature decision queue (KHÔNG phải danh sách tự động giữ/xóa)",
        f"- Tổng dòng danh sách: {len(decisions):,} (raw, derived focus và control).",
        f"- Quan hệ cặp cần rà soát: {len(duplicates):,}. Cùng mask không đồng nghĩa trùng giá trị.",
        ""])
    if not decisions.empty:
        count=decisions.groupby(["feature_kind","advisory_action"]).size().reset_index(name="count")
        parts.extend([mdtable([dict(Nhóm=r.feature_kind,Hành_động=r.advisory_action,Số_lượng=r.count) for r in count.itertuples()],["Nhóm","Hành_động","Số_lượng"]),""])
    parts.extend(["Đề xuất giữ S32 trong nhóm thử nghiệm ngoại tuyến và tạo biến thể không S32; chưa cho phép sử dụng trong dự đoán thực khi chưa xác minh thời điểm có thông tin. "
        "Id là khóa ghép, Response là nhãn. Thống kê Test chỉ mô tả drift/unknown, không dùng chọn cột.","",
        "## 6. Kế hoạch Data Preparation & Feature Engineering",
        mdtable([dict(Bước=i,Tác_vụ=task,Thực_hiện=action,Nghiệm_thu=check) for i,task,action,check,_ in plan],["Bước","Tác_vụ","Thực_hiện","Nghiệm_thu"]),"",
        "## 7. Trạng thái minh chứng",
        mdtable([dict(Bước=r["stage"],Nội_dung=r["name"],Trạng_thái=r["status"],Thiếu=r["missing_keys"]) for r in stages],["Bước","Nội_dung","Trạng_thái","Thiếu"]),""])
    if e.issues:
        parts.append("### Cảnh báo tính nhất quán")
        parts.extend("- "+i for i in e.issues)
        parts.append("")
    parts.extend(["## 8. Kết luận và giới hạn",
        "Có thể chuyển sang xây dựng pipeline tiền xử lý thử nghiệm sau khi báo cáo minh chứng đầy đủ. "
        "Chưa có tuyên bố production-ready: prediction horizon, label availability, chronology-aware transforms và tập đánh giá độc lập vẫn phải được chốt. "
        "Không sử dụng trực tiếp tập Late đã được xem nhiều lần làm final test độc lập; cần giữ mốc đánh giá mới hoặc báo rõ giới hạn.","",
        "Chi tiết nguồn, SHA-256, trạng thái và các bảng quyết định nằm trong các CSV cùng thư mục.",""])
    return "\n".join(parts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--results-dir",type=Path,default=None,help="Override results/data_understanding")
    p.add_argument("--snapshot",type=Path,default=None,help="Earlier EDA snapshot directory")
    p.add_argument("--sparse-pct",type=float,default=99.0)
    p.add_argument("--min-observed",type=int,default=100)
    p.add_argument("--strict",action="store_true",help="Exit 2 if any stage lacks evidence or counts conflict")
    args=p.parse_args()
    if not 0<=args.sparse_pct<=100 or args.min_observed<1:p.error("Invalid advisory review thresholds")
    start=time.time()
    base=(args.results_dir or args.root/"results/data_understanding").resolve()
    if not base.is_dir():raise FileNotFoundError(str(base))
    out=base/"eda_final_conclusion";out.mkdir(exist_ok=True)
    (out/"00_summary.json").unlink(missing_ok=True)
    snap=snapshot_dir(base,args.snapshot)
    log("Reading report snapshot: "+str(snap))
    e=Evidence(base);a=load_inputs(base,snap,e)
    pop=identity(a,e);stages=stage_status(a)
    dictionary=combine_dictionary(a,pop,e)
    dup=duplicate_list(a)
    if a["numeric_duplicates"] is not None and len(a["numeric_duplicates"]) and not any(r["modality"]=="numeric" for r in dup):
        e.issue("Numeric duplicate table present but pair schema unsupported; review manually")
    nv=(a["numeric_review"] or {}).get("verification",{})
    if isinstance(nv,dict):
        for key,summary_key in [("numeric_duplicates","exact_duplicate_pairs_train"),("numeric_bins","bins_verified")]:
            if a[key] is not None and nv.get(summary_key) is not None and len(a[key])!=nv[summary_key]:
                e.issue(key+" count differs from numeric review summary")
    for key,summary_key in [("cross_single","singles"),("cross_pair","pairs"),("cross_triple","triples")]:
        expected=(a["cross_summary"] or {}).get(summary_key)
        if expected is not None and a[key] is not None and len(a[key])!=expected:
            e.issue(key+" count differs from cross-modality summary")
    decisions=feature_decisions(a,dictionary,dup,args)
    models=model_table(a,e)
    finds=findings(a,pop,models,decisions,dup)
    plan=preparation_plan()
    passed=sum(r["status"]=="EVIDENCE_PRESENT" for r in stages)
    invalid=sum(r["status"]=="INVALID" for r in e.records)
    status="DONE" if passed==len(STAGES) and not e.issues and not invalid else "PARTIAL_REVIEW_REQUIRED"
    write_csv(out,"01_stage_status",stages)
    write_csv(out,"02_data_overview",a["dataset"] if a["dataset"] is not None else [],["split","modality","rows","features","missing_rate"])
    write_csv(out,"03_feature_decisions",decisions)
    write_csv(out,"04_duplicate_candidates",dup,["modality","feature_a","feature_b","relationship","scope","action"])
    write_csv(out,"05_diagnostic_models",models if not models.empty else [],["protocol","scenario","ap","ap_lift","precision_at_budget","recall_at_budget"])
    write_csv(out,"06_eda_findings",finds if not finds.empty else [],["area","metric","value","unit","source","evidence_type","qualification"])
    write_csv(out,"07_preparation_plan",plan,["step","task","implementation","acceptance","priority"])
    write_csv(out,"08_source_manifest",e.records)
    # Data-preparation hypotheses, not preselected final model inputs.
    plan_sets=[
        dict(set_name="baseline_eligible",definition="All fit-eligible, as-of safe features; exclude Id and Response",purpose="General baseline"),
        dict(set_name="without_S32",definition="baseline_eligible excluding L3_S32 and S32-derived route indicators",purpose="Leakage sensitivity"),
        dict(set_name="S32_only_diagnostic",definition="S32 focus only; not approved for deployment",purpose="Ablation comparison"),
        dict(set_name="presence_only",definition="As-of missing/presence indicators, not future final-route masks",purpose="Missingness baseline"),
        dict(set_name="early_horizon",definition="Features independently verified available before scoring point; no full-route aggregates",purpose="Early prediction"),
    ]
    write_csv(out,"09_candidate_feature_sets",plan_sets)
    report=make_report(a,pop,stages,decisions,dup,models,finds,plan,status,e,snap)
    write_text(out/"EDA_FINAL_CONCLUSION.md",report)
    summary=dict(status=status,**pop,
        snapshot=e.rel(snap),stages_with_evidence=int(passed),stages_expected=len(STAGES),
        raw_features=int((decisions.feature_kind=="RAW").sum()),feature_decision_rows=len(decisions),
        duplicate_candidate_pairs=len(dup),model_evidence_rows=len(models),
        source_files_read=sum(r["status"]=="OK" for r in e.records),
        source_files_missing=sum(r["status"]=="MISSING" for r in e.records),
        source_files_invalid=invalid,consistency_warnings=e.issues,
        automatic_feature_removal=False,raw_data_read=False,models_trained=False,
        semantic_leakage_status=(a["leak_summary"] or {}).get("confirmed_leakage_from_bosch_semantics","NOT_DETERMINED"),
        seconds=round(time.time()-start,2),
        notes=["EVIDENCE_PRESENT means required report files exist and match expected basic schemas, not scientific validation.",
               "Full Train-derived masks, thresholds and duplicate candidates are advisory only; fit each transform on its own training partition.",
               "Prediction horizon and label availability must be verified separately. No deployable pipeline was built."])
    write_text(out/"00_summary.json",json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False))
    log(f"{status}: {passed}/{len(STAGES)} prior stages with evidence; output {out}")
    print(json.dumps(summary,indent=2,ensure_ascii=False),flush=True)
    return 2 if args.strict and status!="DONE" else 0


if __name__=="__main__":
    raise SystemExit(main())
