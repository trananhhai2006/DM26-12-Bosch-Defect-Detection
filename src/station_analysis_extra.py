"""Supplementary Bosch station EDA. Run with --help for input overrides."""
from pathlib import Path
import argparse
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/data_understanding/station_analysis'
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--base', type=Path, default=BASE)
p.add_argument('--products', type=Path, help='CSV containing Id, Response and station flags')
p.add_argument('--patterns', type=Path, help='Existing pattern mapping CSV')
p.add_argument('--time-column', default='timestamp_start')
p.add_argument('--min-support', type=int, default=100)
p.add_argument('--numeric', type=Path)
p.add_argument('--categorical', type=Path)
p.add_argument('--date', type=Path)
p.add_argument('--chunksize', type=int, default=1000)
a = p.parse_args()
OUT = a.base / 'extra'; OUT.mkdir(parents=True, exist_ok=True)
FIG = OUT / 'figures'; FIG.mkdir(exist_ok=True)
notes = []
def note(s):
    notes.append(s); print(s)
def save(df, name):
    df.to_csv(OUT / (name+'.csv'), index=False, encoding='utf-8-sig')
def norm(s): return re.sub(r'[^a-z0-9]', '', str(s).lower())
def col(cols, *names):
    d = {norm(c):c for c in cols}
    return next((d[norm(n)] for n in names if norm(n) in d), None)
def flag(c):
    m = re.fullmatch(r'(?:has_)?(L\d+_S\d+)(?:_observed|_present|_visited|_has)?', c, re.I)
    return m.group(1).upper() if m else None
def wilson(k,n):
    n=np.asarray(n,dtype=float); k=np.asarray(k,dtype=float)
    with np.errstate(divide='ignore',invalid='ignore'):
        q=k/n; z=1.95996398454; d=1+z*z/n
        mid=(q+z*z/(2*n))/d; h=z*np.sqrt(q*(1-q)/n+z*z/(4*n*n))/d
    return 100*np.maximum(0,mid-h),100*np.minimum(1,mid+h)
def metrics(df, baseline):
    df=df.copy(); df['rate_pct']=100*df.defects/df.products.replace(0,np.nan)
    df['lift']=df.rate_pct/baseline if baseline else np.nan
    df['ci_low'],df['ci_high']=wilson(df.defects,df.products)
    return df
def plot(df,label,name,title,top=25):
    d=df.dropna(subset=['rate_pct']).sort_values('rate_pct').tail(top)
    if d.empty:return
    fig,ax=plt.subplots(figsize=(11,max(4,len(d)*.38)))
    ax.barh(d[label].astype(str),d.rate_pct,color='steelblue')
    ax.errorbar(d.rate_pct,np.arange(len(d)),xerr=[(d.rate_pct-d.ci_low).clip(lower=0),(d.ci_high-d.rate_pct).clip(lower=0)],fmt='none',color='black',capsize=3)
    ax.axvline(baseline,color='red',ls='--',label='Baseline'); ax.legend(); ax.set_xlabel('Defect rate (%)'); ax.set_title(title)
    fig.tight_layout(); fig.savefig(FIG/(name+'.png'),dpi=150); plt.close(fig)
files=sorted(a.base.rglob('*.csv'))
files=[f for f in files if OUT not in f.parents]
headers={f:list(pd.read_csv(f,nrows=0).columns) for f in files}
if a.products is None and (a.base/'station_per_product.parquet').exists():
    a.products=a.base/'station_per_product.parquet'
if a.products is None:
    candidates=[f for f,c in headers.items() if col(c,'Id') and col(c,'Response') and sum(flag(x) is not None for x in c)>=52]
    if len(candidates)!=1: raise SystemExit(f'Use --products PATH. Candidates: {candidates}')
    a.products=candidates[0]
d=pd.read_parquet(a.products) if a.products.suffix.lower()=='.parquet' else pd.read_csv(a.products)
# Recover original pattern IDs without regenerating them.
if a.patterns is None and (a.base/'07_station_patterns.csv').exists():
    a.patterns=a.base/'07_station_patterns.csv'
if a.patterns and 'station_pattern_code' in d.columns:
    mapping=pd.read_csv(a.patterns,usecols=['station_pattern_code','PatternID'],dtype={'station_pattern_code':'uint64','PatternID':str})
    if not mapping.station_pattern_code.is_unique: raise ValueError('Duplicate pattern codes')
    d['PatternID']=d.station_pattern_code.map(mapping.set_index('station_pattern_code').PatternID)
if a.time_column not in d.columns:
    timefile=a.base.parent/'line_analysis'/'line_per_product.csv'
    if timefile.exists():
        t=pd.read_csv(timefile,usecols=['Id',a.time_column])
        d=d.merge(t,on='Id',how='left',validate='one_to_one')
        del t
idc=col(d.columns,'Id'); yc=col(d.columns,'Response')
if not idc or not yc or d[idc].isna().any() or d[idc].duplicated().any() or not d[yc].isin([0,1]).all(): raise ValueError('Invalid Id/Response')
y=d[yc].astype(int); baseline=100*y.mean(); flags={flag(c):c for c in d.columns if flag(c)}
if 'L3_S32' not in flags: raise ValueError('Missing L3_S32 flag')
note(f'Found {len(flags)} Date station flags')
M=pd.DataFrame(index=d.index)
for s,c in flags.items():
    v=d[c] if pd.api.types.is_numeric_dtype(d[c]) or pd.api.types.is_bool_dtype(d[c]) else d[c].astype(str).str.lower().map({'1':True,'1.0':True,'true':True,'0':False,'0.0':False,'false':False})
    if not v.isin([0,1]).all(): raise ValueError(f'Invalid binary flag: {c}')
    if v.isna().any():raise ValueError(f'Invalid binary flag: {c}')
    M[s]=v.astype(bool)
s32=M['L3_S32']; count=M.sum(axis=1); g12=count.eq(12)
def groups(masks):
    return metrics(pd.DataFrame([{'group':k,'products':int(m.sum()),'defects':int(y[m].sum())} for k,m in masks.items()]),baseline)
r=groups({'S32 observed':s32,'S32 not observed':~s32,'12 stations + S32':g12&s32,'12 stations without S32':g12&~s32,'Other counts + S32':~g12&s32,'Other counts without S32':~g12&~s32})
save(r,'21_s32_groups'); plot(r,'group','21_s32_groups','S32 and station count')
r=groups({s+' + S32':M[s]&s32 for s in M if s!='L3_S32'})
save(r,'22_s32_pairs'); plot(r[r.products>=a.min_support],'group','22_s32_pairs','Station pairs with S32')
pat=col(d.columns,'PatternId','Pattern','station_pattern','pattern_id')
if pat:
    if d[pat].isna().any():raise ValueError('Missing pattern IDs')
    r=metrics(d.groupby(pat)[yc].agg(products='size',defects='sum').reset_index().rename(columns={pat:'pattern'}),baseline)
    save(r,'23_pattern_wilson'); plot(r[r.products>=a.min_support],'pattern','23_pattern_wilson','Pattern risk with Wilson CI')
    rows=[]
    for code in ['P0432','P2845']:
        m=d[pat].astype(str).eq(code)
        if not m.any():note(f'{code}: not found');continue
        unique=M.loc[m].drop_duplicates()
        if len(unique)!=1:note(f'{code}: inconsistent station combinations');continue
        stations=unique.columns[unique.iloc[0]].tolist()
        rows.append({'pattern':code,'stations':';'.join(stations),'station_count':len(stations),'products':int(m.sum()),'defects':int(y[m].sum()),'has_S32':'L3_S32' in stations})
    if rows:
        rr=metrics(pd.DataFrame(rows),baseline);save(rr,'24_pattern_decode');plot(rr,'pattern','24_pattern_decode','Selected patterns')
else:
    note('Pattern IDs absent in product CSV; no IDs regenerated. Supply original per-product pattern IDs.')
    if a.patterns:
        t=pd.read_csv(a.patterns); pc=col(t.columns,'pattern','pattern_id','PatternId'); nc=col(t.columns,'products','count','n'); kc=col(t.columns,'defects','defect_count')
        if pc and nc and kc:
            rr=metrics(t.rename(columns={pc:'pattern',nc:'products',kc:'defects'}),baseline);save(rr,'23_pattern_wilson');save(rr[rr.pattern.astype(str).isin(['P0432','P2845'])],'24_pattern_decode');plot(rr[rr.products>=a.min_support],'pattern','23_pattern_wilson','Pattern risk')
        else:note('Pattern mapping schema unsupported; inspect columns.')
tc=col(d.columns,a.time_column)
if tc:
    t=pd.to_numeric(d[tc],errors='coerce'); valid=t.notna()&np.isfinite(t)
    if t[valid].nunique()>1:
        bins=pd.qcut(t[valid],10,duplicates='drop'); rows=[]
        masks={'All':pd.Series(True,index=d.index),'S32':s32,'S32 + 12':s32&g12}
        if pat:masks.update({c:d[pat].astype(str).eq(c) for c in ['P0432','P2845']})
        for i,b in enumerate(bins.cat.categories):
            idx=bins.index[bins.eq(b)]; m=d.index.isin(idx)
            for name,mask in masks.items():
                z=m&mask;rows.append({'bin':i+1,'interval':str(b),'group':name,'products':int(z.sum()),'defects':int(y[z].sum())})
        rr=metrics(pd.DataFrame(rows),baseline);save(rr,'25_temporal_risk')
        fig,ax=plt.subplots(figsize=(11,5))
        for name,g in rr.groupby('group'):
            ax.plot(g.bin,g.rate_pct.where(g.products>=a.min_support),marker='o',label=name)
        ax.legend();ax.set(xlabel='Chronological quantile bin',ylabel='Defect rate (%)');fig.tight_layout();fig.savefig(FIG/'25_temporal_risk.png',dpi=150);plt.close(fig)
    else:note('Insufficient distinct timestamps')
else:note('No timestamp column; temporal analysis skipped')
# Conditional missingness uses cached station flags as denominator, not raw non-null rows.
for kind,path in [('numeric',a.numeric),('categorical',a.categorical),('date',a.date)]:
    if path is None:note(f'{kind}: supply --{kind} RAW_CSV for conditional missingness');continue
    h=pd.read_csv(path,nrows=0).columns; groups_c={s:[c for c in h if c.startswith(s+'_')] for s in M}; lookup=M.copy();lookup.index=d[idc]
    totals={s:[0,0] for s in M};seen=set()
    for chunk in pd.read_csv(path,chunksize=a.chunksize):
        ids=chunk['Id'];
        if ids.duplicated().any() or any(i in seen for i in ids) or not ids.isin(lookup.index).all():raise ValueError(f'{kind}: invalid or unmatched IDs')
        seen.update(ids); observed=lookup.loc[ids].to_numpy()
        for j,(s,cs) in enumerate(groups_c.items()):
            if not cs:continue
            mask=observed[:,j];totals[s][0]+=int(chunk.loc[mask,cs].isna().sum().sum());totals[s][1]+=int(mask.sum())*len(cs)
    if len(seen)!=len(d):raise ValueError(f'{kind}: incomplete product coverage')
    rr=pd.DataFrame([{'station':s,'missing_cells':v[0],'eligible_cells':v[1],'missing_pct':100*v[0]/v[1] if v[1] else np.nan} for s,v in totals.items()]);save(rr,'26_missing_'+kind)
    q=rr.dropna().sort_values('missing_pct');fig,ax=plt.subplots(figsize=(10,13));ax.barh(q.station,q.missing_pct);ax.set_xlabel('Conditional missing (%)');fig.tight_layout();fig.savefig(FIG/('26_missing_'+kind+'.png'),dpi=150);plt.close(fig)
# Audit is a checklist, not proof of absence of leakage.
save(pd.DataFrame([{'feature':f,'status':'UNVERIFIED','requirement':req} for f,req in [('S32 observed','Confirm available before prediction cutoff'),('station_count','Count only stations observed before cutoff'),('station_pattern','Build only from pre-cutoff station flags'),('pattern_risk','Fit on past training labels only; chronological out-of-fold encoding'),('station timestamps','Exclude measurements recorded after cutoff'),('Response','Target only; never an input feature')]]),'27_leakage_audit')
note('Leakage audit requires a defined prediction cutoff and station event timestamps; not certified.')
(OUT/'run_report.txt').write_text('\n'.join(notes),encoding='utf-8')
print('Output:',OUT)
