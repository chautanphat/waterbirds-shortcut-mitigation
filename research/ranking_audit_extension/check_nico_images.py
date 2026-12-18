"""Check B2 availability and exact duplicates in the local Track 1 source. No extraction."""
from pathlib import Path
from zipfile import ZipFile
import os,io,hashlib,json
import pandas as pd
from PIL import Image
D=Path(__file__).resolve().parent
root=D.parents[1]
out=Path(os.environ.get('P0_OUTPUT',str(D/'p0_evidence')))
out.mkdir(exist_ok=True,parents=True)
with ZipFile(root/'revision_ot_diagnostics/incoming_zips/NICO_B2_P1_CE_results.zip') as z:
    mf=pd.read_csv(io.BytesIO(z.read('bundle/b2_manifest.csv')))
paths=set(mf.img_path)
assert len(paths)==len(mf)==7920
sha=lambda a:hashlib.sha256(a).hexdigest()
rows=[]
with ZipFile(root.parent/'track_1.zip') as z:
    shortlist=[(n,'/'.join(n.split('/')[-3:])) for n in z.namelist() if '/'.join(n.split('/')[-3:]) in paths]
    assert len(shortlist)==7920 and {p for n,p in shortlist}==paths
    names=mf.set_index('img_path')
    for n,p in shortlist:
        row=names.loc[p]
        b=z.read(n)
        with Image.open(io.BytesIO(b)) as im:
            rgb=im.convert("RGB")
            rows.append(dict(img_id=row.img_id,split=row.split_name,encoded=sha(b),
                       pixels=sha(str(rgb.size).encode()+rgb.tobytes())))
        if len(rows)%1500==0:print(len(rows),flush=True)
df=pd.DataFrame(rows).sort_values('img_id')
summary={}
for k in ('encoded','pixels'):
    count=df.groupby(k).split.nunique()
    multi=df[df[k].isin(count[count>1].index)]
    summary[k]=dict(unique=len(count),cross_split_keys=int((count>1).sum()),
                    cross_split_rows=len(multi),split_counts=multi.split.value_counts().to_dict(),
                    ordered_hash=sha(('\n'.join(df[k])).encode()))
    df[df.duplicated(k,keep=False)].to_csv(out/('nico_duplicate_'+k+'.csv'),index=False)
(out/'nico_image_checks.json').write_text(json.dumps(summary,indent=2))
print(summary)

