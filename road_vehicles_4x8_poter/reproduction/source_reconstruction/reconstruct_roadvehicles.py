"""Audit frozen images, recover the locked split, or replay from source assets.

No command downloads a model or overwrites the reference dataset.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import tempfile
import zipfile
import numpy as np
import pandas as pd
from PIL import Image
import render_core as core

HERE=Path(__file__).resolve().parent

def safe(root,name):
    path=(root/name).resolve()
    if not path.is_relative_to(root.resolve()): raise ValueError('Path escapes source/output root')
    return path

def write_report(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2),encoding='utf-8')
    print(json.dumps(data,indent=2))

def split_audit(m,output):
    keys=['foreground_source_image_id','foreground_instance_id','background_source_id','output_sha256']
    for key in keys:
        if not m.groupby(key).split.nunique().eq(1).all(): raise ValueError('Cross-split source leakage: '+key)
    v=m[m.split.eq('val')].copy(); parent={int(i):int(i) for i in v.img_id}
    def find(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for key in keys:
        for _,g in v.groupby(key):
            ids=g.img_id.tolist()
            for i in ids:
                a,b=find(ids[0]),find(i); parent[max(a,b)]=min(a,b)
    v['component_key']=[find(i) for i in v.img_id]
    assignments=pd.read_csv(HERE/'validation_components.csv').set_index('component_key').pool
    if set(v.component_key)!=set(assignments.index): raise ValueError('Source components changed')
    v['pool']=v.component_key.map(assignments)
    v['ot_reference']=v.pool.eq('reference_pool')&v.group_role.eq('bias_conflicting')
    expected=pd.read_csv(HERE/'expected_validation_split.csv').set_index('img_id')
    actual=v.set_index('img_id').sort_index()
    assert actual[['group_id','pool','ot_reference']].equals(expected[['group_id','pool','ot_reference']].sort_index())
    assert len(actual[actual.pool.eq('selection')])==960 and actual.ot_reference.sum()==420
    assert actual[actual.pool.eq('selection')].groupby('group_id').size().eq(30).all()
    for key in keys:
        assert actual.groupby(key).pool.nunique().eq(1).all()
    actual[['group_id','component_key','pool','ot_reference']].to_csv(output,index=True,lineterminator='\n')
    return dict(components=len(assignments),val_select=960,val_ref=420,assignment='frozen component choices; graph rebuilt from source IDs',source_overlap=0)

def frozen(m,archive):
    errors=[]
    with zipfile.ZipFile(archive) as z:
        for r in m.itertuples():
            name='data/final_dataset/'+r.img_filename
            digest=hashlib.sha256(z.read(name)).hexdigest()
            if digest!=r.output_sha256: errors.append(int(r.img_id))
    return dict(checked=len(m),matched=len(m)-len(errors),mismatched_ids=errors)

def rng_audit(m):
    failures=[]
    for r in m.itertuples():
        rng=np.random.default_rng(r.seed)
        scale=round(float(rng.uniform(.35,.65)),4)
        rng.integers(-12,13); rng.integers(-4,5)
        lab=round(float(.35+rng.uniform(-.05,.05)),4)
        feather=round(float(rng.uniform(.5,1)),4)
        shadow=dict(opacity=round(float(rng.uniform(.32,.52)),4),blur_px=round(float(rng.uniform(2.5,5)),4),y_offset_px=int(rng.integers(0,3)))
        if not (scale==r.scale and lab==r.LAB_strength and feather==json.loads(r.alpha_parameters)['feather_px'] and shadow==json.loads(r.shadow_parameters)):
            failures.append(int(r.img_id))
    return dict(checked=len(m),matched=len(m)-len(failures),mismatched_ids=failures)

def inventory(m,source_root,matte_root):
    fg=m.foreground_member.unique(); bg=m.background_source_id.unique(); mattes=m.matte_member.unique()
    def count(root,names): return sum(safe(root,n).is_file() for n in names) if root else 0
    return dict(foreground_required=len(fg),foreground_found=count(source_root,fg),background_required=len(bg),background_found=count(source_root,bg),matte_required=len(mattes),matte_found=count(matte_root,mattes),original_model_revision='not recorded in archive',original_model_weight_hash='not recorded in archive')

def replay(m,args):
    if args.output.exists(): raise ValueError('Choose a new output directory')
    if not args.sources: raise ValueError('--sources is required')
    if not args.mattes and not args.model: raise ValueError('Provide --mattes or a local --model directory')
    subset=m if args.limit==0 else m.groupby(['split','group_id'],group_keys=False).head(args.limit)
    required=list(subset.background_source_id.unique())
    if not args.mattes: required+=list(subset.foreground_member.unique())
    missing=[n for n in required if not safe(args.sources,n).is_file()]
    if args.mattes: missing += [n for n in subset.matte_member.unique() if not safe(args.mattes,n).is_file()]
    if missing:
        write_report(args.report,dict(status='blocked_missing_inputs',missing_count=len(missing),examples=missing[:12],rendered=0))
        return 2
    if args.model and not args.model.is_dir(): raise ValueError('Model must be an existing local directory')
    args.output.mkdir(parents=True)
    predictor=core.BiRefNetMattePredictor(model_id=str(args.model.resolve()),device='cpu') if not args.mattes else None
    annotations={}; records=[]
    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        cache=Path(temp)
        for r in subset.itertuples():
            if args.mattes: matte=safe(args.mattes,r.matte_member)
            else:
                matte=safe(cache,r.matte_member)
                if not matte.exists():
                    label_name=str(Path(r.foreground_member).parent.parent/'labels.json')
                    if label_name not in annotations:
                        ann=json.loads(safe(args.sources,label_name).read_text())
                        annotations[label_name]={str(a['id']):a for a in ann['annotations']}
                    ann=annotations[label_name][str(r.annotation_id)]
                    with Image.open(safe(args.sources,r.foreground_member)) as im: rgb=np.asarray(im.convert('RGB'))
                    crop,coords,bbox=core.crop_with_context_padding(rgb,core.bbox_xywh_to_xyxy(ann['bbox']),r.pad_frac)
                    if list(coords)!=json.loads(r.crop_coords_json): raise ValueError('Source/crop differs: '+r.foreground_member)
                    alpha,_=core.refine_alpha_with_spatial_prior(predictor.predict_alpha(crop),bbox)
                    matte.parent.mkdir(parents=True,exist_ok=True)
                    Image.fromarray(np.dstack([crop,np.round(alpha*255).clip(0,255).astype(np.uint8)])).save(matte)
            bg=safe(args.sources,r.background_source_id)
            ok,_,_,normalized=core.normalize_background_image(bg,cache/f'bg_{r.img_id}.png')
            if not ok: raise ValueError('Invalid background resolution')
            anchor=tuple(json.loads(r.placement_anchor))
            result=core.composite_single_image(matte,normalized,anchor,safe(args.output,r.img_filename),np.random.default_rng(r.seed),replay_placement_anchor=anchor)
            records.append(dict(img_id=r.img_id,expected=r.output_sha256,actual=result['output_sha256'],match=result['output_sha256']==r.output_sha256,matte_sha256=core.sha256_file(matte),background_sha256=core.sha256_file(bg)))
    pd.DataFrame(records).to_csv(args.output/'replay_hashes.csv',index=False)
    matches=sum(r['match'] for r in records)
    write_report(args.report,dict(status='verified' if matches==len(records) else 'hash_mismatch',mode='saved-matte replay' if args.mattes else 'raw-source rematting (historical model unpinned)',checked=len(records),matched=matches,python=platform.python_version(),numpy=np.__version__,opencv=core.cv2.__version__,pillow=Image.__version__))
    return 0 if matches==len(records) else 1

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=['audit','replay']); p.add_argument('--archive',type=Path); p.add_argument('--sources',type=Path); p.add_argument('--mattes',type=Path); p.add_argument('--model',type=Path); p.add_argument('--output',type=Path,required=True); p.add_argument('--report',type=Path,required=True); p.add_argument('--limit',type=int,default=0,help='replay first N per split/group, 0=all')
    args=p.parse_args()
    if args.limit<0: raise ValueError('--limit must be nonnegative')
    m=pd.read_csv(HERE/'composite_recipe.csv',dtype={'foreground_source_image_id':str})
    if len(m)!=12000 or not m.img_id.is_unique or not m.img_filename.is_unique:
        raise ValueError('Frozen recipe inventory changed')
    if m.groupby('split').size().to_dict()!=dict(test=2880,train=7200,val=1920):
        raise ValueError('Frozen split sizes changed')
    if args.action=='replay': return replay(m,args)
    args.output.mkdir(parents=True,exist_ok=True)
    report=dict(split=split_audit(m,args.output/'validation_split_rebuilt.csv'),rng=rng_audit(m),source_inputs=inventory(m,args.sources,args.mattes),source_reconstruction='not executed; requires source assets')
    if args.archive: report['frozen_jpegs']=frozen(m,args.archive)
    write_report(args.report,report)
    return int(report['rng']['matched']!=len(m) or ('frozen_jpegs' in report and report['frozen_jpegs']['matched']!=len(m)))

if __name__=='__main__': raise SystemExit(main())
