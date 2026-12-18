"""Export all frozen recipes and a standalone renderer, without redistributing images."""
import ast
import hashlib
import io
import json
from pathlib import Path
import shutil
import zipfile
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
PROJECT=ROOT/'road_vehicles_4x8_poter'
OUT=PROJECT/'reproduction/source_reconstruction'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(ROOT/'data/RoadVehicles_4x8_POTER_final.zip') as z:
        m=pd.read_parquet(io.BytesIO(z.read('data/final_dataset/composite_manifest.parquet'))).sort_values('img_id')
        q=pd.read_csv(z.open('reports/foreground_qc_report.csv'),dtype={'source_image_id':str})
        q=q[['foreground_instance_id','annotation_id','crop_coords_json','pad_frac','source_image_path','model_version','license','decision']]
        m=m.merge(q,on='foreground_instance_id',validate='many_to_one')
        assert len(m)==12000 and m.decision.eq('accepted').all()
        m['foreground_member']=m.source_image_path.map(lambda p:p.split('/data/extracted/foregrounds/')[1])
        m['matte_member']=m.matte_path.map(lambda p:p.split('/matte_fg/')[1])
        m=m.drop(columns=['source_image_path','matte_path','background_path','output_path','final_output_path'])
        m.to_csv(OUT/'composite_recipe.csv',index=False,lineterminator='\n')
        zdata=z.read('reports/archive_integrity.json'); integrity=json.loads(zdata)
        origins={k:{x:integrity[k+'_archive'][x] for x in ['sha256','size_bytes']} for k in ['foreground','background']}
        (OUT/'source_archives.json').write_text(json.dumps(origins,indent=2))
        (OUT/'production_pipeline.yaml').write_bytes(z.read('configs/pipeline.yaml'))
        preflight=json.loads(z.read('reports/preflight_report.json'))
        historical={key:preflight[key] for key in ['packages','hardware','timestamp_utc']}
        (OUT/'historical_environment.json').write_text(json.dumps(historical,indent=2)+'\n')
        fg=m.drop_duplicates('foreground_instance_id')[['foreground_instance_id','foreground_source_image_id','foreground_member','matte_member','annotation_id','crop_coords_json','pad_frac','model_version','license']]
        fg.to_csv(OUT/'foreground_inventory.csv',index=False,lineterminator='\n')
        m[['background_source_id']].drop_duplicates().to_csv(OUT/'background_inventory.csv',index=False,lineterminator='\n')
    # Lock component assignment by the smallest image ID in each connected component.
    split=pd.read_csv(ROOT/'revision_roadvehicles/proposed_validation_split.csv')
    keys=['foreground_source_image_id','foreground_instance_id','background_source_id','output_sha256']
    v=m[m.split.eq('val')].set_index('img_id').join(split.set_index('img_id')[['pool','ot_reference']])
    parent={int(i):int(i) for i in v.index}
    def find(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for key in keys:
        for ids in v.groupby(key).groups.values():
            for i in ids:
                a,b=find(int(ids[0])),find(int(i)); parent[max(a,b)]=min(a,b)
    v['component_key']=[find(int(i)) for i in v.index]
    assert v.groupby('component_key').pool.nunique().eq(1).all()
    v.groupby('component_key').pool.first().to_csv(OUT/'validation_components.csv',lineterminator='\n')
    split.sort_values('img_id').to_csv(OUT/'expected_validation_split.csv',index=False,lineterminator='\n')
    # Copy exact pure numerical functions; avoid importing training or downloading models.
    picks={'utils/hashing.py':['sha256_file','compute_phash64'],
           'stage3_composite.py':['_tight_rgba_crop','_harmonize_lab','_feather_alpha','_render_contact_shadow','composite_single_image'],
           'stage2_matte_fg.py':['bbox_xywh_to_xyxy','crop_with_context_padding','refine_alpha_with_spatial_prior','BiRefNetMattePredictor'],
           'stage1_clean_bg.py':['normalize_background_image']}
    lib=['from __future__ import annotations','import hashlib','from pathlib import Path','from typing import *','import cv2','import numpy as np','from PIL import Image','EXPECTED_OUTPUT_WIDTH=EXPECTED_OUTPUT_HEIGHT=256','EXPECTED_OUTPUT_QUALITY=90','EXPECTED_JPEG_SUBSAMPLING=2']
    provenance={}
    for file,names in picks.items():
        src=(PROJECT/'src'/file).read_text(encoding='utf-8'); provenance[file]=hashlib.sha256(src.encode()).hexdigest()
        for node in ast.parse(src).body:
            if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names:
                lib.append(ast.get_source_segment(src,node))
    (OUT/'render_core.py').write_text('\n\n'.join(lib)+'\n',encoding='utf-8')
    (OUT/'renderer_provenance.json').write_text(json.dumps(provenance,indent=2))
    # Record the actual installed distribution, including its OpenCV build suffix.
    import importlib.metadata as md
    req=[]
    for name in ['numpy','pandas','Pillow','opencv-python','opencv-python-headless']:
        try: req.append(f'{name}=={md.version(name)}')
        except md.PackageNotFoundError: pass
    (OUT/'requirements-tested.txt').write_text('\n'.join(req)+'\n')
    print('Exported',len(m),'recipes;',len(fg),'foreground instances;',m.background_source_id.nunique(),'backgrounds;',v.component_key.nunique(),'validation components')

if __name__=='__main__': main()
