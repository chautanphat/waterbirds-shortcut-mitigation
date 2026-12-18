"""Build and validate a source-ID-disjoint candidate validation partition, before training."""
from pathlib import Path
import json
import zipfile
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import milp,LinearConstraint,Bounds
out=Path(__file__).resolve().parent
ds=out.parent/'data/roadvehicles/data/final_dataset'
v=pd.read_parquet(ds/'composite_manifest.parquet').query("split=='val'").copy()
# Connect composites sharing a recorded foreground source or background source.
n=len(v);edges=[]
for key in ['foreground_source_image_id','background_source_id','foreground_instance_id','output_sha256']:
 for ix in v.groupby(key).indices.values():
  edges.extend((int(ix[0]),int(j)) for j in ix)
i,j=np.asarray(edges).T
k,labels=connected_components(coo_matrix((np.ones(len(i)),(i,j)),shape=(n,n)),directed=False)
v['component']=labels
a=pd.crosstab(v.group_id,v.component).to_numpy()
res=milp(np.zeros(k),integrality=np.ones(k),bounds=Bounds(0,1),constraints=LinearConstraint(a,30,30),options={'time_limit':25})
assert res.x is not None and np.all(a@np.rint(res.x)==30),res.message
v['pool']=np.where(np.rint(res.x)[labels]==1,'reference_pool','selection')
v['ot_reference']=v.pool.eq('reference_pool') & v.group_role.isin(['bias_conflicting','C'])
assert v.ot_reference.sum()==420
for key in ['foreground_source_image_id','background_source_id','foreground_instance_id','output_sha256']:assert v.groupby(key).pool.nunique().max()==1
v[['img_id','group_id','component','pool','ot_reference']].to_csv(out/'proposed_validation_split.csv',index=False)
print(k, np.bincount(labels).max(),v.pool.value_counts().to_dict(),v.ot_reference.sum())
# Human-rating kit: the rating sheet uses blind IDs, the key is reserved for the coordinator.
pool=pd.read_parquet(ds/'composite_manifest.parquet').query("split!='train'")
sample=pd.concat([s.groupby('group_id').sample(n=count,random_state=7429) for split,count in [('val',4),('test',6)] for s in [pool[pool.split==split]]]).sample(frac=1,random_state=519).reset_index(drop=True)
sample['blind_id']=[f'RV{i:04d}' for i in range(1,len(sample)+1)]
sample[['blind_id','img_id','img_filename','split','group_id']].to_csv(out/'human_audit_coordinator_key.csv',index=False)
pd.DataFrame({'blind_id':sample.blind_id,'vehicle_label':'','scene_label':'','visibility':'','mask_or_halo':'','extra_vehicle':'','uncertain_or_multiple':'','placement_lighting_notes':''}).to_csv(out/'human_audit_blank.csv',index=False)
with zipfile.ZipFile(out.parent/'data/RoadVehicles_4x8_POTER_final.zip') as dataset:
    with zipfile.ZipFile(out/'human_audit_images.zip', 'w') as blinded:
        for row in sample.itertuples():
            jpeg = dataset.read('data/final_dataset/' + row.img_filename)
            blinded.writestr(row.blind_id + '.jpg', jpeg)
        blinded.write(out/'human_audit_blank.csv', 'ratings.csv')
