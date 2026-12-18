"""Proposed jobs only. Summarize past T4 timings if the raw archives are available."""
from pathlib import Path
import pandas as pd
import numpy as np
import hashlib,json,zipfile,sys
out=Path(__file__).resolve().parent
rows=[]
for block,file,model,loss in [
    ('4A_CE','NICO_OT_043','ResNet50','CE'),
    ('4A_DRO','NICO_OT_043','ResNet50','FastDRO'),
    ('4B','NICO_OT_043','ConvNeXt_Tiny','CE'),
    ('4C','WB_070_fixed_mass','ResNet50','CE')]:
    vectors=np.load(out/(file+'.npz'))
    for j in range(3):
        for i in range(5):
            seed=41001+i
            arm='ABF'[(j+i)%3]
            key='B'+str(seed) if arm=='B' else arm
            digest=hashlib.sha256(vectors[key].astype('<f8').tobytes()).hexdigest()
            rows.append([block,j+1,1+i%2,i//2+1,file,model,loss,seed,arm,key,digest,'proposed'])
df=pd.DataFrame(rows,columns=['block','session_in_block','gpu','slot','vector_file_stem','classifier','loss','seed','arm','key','float64_le_sha256','status'])
assert len(df)==60 and df.groupby(['block','arm']).size().eq(5).all()
assert df.groupby(['block','seed']).arm.nunique().eq(3).all()
assert df.groupby(['block','session_in_block']).size().eq(5).all()
df.to_csv(out/'proposed_jobs.csv',index=False)
if len(sys.argv)>1:
    hist=[]
    for name,n in [('NICO_P3x4',20),('Waterbirds_P2',30)]:
        blk=[]
        for loc in sorted(Path(sys.argv[1]).glob(name+'_part*_results.zip')):
            with zipfile.ZipFile(loc) as z:
                for k,v in json.loads(z.read('checkpoint_lock.json')).items():
                    assert v['resumed_at']==0 and v['gpu']=='Tesla T4'
                    blk.append([name,loc.name,k,k.split('_')[0],v['seconds']/60])
        assert len(blk)==len(set(x[2] for x in blk))==n
        hist+=blk
    pd.DataFrame(hist,columns=['past_study','archive','job','loss','minutes']).to_csv(out/'past_T4_minutes.csv',index=False)
