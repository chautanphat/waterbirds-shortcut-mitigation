"""Build shared score and permutation bundle before starting either part."""
import json,io,zipfile,hashlib
from pathlib import Path
import pandas as pd,numpy as np,torch
from scipy.stats import spearmanr
from scipy.spatial.distance import cdist
D=Path(__file__).resolve().parent
sha=lambda v:hashlib.sha256(v).hexdigest()
def assign(s,ids,p,g):
    a=np.empty_like(p)
    f=np.empty_like(p)
    for k in np.unique(g):
        ix=np.flatnonzero(g==k)
        ix=ix[np.lexsort((ids[ix],s[ix]))]
        a[ix]=np.sort(p[ix])
        f[ix]=a[ix][::-1]
    return a,f
def build():
    torch.set_num_threads(4)
    df=pd.read_csv(D/'b2_manifest.csv')
    tr=df.query("split_name=='train'")
    ref=df.query("split_name=='val_ref' and role=='C'")
    X=np.load(D/'features.npy',mmap_mode='r')
    info=json.loads((D/'features_manifest.json').read_text())
    assert sha((D/'features.npy').read_bytes())==info['feature_file_sha256']
    assert sha(pd.concat([tr,ref]).img_id.to_numpy('<i8').tobytes())==info['ordered_ids_sha256']
    assert X.shape==(5700,2048) and np.isfinite(X).all()
    base=D.parents[2]/'revision_ot_diagnostics/incoming_zips'
    with zipfile.ZipFile(base/'NICO_B2_P1_CE_results.zip') as z:
        raw=z.read('bundle/assignments.npz')
        old=np.load(io.BytesIO(z.read('bundle/b2_ot_scores.npz')))['f_star']
        assert z.read('bundle/b2_manifest.csv')==(D/'b2_manifest.csv').read_bytes()
    b=np.load(io.BytesIO(raw))
    with zipfile.ZipFile(base/'NICO_B2_P0_ABC_FastDRO_results.zip') as z:
        b2=np.load(io.BytesIO(z.read('bundle/assignments.npz')))
    ids=tr.img_id.to_numpy()
    g=tr.group_id.to_numpy()
    p=b['p']
    saved=np.load(D.parents[2]/'paper_ot_rank/analysis/NICO_B2.npz')['p']
    assert np.array_equal(p,b2['p'])
    assert np.array_equal(ids,b['img_ids']) and np.array_equal(g,b['group_id'])
    s=np.zeros(len(ids))
    num=[]
    for y in range(6):
        ix=np.flatnonzero(tr.y.to_numpy()==y)
        jr=np.flatnonzero(ref.y.to_numpy()==y)+5400
        assert len(jr)==50
        C=cdist(X[ix],X[jr],metric='sqeuclidean')
        s[ix]=-np.sort(C,axis=1)[:,:5].mean(axis=1)
        # Replay the scaling diagnostic on reconstructed CPU features only.
        cost=torch.cdist(torch.tensor(X[ix]),torch.tensor(X[jr])).square()
        reg=.03*cost.mean()
        K=torch.exp(-cost/reg)
        u=torch.ones(len(ix));v=torch.ones(len(jr))
        for i in range(300):
            prev=u
            u=(1/len(u))/(K@v+1e-12)
            v=(1/len(v))/(K.T@u+1e-12)
            if i%20==0 and (u-prev).abs().max()<1e-6:break
        mat=K*u[:,None]*v
        num.append(dict(y=y,steps=i+1,row_L1=float(abs(mat.sum(1)-1/len(ix)).sum()),
            col_L1=float(abs(mat.sum(0)-1/len(jr)).sum()),rho_old=float(spearmanr(old[ix],torch.log(u).numpy()).statistic)))
    assert np.isfinite(s).all()
    a,f=assign(s,ids,p,g)
    ranks=[]
    vectors={'A_alt':a,'F_alt':f}
    for seed in range(41001,41006):
        key='B'+str(seed)
        assert np.array_equal(b[key],b2[key]) and np.array_equal(p,p[b['A'+str(seed)]])
        vectors[key]=p[b[key]]
        np.testing.assert_array_equal(vectors[key],saved[seed-41001,2])
        np.testing.assert_array_equal(p,saved[seed-41001,4])
    checks=[]
    for k in range(36):
        mask=g==k
        rr=lambda x,y:float(spearmanr(x[mask],y[mask]).statistic)
        ranks.append(dict(group=k,n=int(mask.sum()),ties=int(mask.sum()-len(np.unique(s[mask]))),
            rho_ot_knn=rr(p,s),rho_A=rr(a,s),rho_F=rr(f,s)))
        assert rr(a,s)>0 and rr(f,s)<0
        for name,vec in vectors.items():
            v=vec[mask]
            assert np.array_equal(np.sort(v),np.sort(p[mask]))
            q=v/v.sum()
            checks.append(dict(group=k,arm=name,mass=v.sum(),ess=1/(q@q),entropy=-(q*np.log(q)).sum(),
                coverage=(1-(1-v)**5400).sum(),tv_A=abs(v-p[mask]).sum()/2,tv_F=abs(v-f[mask]).sum()/2,
                tv_A_alt=abs(v-a[mask]).sum()/2,exact=True))
    for name,v in vectors.items():
        assert abs(1/(v@v)-1238.4)<1e-5 and abs(v.sum()-1)<1e-10 and v.min()>0
    np.savez(D/'assignments.npz',ids=ids,g=g,p=p,priority=s,**vectors)
    for fn,rows in [('rank_agreement',ranks),('assignment_invariants',checks),('ot_cpu_diagnostic',num)]:
        pd.DataFrame(rows).to_csv(D/(fn+'.csv'),index=False)
    print(pd.DataFrame(ranks).mean(),num)
    meta=dict(k=5,score='negative mean squared Euclidean distance, same-class C reference, float64',
         original_vectors=sha(raw),tie='ascending priority then img_id',feature=info['feature_file_sha256'],
         ess=float(1/(p@p)),rho=float(np.mean([r['rho_ot_knn'] for r in ranks])),
         tv_B={k:[float(abs(v-x).sum()/2) for x in [a,f]] for k,v in vectors.items() if k.startswith('B')},
         sha256={n:sha((D/n).read_bytes()) for n in ['assignments.npz','rank_agreement.csv','assignment_invariants.csv','ot_cpu_diagnostic.csv','features_manifest.json','b2_manifest.csv','assign.py']})
    (D/'rank_replication_manifest.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':build()
