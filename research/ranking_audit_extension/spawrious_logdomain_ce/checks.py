def dist(row):
    return vec['B'+str(row.seed) if row.arm=='B' else row.arm]
def splits():
    return [mf[mf.split==k].reset_index(drop=True) for k in ('train','checkpoint','test')]
def validate():
    if not __debug__:raise RuntimeError('Assertions required')
    for fn,h in load(D/'bundle.json').items():assert sha256_file(D/fn)==h,fn
    tr,va,te=splits()
    assert len(mf)==4800 and np.array_equal(mf.img_id,np.arange(4800))
    assert all(mf[c].nunique()==4800 for c in ['archive_member','image_path','sha256','rgb_sha256'])
    assert mf.split.value_counts().to_dict()==load(D/'inventory_receipt.json')['split_counts']
    assert np.bincount(tr.y).tolist()==[125,375,500,1000]
    assert np.bincount(mf[mf.split=='ot_reference'].y).tolist()==[60]*4
    for k,n in [('test',100),('checkpoint',10),('validation_audit',50)]:
        assert np.bincount(mf[mf.split==k].group_id).tolist()==[n]*16
    assert np.array_equal(tr.img_id,vec['ids']) and np.array_equal(tr.group_id,vec['g'])
    assert len(jobs)==jobs.job_id.nunique()==15 and jobs.groupby('lane').size().tolist()==[8,7]
    assert set(zip(jobs.seed,jobs.arm))=={(s,a) for s in plan['seeds'] for a in 'ABF'}
    assert (jobs.loss=='CE').all()
    assert pd.read_csv(D/'solver.csv')[['row_L1','col_L1']].to_numpy().max()<1e-10
    p=vec['A']
    for k in range(G):
        ix=np.flatnonzero(vec['g']==k)
        order=ix[np.lexsort((vec['ids'][ix],p[ix]))]
        np.testing.assert_array_equal(vec['F'][order],p[order[::-1]])
    for row in jobs.itertuples():
        v=dist(row)
        rng=np.random.default_rng(row.seed)
        for k in range(G):
            i=vec['g']==k
            np.testing.assert_array_equal(np.sort(v[i]),np.sort(p[i]))
            if row.arm=='B':np.testing.assert_array_equal(v[i],rng.permutation(p[i]))
        assert np.all(np.isfinite(v)) and v.min()>0 and digest(v.astype('<f8').tobytes())==row.vector
        np.testing.assert_allclose(np.bincount(tr.y,weights=v),np.ones(NC)/NC,rtol=0,atol=1e-12)
        assert abs(1/(v@v)-.43/(.25**2/np.bincount(tr.y)).sum())<1e-6
    return tr,va,te
class Indexed(AdaptiveRamDataset):
    def __getitem__(self,i):
        x,y,_=super().__getitem__(i)
        return x,y,i
def check_images():
    from PIL import Image
    from inputs import locate
    tab=locate(mf,I,T/'cache',True)
    for r in tab.itertuples():
        with Image.open(r.path) as im:
            rgb=im.convert('RGB')
            assert rgb.size==(224,224) and digest(rgb.tobytes())==r.rgb_sha256,r.image_path
    put(T/'paths.json',tab.path.tolist())
    print('Verified all 4800 file and pixel hashes.',flush=True)
    return sha256_file(D/'manifest.csv')
def dataset(df,train=False):
    paths=load(T/'paths.json')
    return Indexed([paths[i] for i in df.img_id],df.y,df.group_id,df.img_id,
                 is_train=train,tfm=build_tensor_train_transform(True) if train else None)
def make_model(dev,block):
    return make_resnet50(dev,NC)
def setup(dev,seed,block):
    set_seed(int(seed))
    model=make_model(dev,block)
    opt=torch.optim.SGD(model.parameters(),lr=1e-5,momentum=.9,weight_decay=1.)
    scaler=torch.amp.GradScaler('cuda',enabled=dev.type=='cuda')
    return model,opt,scaler


