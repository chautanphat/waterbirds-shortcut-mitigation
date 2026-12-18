    assert len(jobs)==jobs.job_id.nunique()==15 and jobs.groupby('lane').size().tolist()==[8,7]
    assert set(zip(jobs.seed,jobs.arm))=={(s,a) for s in plan['seeds'] for a in 'ABF'}
    assert (jobs.loss=='CE').all() and (jobs.block=='LAVA').all()
    active=pd.read_csv(D/'active.csv')
    for x in (tr,va,te):
        a=active[active.split_name==x.split_name.iloc[0]]
        assert np.array_equal(a[['img_id','y','group_id']],x[['img_id','y','group_id']])
    ref=mf.query("split_name=='val_ref' and role=='C'")
    assert np.array_equal(ref.img_id,vec['reference_ids']) and len(ref)==300
    assert len(set(jobs.vector))==7
    p=vec['A']
    for k in range(G):
        ix=np.flatnonzero(vec['g']==k)
        order=ix[np.lexsort((vec['ids'][ix],p[ix]))]
        np.testing.assert_array_equal(vec['F'][order],p[order[::-1]])
    for row in jobs.itertuples():
        v=dist(row)
        assert row.job_id==f'{row.arm}_{row.seed}'
        assert digest(v.tobytes())==row.vector and np.isfinite(v).all() and v.min()>0
        for k in range(G):
            ix=vec['g']==k
            np.testing.assert_array_equal(np.sort(v[ix]),np.sort(p[ix]))
        np.testing.assert_allclose(np.bincount(tr.y,weights=v),np.ones(NC)/NC,rtol=0,atol=1e-12)
        assert abs(1/(v@v)-1238.4)<1e-5
    return tr,va,te
def dist(row):
    return vec[row.arm+str(row.seed) if row.arm=='B' else row.arm]
