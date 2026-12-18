"""Post hoc NICO++ test sensitivity at fixed predictions. No choice of model."""
from audit_p0 import out,old,external_file,ZipFile,csv,pd,np,table,losses,seeds,arms,near
from scipy.stats import t
dups=pd.read_csv(out/'nico_duplicate_pixels.csv')
enc=pd.read_csv(out/'nico_duplicate_encoded.csv')
pd.testing.assert_frame_equal(dups,enc)
assert dups.groupby('encoded').pixels.nunique().max()==dups.groupby('pixels').encoded.nunique().max()==1
with ZipFile(old/'NICO_B2_P1_CE_results.zip') as z:
    m=csv(z,'bundle/b2_manifest.csv')
dup=dups.merge(m[['img_id','split_name','group_id','role','class_name','context_name']],on='img_id',validate='1:1')
assert (dup.split==dup.split_name).all()
cross=dup[dup.groupby('pixels').split.transform('nunique')>1].sort_values(['pixels','img_id'])
cross.to_csv(out/'nico_cross_split.csv',index=False)
assert set(cross.pixels)==set(cross.query("split=='train'").pixels)
assert cross.query("split=='val_ref' and role=='C'").empty
assert cross.groupby('pixels').group_id.nunique().max()==1
assert set(cross.query("split=='val_select'").img_id)=={12126,12089}
exclude=set(cross.query("split=='test'").img_id)
assert len(exclude)==8
# Remove ALL test IDs with any exact match in train/ref/select. Second check
# also leaves just the smallest ID per remaining exact duplicate inside test.
more=set(dup.query("split=='test'").sort_values('img_id').loc[lambda d:d.duplicated('pixels')].img_id)
runs=pd.read_csv(out/'runs.csv').query("dataset=='NICO_B2'").set_index(['loss','seed','arm'])
rows=[]
for loss in losses:
    with ZipFile(external_file('NICO_B2_R6_Reverse_'+loss+'_v1_curve_results.zip')) as z:
        pred=csv(z,'predictions.csv')
    for (seed,arm),df in pred.groupby(['seed','arm']):
        assert len(df)==df.img_id.nunique()==1800
        for name,drop in [('original',set()),('no_cross',exclude),('unique_test_no_cross',exclude|more)]:
            sub=df[~df.img_id.isin(drop)]
            acc=sub.y_true.eq(sub.y_pred).astype(float)*100
            g=acc.groupby(sub.group_id)
            assert g.ngroups==36 and len(sub)==1800-len(drop)
            wga=g.mean().min()
            if not drop:near(wga,runs.loc[(loss,seed,arm),'test_wga'])
            rows.append(dict(mode=name,loss=loss,seed=seed,arm=arm,n=len(sub),min_group=g.size().min(),
                             WGA=wga,Worst4=g.mean().nsmallest(4).mean(),overall=acc.mean()))
assert len(rows)==150
table('nico_test_overlap_fits',rows)
results=[]
for mode,frame in pd.DataFrame(rows).groupby('mode',sort=False):
    for met in ['WGA','Worst4','overall']:
        v=frame.pivot(index='seed',columns=['loss','arm'],values=met).sort_index()
        assert list(v.index)==seeds and not v.isna().any().any()
        for a,b in [('B','F'),('A','B'),('A','F'),('Pos','Neg')]:
            dif={l:v[l,a]-v[l,b] for l in losses}
            dif['interaction']=dif['FastDRO']-dif['CE']
            for loss,x in dif.items():
                half=t.ppf(.975,4)*x.std(ddof=1)/np.sqrt(5)
                results.append(dict(mode=mode,n=frame.n.iloc[0],min_group=frame.min_group.min(),
                      metric=met,contrast=a+'-'+b,loss=loss,mean=x.mean(),lo=x.mean()-half,hi=x.mean()+half,
                      **{'s'+str(k):vv for k,vv in x.items()}))
table('nico_test_overlap',results)
print(pd.DataFrame(results).query("metric=='WGA' and contrast in ['B-F','A-B']").iloc[:,:9].to_string(index=False))
