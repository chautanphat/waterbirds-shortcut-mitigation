"""Offline QA on reduced batches. No synthetic outputs enter the study."""
import tempfile,os,sys,time,json,shutil,hashlib
from pathlib import Path
def test():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        os.environ.update(P8_WORK=str(root/'work'),P8_TEMP=str(root/'tmp'),P8_INPUT=str(root/'input'),P8_WORKERS='0')
        import train as t,experiment as e,report as r
        import torch,numpy as np,pandas as pd
        e.I.mkdir()
        e.S.mkdir(parents=True)
        v=e.get_vectors()
        tr,va,te,ref=e.splits()
        sys.path.insert(0,str(e.D.parents[2]/'baselines/poter'))
        from ot_reweight import compute_sample_weights,compute_ot_potentials
        cache=torch.load('D:/POTER_features/waterbirds_standard.pt',map_location='cpu',weights_only=False)
        assert np.array_equal(cache['y_train'],tr.y) and np.array_equal(cache['y_val'],ref.y)
        f=compute_ot_potentials(cache['X_train'],tr.y,cache['X_val'],ref.y,device='cuda')
        wc=compute_sample_weights(f,tr.y,.1,20).astype('float32')
        print('Cached upstream vs fresh normalized TV',abs(wc.astype(float)/wc.astype(float).sum()-v['A'].astype(float)/v['A'].astype(float).sum()).sum()/2)
        assert np.array_equal(wc,v['A'])
        with np.load(e.D/'frozen.npz') as loaded:
            assert np.array_equal(compute_sample_weights(loaded['f'],tr.y,.1,20).astype('float32'),v['A'])
        for k in range(4):
            ix=np.flatnonzero(tr.g==k)
            ordered=ix[np.lexsort((tr.img_id.to_numpy()[ix],v['A'][ix]))]
            assert np.array_equal(v['A'][ordered],v['F'][ordered[::-1]])
        print('Source functions and assigned weights checked.')
        # Preserve full-length weighted draws, restrict image decoding and batch size locally.
        def tiny(df):return df.groupby('g',sort=False).head(2).reset_index(drop=True)
        val,test=tiny(va),tiny(te)
        t.splits=lambda:(tr,val,test,ref)
        t.T=Path('D:/POTER_data/cub/data/waterbird_complete95_forest2water2')
        Images=t.Images
        class Small(Images):
            def __init__(self,df,training):
                super().__init__(df,training)
                self.paths=[t.T/n for n in df.img_filename]
        t.Images=Small
        orig=t.Draws.__iter__
        t.Draws.__iter__=lambda self:iter(list(orig(self))[:8])
        t.DataLoader=lambda ds,**kw:torch.utils.data.DataLoader(ds,**dict(kw,batch_size=4))
        short='A_81001'
        # Monkeypatch only the local epoch loop to test checkpoint step 1 then 2.
        t.range=lambda start,end:range(start,start+1)
        t.train(short,time.time()-1)
        obj=e.loadpt(e.checkpoint(short))
        assert len(obj['hist'])==1 and len(obj['optimizer']['state'])>0
        e.valid_ck(obj,short)
        e.pack()
        (e.W/'P8_WB_resume.zip').rename(e.I/'P8_WB_resume.zip')
        e.checkpoint(short).unlink()
        e.restore()
        (e.I/'P8_WB_resume.zip').unlink()
        t.train(short,time.time()-1)
        second=e.loadpt(e.checkpoint(short))
        assert second['epoch']==2
        print('Resumed GPU training verified.')
        e.checkpoint(short).unlink()
        t.range=lambda start,end:range(start,3)
        t.save_testing_only=True
        # For a two-epoch continuous run, intercept the post-lock check.
        class Done(Exception):pass
        def stop(hist,va):
            for h,k in zip(hist,second['hist']):
                assert all(h[j]==k[j] for j in ('draws','loss','correct'))
            assert len(hist)==2
            raise Done
        t.best_epoch=stop
        try:t.train(short,time.time()+999)
        except Done:print('Uninterrupted and resumed losses, counts, draws match.')
        else:raise AssertionError('missing stop')
        e.checkpoint(short).unlink()
        for job in e.JOBS:
            p=va.y.to_numpy().copy()
            q=te.y.to_numpy().copy()
            n={'A':1,'B':3,'F':6}[job[0]]
            q[np.flatnonzero(te.g==2)[:n]]=1-q[np.flatnonzero(te.g==2)[:n]]
            point={'val':p.tolist(),'test':q.tolist()}
            data=dict(job=job,sig=e.sig,best_epoch=1,hist=[dict(epoch=i,correct=e.counts(p,va),loss=0.,seconds=1.,draws='toy') for i in range(1,301)],selected=point,epoch300=point,weight_hash=e.sha(e.vector(v,job).tobytes()))
            e.result(job).write_text(json.dumps(data))
        e.pack()
        shutil.copyfile(e.W/'P8_WB_results.zip',e.I/'P8_WB_results.zip')
        for j in e.JOBS:e.result(j).unlink()
        e.restore()
        assert len(e.state_files())==15
        frame=pd.read_csv(e.W/'summary.csv')
        out=frame[(frame.metric=='wga')&(frame.endpoint=='selected')].set_index('term')['mean']
        assert np.allclose([out.G,out.R,out.D],np.array([2,3,1])*100/642)
        print('Synthetic 15-fit aggregation and round trip verified.')
if __name__=='__main__':test()
