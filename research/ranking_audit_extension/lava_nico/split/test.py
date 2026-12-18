import tempfile, sys, os, json, importlib, shutil, zipfile
import numpy as np
from pathlib import Path
D=Path(__file__).resolve().parents[1]
def setup(tmp,name):
    f=next((D.parents[2]/'notebooks').glob('NICO_LAVA_'+name+'*.ipynb'))
    nb=json.loads(f.read_text('utf8'))
    assert nb['nbformat']==4 and len({c['id'] for c in nb['cells']})==len(nb['cells'])
    code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
    (tmp/'working').mkdir(parents=True);(tmp/'input').mkdir()
    ns={'display':lambda *_:None,'FileLink':str}
    exec(code[0].replace('/kaggle/',tmp.as_posix()+'/').replace('from IPython.display import display, FileLink',''),ns)
    exec(code[1],ns)
    return ns,code
class Model:
    def load_state_dict(self,state):self.tag=state['arm']
with tempfile.TemporaryDirectory(dir=D) as t:
    m,mc=setup(Path(t)/'merge','Merge_CPU')
    for part in [1,2]:
        ns,c=setup(Path(t)/str(part),'Part'+str(part))
        exec(c[2],ns)
        assert ns['cmd']('train',1)[-3:]==['train',str(part),'1']
        os.environ.pop('LAVA_ARCHIVE_ROOT',None)
        os.environ.update({k:v for k,v in ns['env'].items() if k.startswith('LAVA_')})
        for mod in ['worker','dispatch']:sys.modules.pop(mod,None)
        sys.path.insert(0,str(ns['src']))
        d=importlib.import_module('dispatch')
        w=d.w
        jobs,full=d.select(part)
        assert jobs.job_id.tolist()==ns['jobs'].job_id.tolist()
        root=ns['root'];root.mkdir()
        assert w.base(part)==root
        w.put(root/'run_lock.json',dict(bundle=ns['token'],part=part,jobs=jobs.job_id.tolist(),all_jobs=full,images=w.cfg['images_sha256'],torch='fixture',torchvision='fixture'))
        first=next(jobs.itertuples())
        f=root/first.job_id;f.mkdir()
        w.save(f/'previous.pt',dict(identity=w.marker(first),history=[dict(epoch=0,wga=0.,avg=0.)],trace=[{}],fixed={},chosen=dict(epoch=0),model={},opt={},sc={},seconds=1.0))
        (f/'resume.pt').write_bytes(b'bad')
        exec(c[5],ns)
        shutil.copy(next(ns['work'].glob('*_resume.zip')),ns['inputs'])
        exec(c[3].replace("run('prepare')",''),ns)
        os.environ['LAVA_ARCHIVE_ROOT']=ns['env']['LAVA_ARCHIVE_ROOT']
        f.rename(root/'old')
        w.restore_part(part)
        assert w.partial(f/'resume.pt',first)[0]==1
        ns['cmd']=lambda mode,lane:[sys.executable,'-c','import os; assert os.environ["CUDA_VISIBLE_DEVICES"]=="'+str(lane)+'"']
        exec(c[4],ns)
        for r in jobs.itertuples():
            f=root/r.job_id;f.mkdir(exist_ok=True)
            w.put(f/'history.json',[dict(epoch=i,wga=i,avg=i) for i in range(100)])
            np.savez(f/'trace.npz',idx=np.arange(100))
            for fn in ['best.pt','e100.pt']:w.save(f/fn,dict(epoch=99,model={'arm':r.arm}))
            w.put(f/'complete.json',dict(identity=w.marker(r),epoch=99,resumed_at=0,seconds=1.0,gpu='fixture',files={k:w.sha256_file(f/k) for k in ['history.json','trace.npz','best.pt','e100.pt']}))
        w.dataset=w.eval_loader=lambda df:df
        w.make_model=lambda *args:Model()
        w.predict=lambda model,dev,df:(df.y.to_numpy()+int(model.tag!='B'))%6
        ns['run']=lambda mode:d.seal(part,w.torch.device('cpu'))
        exec(c[5],ns)
        shutil.copy(ns['result'],m['inputs'])
        if part==1:
            try:exec(mc[2],m)
            except ValueError as err:assert 'P2_results' in str(err)
            else:raise AssertionError('missing part accepted')
    exec(mc[2],m)
    paired=m['tables']['paired']
    assert len(paired)==60 and (paired.R==100).all() and (paired.G==-100).all() and (paired.D==200).all()
    assert len(m['tables']['training_audit'])==15
    for z in m['inputs'].glob('*.zip'):
        with zipfile.ZipFile(z) as a:a.extractall(z.with_suffix(''))
        z.unlink()
    exec(mc[2],m)
    print('PASS: restore, lanes, missing part, zip and unpacked merge, paired effects')
