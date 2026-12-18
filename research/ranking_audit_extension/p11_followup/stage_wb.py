from pathlib import Path
import os,json,sys,shutil,zipfile,hashlib
p=Path(__file__).resolve().parent
proj=p.parents[2];out=proj/'P11'
d=proj/'tmp/p11_build/wb'
d.mkdir(exist_ok=True,parents=True)
prior=d/'prior';prior.mkdir(exist_ok=True)
p8=p.parent/'p8_original_waterbirds'
with zipfile.ZipFile(proj.parent/'P8_WB_resume.zip') as z:
    for f in z.namelist():
        if f.endswith('.pt'):continue
        if f.startswith(('A_','B_','F_')):
            if '81005' not in f:(prior/f).write_bytes(z.read(f))
        else:
            assert (p8/f).read_bytes()==z.read(f)
            (d/f).write_bytes(z.read(f))
for f in ['followup.py','matched.npz','PLAN.md','wb_stats.py']:
    shutil.copyfile(p/f,d/f)
shutil.copyfile(out/'audit/Waterbirds_K.json',d/'Waterbirds_K.json')
if __name__=='__main__':
    sys.path.insert(0,str(d))
    os.environ.update(P8_WORK=str(proj/'tmp/p11_build/run'),P8_INPUT=str(proj/'tmp/p11_build/mount'),P11_MODE='check')
    import followup as u
    import torch
    records={}
    with zipfile.ZipFile(proj.parent/'P8_WB_resume.zip') as z:
        for f in z.namelist():
            if f.endswith('.pt'):
                with z.open(f) as b:
                    q=torch.load(b,weights_only=True,map_location='cpu')
                    u.validate(q,f[:-3],False)
                    print('checkpoint',f,q['epoch'])
                del q
            elif (prior/f).is_file():
                j=f[:-5];r=json.loads(z.read(f))
                u.validate(r,j,True);records[j]=r
        print('ZIP CRC',z.testzip())
    u.launch()
    u.summarize(records,u.va,u.te,out/'audit/ABF')
    import train
    for j in u.ks:
        u.configure(j)
        w=u.vector(u.vec,j)
        assert u.sha(w.tobytes())==json.loads((d/'Waterbirds_K.json').read_bytes())['K_sha256']
        gen=train.Draws(w,int(j[-5:]));gen.epoch=1;assert len(list(gen))==4795
    print('K sampler OK')
