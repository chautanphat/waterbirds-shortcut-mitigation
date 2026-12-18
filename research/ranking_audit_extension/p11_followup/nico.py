from build import *
import pandas as pd,numpy as np
proj=p.parents[2];root=p.parent
base=root/'p4abc';src=root/'lava_nico/payload'
target=proj/'tmp/p11_build/nico'
target.mkdir(exist_ok=True)
for key in ['nico_input.py','kaggle_inputs.py','active.csv','nico.csv','nico.json']:
    shutil.copyfile(src/key,target/key)
shutil.copyfile(base/'historical.py',target/'historical.py')
shutil.copyfile(p/'PLAN.md',target/'PLAN.md')
shutil.copyfile(p/'analyze.py',target/'analyze.py')
v=dict(np.load(p/'nico_k.npz'))
df=pd.read_csv(base/'nico.csv')
v['reference_ids']=df.query("split_name=='val_ref' and role=='C'").img_id.to_numpy()
np.savez_compressed(target/'nico.npz',**v)
plan=json.loads((base/'protocol.json').read_bytes())
plan.update(id='P11-matched-K-NICO-v1',save_every=5,design='NICO++ P4A CE matched K, five fixed seeds, 100 epochs.',primary='WGA(A)-WGA(K), validation-selected.',secondary='K-B, A-B, epoch 100')
for key in ['s','split']:plan.pop(key,None)
plan['train']='NICO++ B2 ResNet50 V1 full 100 epochs, batch 128, SGD 1e-5 momentum .9 WD 1, AMP, P4A CE augmentation and sampling.'
plan['selection']='Max validation WGA, then validation micro, then earliest. Test after locking all 5 K runs.'
(target/'protocol.json').write_text(json.dumps(plan,indent=2))
pd.DataFrame([dict(part=1,lane=i%2,job_id=f'K_{s}',arm='K',block='MATCH',loss='CE',seed=s,vector=digest(v['K'].tobytes())) for i,s in enumerate(plan['seeds'])]).to_csv(target/'matrix.csv',index=False)
active=pd.read_csv(base/'active.csv')
te=active.query("split_name=='test'")
hist=np.load(base/'nico.npz')
pred={'ids':te.img_id.to_numpy()}
evidence=[]
for part in [1,2,3]:
    file=proj.parent/'Experiments'/f'P4ABC_part{part}_results.zip'
    with zipfile.ZipFile(file) as a:
        lock=json.loads(a.read('run_lock.json'));check=json.loads(a.read('checkpoint_lock.json'))
        q=np.load(io.BytesIO(a.read('holdout.npz')))
        assert np.array_equal(q['ids'],pred['ids'])
        for key in ['historical.py','nico.csv','nico.npz','active.csv','worker.py','protocol.json']:
            assert lock['files'][key]==digest((base/key).read_bytes())
        assert lock['images']==json.loads((base/'nico.json').read_bytes())['images_sha256']
        for j,r in check.items():
            if not j.startswith('P4A_CE_'):continue
            arm,seed=j.split('_')[-2:]
            w=hist['B'+seed if arm=='B' else arm]
            assert r['identity']['vector']==digest(w.tobytes())
            b=a.read(j+'/history.json');assert digest(b)==r['files']['history.json']
            h=json.loads(b)
            assert len(h)==100 and r['epoch']==max(range(100),key=lambda i:(h[i]['wga'],h[i]['avg'],-i))
            for st in ['selected','e100']:
                key=j+'_'+st;assert key not in pred;pred[key]=q[key]
            evidence.append(dict(job=j,part=part,epoch=r['epoch']+1,seconds=r['seconds'],vector=r['identity']['vector'],bundle=lock['bundle']))
assert len(pred)==31 and len(evidence)==15
pd.DataFrame(evidence).to_csv(target/'archive.csv',index=False)
np.savez_compressed(target/'P4A.npz',**pred)
s=(src/'worker.py').read_text().replace('LAVA','MATCH').replace('lava_v1_','P11knn_').replace('==15 and jobs.groupby','==5 and jobs.groupby').replace('[8,7]','[3,2]').replace("for a in 'ABF'","for a in 'K'").replace("set(jobs.vector))==7","set(jobs.vector))==1").replace('8 if lane==0 else 7','3 if lane==0 else 2')
s=s.replace("order=ix[np.lexsort((vec['ids'][ix],p[ix]))]","order=ix[np.lexsort((vec['ids'][ix],vec['d'][ix]))]").replace("vec['F'][order],p[order[::-1]]","vec['K'][order],np.sort(p[ix])[::-1]")
s=s.replace('import signal,fcntl','import signal\n    if sys.platform!="win32":import fcntl').replace("if mode=='prepare':preflight(part)","if mode=='check':validate();print('All vectors, IDs and hashes verified')\n        elif mode=='prepare':preflight(part)")
(target/'worker.py').write_text(s,encoding='utf8')
(target/'bundle.json').write_text(json.dumps({f.name:digest(f.read_bytes()) for f in sorted(target.iterdir()) if f.is_file() and f.name!='bundle.json'},indent=2))
run="""assert MODE in ['train','check']
env=dict(os.environ,MATCH_WORK=str(W),MATCH_INPUT=str(I),MATCH_TEMP=str(T),MATCH_DEADLINE=str(time.time()+3600*SESSION_HOURS-240))
cmd=[sys.executable,'-u',str(src/'worker.py')]
subprocess.run(cmd+['check','1'],env=env,check=True)
if MODE=='train':
    (W/'NICO_MATCH_STOP').unlink(missing_ok=True)
    subprocess.run(cmd+['prepare','1'],env=env,check=True)
    workers=[subprocess.Popen(cmd+['train','1',str(g)],env=dict(env,CUDA_VISIBLE_DEVICES=str(g))) for g in [0,1]]
    try:
        codes=[pr.wait() for pr in workers]
        assert codes==[0,0],codes
    finally:
        for pr in workers:
            if pr.poll() is None:pr.terminate()
    state=W/'NICO_MATCH_runs'
    if all((state/f'K_{s}'/'complete.json').is_file() for s in range(41001,41006)):
        subprocess.run(cmd+['seal','1'],env=env,check=True)
    else:print('Paused. Save the entire NICO_MATCH_runs folder. Attach saved Output before resuming.')
"""
make('P11_P1_NICO_K_5seeds_2xT4.ipynb',"""# P11 · NICO++ · K với danh sách trọng số của P4A
**Tùy chọn, độc lập với Waterbirds.** Dùng GPU T4 ×2. Gắn NICO++ Track 1 như lần chạy LAVA, bật Internet để tải ResNet-50 V1 hoặc gắn resnet50-0676ba61.pth. Không cần kết quả cũ. Đã nhúng 15 bộ dự đoán A/B/F và danh sách K đã khóa. Thời gian dự trù 2–2,5 giờ.
""","MODE='train'  # check hoặc train\nSESSION_HOURS=4.0",target,run,"""### Tiếp tục và kiểm tra
Nếu gián đoạn, gắn toàn bộ Output cũ gồm NICO_MATCH_runs và Run All. Cần có checkpoint đã lưu. Mỗi GPU chạy một mô hình. Notebook chọn checkpoint bằng validation, sau khi khóa 5 mô hình mới đánh giá. Kết quả ở NICO_MATCH_results.zip, bảng chính là tables/paired.csv và tables/summary.csv. Giữ cả kết quả âm hoặc chưa phân định.""")
