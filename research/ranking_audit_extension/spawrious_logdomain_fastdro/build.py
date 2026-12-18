"""Construct a standalone FastDRO notebook from the exact released Spawrious CE payload."""
from pathlib import Path
import hashlib, json, zipfile, lzma, base64, io, re
D=Path(__file__).resolve().parent
R=D.parents[2]
C=D.parent/'spawrious_logdomain_ce'
N=R/'notebooks'
nb=json.loads((N/'Spawrious_Log64_CE_2xT4.ipynb').read_text(encoding='utf8'))
sha=lambda b:hashlib.sha256(b).hexdigest()
old=''.join(nb['cells'][3]['source'])
blob=re.search("b64decode\\('([^']+)'",old)[1]
original=base64.b64decode(blob)
assert sha(original) in old
with zipfile.ZipFile(io.BytesIO(lzma.decompress(original))) as z:
    data={n:z.read(n) for n in z.namelist()}
lock=data.pop('bundle.json')
assert sha(lock) in old and json.loads(lock)=={k:sha(b) for k,b in data.items()}
def get(name):return data[name].decode('utf8')
def put(name,v):data[name]=v.encode('utf8')
hist=(D.parent/'p4abc/historical.py').read_text(encoding='utf-8-sig')
put('historical.py',get('historical.py').rstrip()+'\n\n'+hist[hist.index('def chi2_fast_dro_loss'):])
w=get('worker.py').replace('SpawCE','SpawFastDRO').replace('log-domain CE. Training loop adapted from P4A/SpawFastDRO.', 'log-domain FastDRO. P4A loss and paired CE draws.')
w=w.replace('make_resnet50,set_seed,sha256_file)','chi2_fast_dro_loss,make_resnet50,set_seed,sha256_file)')
w=w.replace("    assert loss=='CE'\n    obj=per.mean()", """    assert loss=='FastDRO'
    obj=chi2_fast_dro_loss(per,plan['chi2_radius'])[0]""")
w=w.replace("if loss=='CE':assert np.max(np.abs(v-1/v.shape[-1]))<1e-7","assert loss=='FastDRO'")
w=w.replace("'CE'","'FastDRO'").replace("assert (jobs.loss=='FastDRO').all()", "assert (jobs.loss=='FastDRO').all() and (jobs.block=='SpawFastDRO').all() and plan['chi2_radius']==.5")
w=w.replace("        with tempfile.TemporaryDirectory(dir=T) as tmp:", """        assert float(v.max()-v.min())>1e-6, 'Expected nonuniform robust coefficients for the smoke batch'
        with tempfile.TemporaryDirectory(dir=T) as tmp:""")
assert 'chi2_fast_dro_loss(per,' in w and 'obj=per.mean()' not in w
put('worker.py',w)
put('matrix.csv',get('matrix.csv').replace(',SpawCE,CE,',',SpawFastDRO,FastDRO,'))
assert get('matrix.csv').count(',SpawFastDRO,FastDRO,')==15
cfg=json.loads(data['protocol.json'])
cfg.update(id='SpawFastDRO_log64_v1',loss='FastDRO',chi2_radius=.5,ess_over_ceiling=.43,paired_ce_bundle=sha(lock),training=cfg['training'].replace('P4A CE.', 'P4A FastDRO with chi-square radius 0.5 on per-example cross entropy.'))
put('protocol.json',json.dumps(cfg,indent=2))
put('PROTOCOL.md',get('PROTOCOL.md').replace('CE rerun','FastDRO rerun').replace('Status: planned.','Paired to the log-domain CE experiment.').replace('ResNet-50 cross-entropy','ResNet-50 FastDRO (chi-square radius 0.5 on per-example cross-entropy)').replace('separately from R6','separately from R6 and CE')+
    '\n* For the optional paired analysis, verify draw hashes before computing FastDRO minus CE changes in R, G and D per seed. Only compare matching stages and splits.\n')
a=get('analyze.py').replace('records=[]; digests=[]','records=[]; digests=[]; robust=[]')
a=a.replace('        for name,split in',"""        # Give every completed update the same weight including the short last batch.
        coeff=trace['v'].astype(float)
        skipped=trace['skip'].astype(bool)
        assert coeff.shape==draws.shape and skipped.shape==(100,16)
        ess=[]; active=[]; shift=[]
        for j,start in enumerate(range(0,2000,128)):
            ok=~skipped[:,j]
            v=coeff[ok,start:start+128]
            losses=trace['loss'][ok,start:start+128].astype(float)
            ess.extend(1/(v.shape[1]*(v*v).sum(1)))
            active.extend((v>0).mean(1))
            shift.extend(((v-1/v.shape[1])*losses).sum(1))
        assert len(ess)>0 and min(ess)>.4999 and min(shift)>-1e-4
        robust.append(dict(seed=r.seed,arm=r.arm,updates=len(ess),mean_batch_ess_ratio=np.mean(ess),
                           active_fraction=np.mean(active),mean_loss_uplift_on_same_batch=np.mean(shift)))
        trace.close()
        for name,split in""").replace("    pd.DataFrame(digests)", "    hold.close()\n    pd.DataFrame(robust).to_csv(out/'robust.csv',index=False)\n    pd.DataFrame(digests)")
a=a.replace("        for j,start in enumerate(range(0,2000,128)):","        raw_loss=trace['loss']\n        for j,start in enumerate(range(0,2000,128)):").replace("losses=trace['loss'][ok","losses=raw_loss[ok")
put('analyze.py',a)
data['bundle.json']=json.dumps({k:sha(b) for k,b in data.items()},indent=2).encode()
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w') as z:
    for n,b in data.items():
        if n.endswith('.py'):compile(b,n,'exec')
        (D/n).write_bytes(b)
        z.writestr(zipfile.ZipInfo(n),b)
packed=lzma.compress(buf.getvalue())
for i,c in enumerate(nb['cells']):
    s=''.join(c['source']).replace('SpawCE','SpawFastDRO')
    if i==0:
        s=s.replace('ResNet-50 CE','ResNet-50 FastDRO').replace('1. Chọn GPU', '''**Chạy độc lập** · Dùng cùng dữ liệu, seed, vector và lịch lấy mẫu với bản CE. Mỗi batch dùng FastDRO χ² với bán kính 0,5 trên các giá trị cross-entropy của từng ảnh. Tỷ lệ ESS/Emax của sampler vẫn là 0,43. Không cần kết quả CE để huấn luyện.

1. Chọn GPU''')
    if i==3:
        s=old.replace(blob,base64.b64encode(packed).decode()).replace(sha(original),sha(packed)).replace(sha(lock),sha(data['bundle.json']))
        s+="\nassert (jobs.loss=='FastDRO').all()\nprint('FastDRO | chi-square radius 0.5 | 15 runs | 2 x T4')\n"
    if i==9:
        s+="\nwith zipfile.ZipFile(result) as z:\n    display(pd.read_csv(z.open('tables/robust.csv')))\n"
    c['source']=s.splitlines(True)
    c['id']='fastdro-'+str(i)
    if c['cell_type']=='code':compile(s,str(i),'exec')
if (D/'compare.py').is_file():
    extra=(D/'compare.py').read_text(encoding='utf-8-sig')
    compile(extra,'compare','exec')
    nb['cells'].extend([dict(id='fastdro-pair-info',cell_type='markdown',metadata={},source=['## 5 · So sánh với CE nếu có kết quả\n','Bước này tùy chọn. Khi có cả hai ZIP, gắn chúng vào Kaggle và chạy riêng ô bên dưới. Có thể dùng CPU. Ô này kiểm tra các lượt rút ảnh theo từng seed và nhánh, sau đó tính chênh lệch FastDRO trừ CE cho từng chỉ số.']),dict(id='fastdro-pair',cell_type='code',metadata={},outputs=[],execution_count=None,source=extra.splitlines(True))])
file=N/'Spawrious_Log64_FastDRO_2xT4.ipynb'
file.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
print(file,file.stat().st_size)

