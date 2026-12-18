from pathlib import Path
import zipfile, json, hashlib, io
import numpy as np
import pandas as pd
from scipy.stats import t
from IPython.display import display, FileLink

def find_result(tag):
    work=Path('/kaggle/working')
    inputs=Path('/kaggle/input')
    name=tag+'_results.zip'
    if (work/name).is_file():return work/name
    matches=list(inputs.rglob(name))
    if not matches:
        for p in inputs.rglob('run_lock.json'):
            root=p.parent
            if (root/'tables/paired.csv').is_file() and (root/'protocol/protocol.json').is_file():
                if json.loads((root/'protocol/protocol.json').read_bytes())['id']==tag+'_log64_v1':
                    matches.append(root)
    if len(matches)>1:
        print('Có nhiều phiên bản',tag,'— chỉ gắn một bộ kết quả nếu muốn so sánh.')
        return None
    return matches[0] if matches else None

def read_result(path,tag):
    archive=zipfile.ZipFile(path) if path.is_file() else None
    def read(k):
        return archive.read(k) if archive else (path/k).read_bytes()
    try:
        cfg=json.loads(read('protocol/protocol.json'))
        assert cfg['id']==tag+'_log64_v1'
        lock=read('protocol/bundle.json')
        assert hashlib.sha256(lock).hexdigest()==json.loads(read('run_lock.json'))['bundle']
        hashes=json.loads(lock)
        for fn in ('manifest.csv','spaw.npz','protocol.json','matrix.csv'):
            assert hashlib.sha256(read('protocol/'+fn)).hexdigest()==hashes[fn]
        draws=pd.read_csv(io.BytesIO(read('tables/draws.csv'))).set_index(['seed','arm']).sort_index()
        expected=pd.MultiIndex.from_product([range(41001,41006),list('ABF')],names=['seed','arm'])
        assert draws.index.equals(expected)
        for seed,arm in expected:
            with np.load(io.BytesIO(read(f'{arm}_{seed}/trace.npz')),allow_pickle=False) as arr:
                ids=arr['idx'].astype('<i2')
                assert ids.shape==(100,2000) and hashlib.sha256(ids.tobytes()).hexdigest()==draws.loc[(seed,arm),'draw_sha256']
        p=pd.read_csv(io.BytesIO(read('tables/paired.csv'))).set_index(['split','stage','seed']).sort_index()
        assert p.index.equals(pd.MultiIndex.from_product([['audit','test'],['e100','selected'],range(41001,41006)]))
        assert np.allclose(p.R,p.B-p.F) and np.allclose(p.G,p.A-p.B) and np.allclose(p.D,p.R-p.G)
        return p,draws,hashlib.sha256(lock).hexdigest(),cfg
    finally:
        if archive:archive.close()

def compare(ce,dro,work):
    p0,d0,key,_=read_result(ce,'SpawCE')
    p1,d1,_,cfg=read_result(dro,'SpawFastDRO')
    if key!=cfg['paired_ce_bundle'] or not d0.draw_sha256.equals(d1.draw_sha256):
        raise ValueError('Phiên bản CE hoặc thứ tự lấy mẫu không khớp. Chưa tính chênh lệch.')
    metrics=['R','G','D']
    delta=(p1[metrics]-p0[metrics]).reset_index()
    rows=[]
    for (split,stage),q in delta.groupby(['split','stage']):
        for k in metrics:
            m=q[k].mean()
            h=t.ppf(.975,4)*q[k].std(ddof=1)/np.sqrt(5)
            rows.append(dict(split=split,stage=stage,metric=k,mean_delta_pp=m,lo95=m-h,hi95=m+h,n=5))
    table=pd.DataFrame(rows)
    out=work/'SpawFastDRO_vs_CE.zip'
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('FastDRO_minus_CE_by_seed.csv',delta.to_csv(index=False))
        z.writestr('intervals.csv',table.to_csv(index=False))
        z.writestr('matched_draws.csv',d0[['draw_sha256']].to_csv())
    print('Đã đối chiếu 15/15 lịch lấy mẫu. Chênh lệch FastDRO − CE tính theo điểm phần trăm.')
    display(table.query("split=='test' and stage=='selected'"))
    display(FileLink(out.name if out.parent==Path.cwd() else str(out)))
    return out

ce_path=find_result('SpawCE')
dro_path=find_result('SpawFastDRO')
if ce_path and dro_path:
    comparison=compare(ce_path,dro_path,Path('/kaggle/working'))
else:
    print('Bỏ qua so sánh. Khi có SpawCE_results.zip và SpawFastDRO_results.zip, gắn cả hai rồi chạy riêng ô này.')

