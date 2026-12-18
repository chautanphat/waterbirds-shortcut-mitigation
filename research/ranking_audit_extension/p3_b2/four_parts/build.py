"""Create four compact offline-source notebooks from the shared bundle."""
import json,lzma,io,zipfile,base64,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
files=['historical.py','worker.py','merge.py','check_input.py','kaggle_inputs.py','matrix.csv',
       'protocol.json','b2_manifest.csv','assignments.npz']
code1="""# Đổi thành True chỉ khi gộp kết quả trên CPU.
MERGE_ONLY = False
PART = %d
from pathlib import Path
import os, sys, subprocess, hashlib, io, zipfile, lzma, base64, json
src=Path('/kaggle/temp/P3x4_code')
src.mkdir(exist_ok=True,parents=True)
"""
code2="""blob=base64.b64decode('%s')
assert hashlib.sha256(blob).hexdigest()=='%s'
with zipfile.ZipFile(io.BytesIO(lzma.decompress(blob))) as archive:
    for fn in archive.namelist():
        assert Path(fn).name==fn
        (src/fn).write_bytes(archive.read(fn))
assert hashlib.sha256((src/'bundle.json').read_bytes()).hexdigest()=='%s'
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
def command(mode,*args):
    return [sys.executable,'-u',str(src/'worker.py'),mode,str(PART),*map(str,args)]
if not MERGE_ONLY:
    subprocess.run(command('prepare'),env=env,check=True)
"""
code3="""if not MERGE_ONLY:
    processes=[subprocess.Popen(command('train',lane),env=dict(env,CUDA_VISIBLE_DEVICES=str(lane))) for lane in (0,1)]
    try:
        import time
        while any(p.poll() is None for p in processes):
            if any(p.poll() not in (None,0) for p in processes):
                raise RuntimeError('Worker stopped. Check P3x4_errors before resuming.')
            time.sleep(3)
        results=[p.wait() for p in processes]
    finally:
        for p in processes:
            if p.poll() is None:p.terminate()
    if results!=[0,0]:raise RuntimeError(f'Worker exit codes {results}. Check P3x4_errors and resume this part.')
    subprocess.run(command('seal'),env=env,check=True)
else:
    subprocess.run(command('merge'),env=env,check=True)
"""
lock={f:sha((D/f).read_bytes()) for f in files}
lock['notebook_template']=sha((code1+code2+code3).encode())
(D/'bundle.json').write_text(json.dumps(lock,indent=2))
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w') as z:
    for f in files+['bundle.json']:z.writestr(zipfile.ZipInfo(f),(D/f).read_bytes())
blob=lzma.compress(buf.getvalue(),preset=6)
token=sha((D/'bundle.json').read_bytes())
params=(base64.b64encode(blob).decode(),sha(blob),token)
def cell(kind,s,n):
    fields=dict(cell_type=kind,source=s.splitlines(True),metadata={},id='p3-'+str(n))
    if kind=='code':
        compile(s,str(n),'exec')
        fields.update(execution_count=None,outputs=[])
    return fields
out={}
for part in (1,2,3,4):
    import csv
    rows=[r['job_id'] for r in csv.DictReader((D/'matrix.csv').read_text().splitlines()) if int(r['part'])==part]
    assert len(rows)==5
    intro=f"""# P3 · NICO++ B2 · Phần {part}/4

**5 lượt × 100 epoch · 2 T4 · dự kiến 2–2,5 giờ**. Mỗi phần chạy độc lập. Mục tiêu là đo mức Fast-DRO thay đổi hệ số loss của các ảnh có thứ hạng POTER gốc cao khi đảo (F) hoặc xáo trộn (B) trong từng nhóm.

| GPU | Thứ tự thực hiện |
|---|---|
| T4 số 0 | {' → '.join(rows[::2])} |
| T4 số 1 | {' → '.join(rows[1::2])} |

### Chạy phần {part}

1. Gắn NICO++ Track 1 gốc như P1. Giữ nguyên JPEG và đường dẫn. Chọn GPU T4 ×2 và bật Internet để lấy ResNet-50 V1, hoặc gắn resnet50-0676ba61.pth khi chạy offline.
2. Giữ `MERGE_ONLY = False` và bấm Run All. Kiểm tra hai dòng Smoke OK và thông báo Locked cho 5 lượt. Mỗi 10 epoch, log hiển thị WGA validation và thời gian ước tính còn lại của lượt đang chạy.
3. Tải **NICO_P3x4_part{part}_results.zip** từ Output. Nếu bị ngắt, gắn output đầy đủ có thư mục `P3x4_part{part}` và dữ liệu ảnh vào phiên mới để tiếp tục từ mốc đã lưu. Bản 4 phần có khóa riêng, không dùng checkpoint của bản 2 phần.

### Sau khi có cả bốn ZIP

Dùng bản sao CPU của một notebook bất kỳ trong bộ 4 phần. Gắn cả bốn ZIP gốc, đặt `MERGE_ONLY = True`, bấm Run All. Không cần ảnh khi gộp. Tải `NICO_P3x4_joint_results.zip`. So sánh U_F và U_F − U_B ở epoch 100 cùng tương tác I_R trên WGA. Hệ số loss không đo trực tiếp độ lớn gradient.
"""
    contents=[('markdown',intro),('code',code1%part),('markdown','## 1 · Xác minh gói chung, ảnh và chạy thử CE cùng Fast-DRO'),('code',code2%params),('markdown','## 2 · Chạy hai GPU hoặc gộp đủ bốn phần đã hoàn thành'),('code',code3)]
    obj=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'),language_info=dict(name='python')),cells=[cell(k,s,i) for i,(k,s) in enumerate(contents)])
    name=f'NICO_P3x4_Part{part}_2xT4.ipynb'
    b=json.dumps(obj,ensure_ascii=False,indent=1).encode()
    assert len(b)<1000000,len(b)
    (D/name).write_bytes(b)
    out[name]=dict(bytes=len(b),sha256=sha(b))
print(out)
(D/'release.json').write_text(json.dumps(dict(bundle=token,notebooks=out,lock='run_lock.json is created on each host after runtime checks'),indent=2))
