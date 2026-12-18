"""Create both compact offline-source notebooks from the shared bundle."""
import json,lzma,io,zipfile,base64,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
shared = D.parent / 'p1_clean'
files = ['historical.py','kaggle_inputs.py','worker.py','merge.py','check_input.py','matrix.csv',
         'P2_protocol.json','manifest.csv','assignments.npz','diagnostics.json','prepare.py']
def contents(name):
    folder = shared if name in ('historical.py', 'kaggle_inputs.py') else D
    return (folder/name).read_bytes()
code1="""# Đổi thành True chỉ khi gộp kết quả trên CPU.
MERGE_ONLY = False
PART = %d
from pathlib import Path
import os, sys, subprocess, hashlib, io, zipfile, lzma, base64, json
src=Path('/kaggle/temp/WB_P2_code')
src.mkdir(exist_ok=True,parents=True)
"""
code2="""blob=base64.b64decode('%s')
assert hashlib.sha256(blob).hexdigest()=='%s'
with zipfile.ZipFile(io.BytesIO(lzma.decompress(blob))) as archive:
    for fn in archive.namelist():
        assert Path(fn).name==fn
        (src/fn).write_bytes(archive.read(fn))
assert hashlib.sha256((src/'bundle.json').read_bytes()).hexdigest()=='%s'
env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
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
                raise RuntimeError('Worker failed. See WB_P2_errors and preserve checkpoints.')
            time.sleep(3)
        results=[p.returncode for p in processes]
    finally:
        for p in processes:
            if p.poll() is None:p.terminate()
    if results!=[0,0]:raise RuntimeError(f'Worker exit codes {results}. Check WB_P2_errors and resume this part.')
    subprocess.run(command('seal'),env=env,check=True)
else:
    subprocess.run(command('merge'),env=env,check=True)
"""
lock={f:sha(contents(f)) for f in files}
lock['notebook_template']=sha((code1+code2+code3).encode())
(D/'bundle.json').write_text(json.dumps(lock,indent=2))
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w') as z:
    for f in files+['bundle.json']:z.writestr(zipfile.ZipInfo(f),contents(f))
blob=lzma.compress(buf.getvalue(),preset=6)
token=sha((D/'bundle.json').read_bytes())
params=(base64.b64encode(blob).decode(),sha(blob),token)
def cell(kind,s,n):
    fields=dict(cell_type=kind,source=s.splitlines(True),metadata={},id='p2-'+str(n))
    if kind=='code':
        compile(s,str(n),'exec')
        fields.update(execution_count=None,outputs=[])
    return fields
out={}
for part in (1,2):
    intro=f"""# Waterbirds · P2 · Phần {part}/2

Chọn **GPU T4 ×2**, bật Internet và bấm **Run All**. Notebook tự tải Waterbirds từ Stanford và ResNet-50 V1. Nếu chạy ngoại tuyến, gắn thư mục ảnh gốc hoặc waterbird_complete95_forest2water2.tar.gz và resnet50-0676ba61.pth. Mỗi phần chạy 15 lượt trên hai GPU, chia 8 và 7 lượt, 100 epoch mỗi lượt. Chạy phần còn lại ở phiên riêng.

Giữ output đầy đủ để tiếp tục sau gián đoạn. Gắn lại output có thư mục WB_P2_part{part} vào đúng notebook và chạy lại. Lưu trạng thái mỗi 10 epoch. Tải **Waterbirds_P2_part{part}_results.zip** khi xong. File ZIP nhỏ chỉ dùng để phân tích.

Sau khi có đủ hai ZIP, gắn cả hai vào bản sao CPU của một notebook, đặt MERGE_ONLY = True và Run All để lấy Waterbirds_P2_joint_results.zip. Nếu Kaggle giải nén ZIP tự động, gửi lại hai ZIP gốc để gộp cục bộ.

Giữ nguyên train và test chính thức. Trong 1.199 ảnh validation, 100 ảnh tạo reference và 1.099 ảnh chọn checkpoint. Phép thử chính đo WGA của B trừ F dưới CE. Hai phần dùng cùng vector xác suất OT được tạo trước khi huấn luyện.
"""
    sections=[('markdown',intro),('code',code1%part),('markdown','## 1 · Xác minh gói chung, ảnh và chạy thử CE cùng Fast-DRO'),('code',code2%params),('markdown','## 2 · Chạy hai GPU hoặc tổng hợp hai phần đã hoàn thành'),('code',code3)]
    obj=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'),language_info=dict(name='python')),cells=[cell(k,s,i) for i,(k,s) in enumerate(sections)])
    name=f'Waterbirds_P2_Part{part}_2xT4.ipynb'
    b=json.dumps(obj,ensure_ascii=False,indent=1).encode()
    assert len(b)<1000000,len(b)
    (D/name).write_bytes(b)
    out[name]=dict(bytes=len(b),sha256=sha(b))
print(out)
(D/'release.json').write_text(json.dumps(dict(bundle=token,notebooks=out,lock='run_lock.json is created on each host after runtime checks'),indent=2))

