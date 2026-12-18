"""Create both compact offline-source notebooks from the shared bundle."""
import json,lzma,io,zipfile,base64,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
files=['historical.py','worker.py','merge.py','check_input.py','kaggle_inputs.py','matrix.csv',
       'protocol.json','b2_manifest.csv','assignments.npz','rank_agreement.csv','ot_cpu_diagnostic.csv',
       'features_manifest.json','rank_replication_manifest.json','assignment_invariants.csv','assign.py','extract.py']
code1="""# Đổi thành True chỉ khi gộp kết quả trên CPU.
MERGE_ONLY = False
PART = %d
from pathlib import Path
import os, sys, subprocess, hashlib, io, zipfile, lzma, base64, json
src=Path('/kaggle/temp/P1v2_code')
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
        results=[p.wait() for p in processes]
    finally:
        for p in processes:
            if p.poll() is None:p.terminate()
    if results!=[0,0]:raise RuntimeError(f'Worker exit codes {results}. Check P1v2_errors and resume this part.')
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
    fields=dict(cell_type=kind,source=s.splitlines(True),metadata={},id='p1-'+str(n))
    if kind=='code':
        compile(s,str(n),'exec')
        fields.update(execution_count=None,outputs=[])
    return fields
out={}
for part in (1,2):
    intro=f"""# NICO++ B2 · kNN đối chứng · Phần {part}/2

**15 lượt riêng, 2 T4, 8 + 7 lượt.** Gắn Track 1 NICO++ gốc ở Add Input, chọn GPU T4 ×2, bật Internet để lấy ResNet-50 V1 và bấm Run All. Nếu tắt Internet, gắn thêm resnet50-0676ba61.pth gốc. Chạy phần còn lại trong phiên khác. Hai phần dùng cùng dữ liệu và trọng số đã kiểm tra.

Mỗi lượt chạy 100 epoch. Dự trù khoảng 5 giờ 30 phút cho tám lượt trên GPU bận hơn, cộng thời gian chuẩn bị, ghi và chấm. Lưu trạng thái mỗi 10 epoch. Để tiếp tục sau gián đoạn, gắn thêm output đầy đủ có thư mục P1v2_part{part} của đúng phần này. Giữ các file .pt nếu muốn phân tích checkpoint sau này.

**Tải NICO_P1v2_part{part}_results.zip** trong Output. Chỉ mở chỉ số test sau khi có đủ hai phần. Để gộp, tạo bản sao CPU của một trong hai notebook, gắn hai ZIP kết quả, đặt MERGE_ONLY = True và Run All. Không cần ảnh khi gộp. Tải NICO_P1v2_joint_results.zip.

Tập chọn checkpoint có 358 ảnh, test có 1.792 ảnh. Cả 10 B đều chạy lại. Không dùng test để chọn epoch. Mục tiêu chính là WGA B_shared trừ F_alt dưới CE. Giá trị dương nghĩa là đảo thứ hạng gây giảm WGA so với xáo trộn.
"""
    contents=[('markdown',intro),('code',code1%part),('markdown','## 1 · Xác minh gói chung, ảnh và chạy thử CE cùng Fast-DRO'),('code',code2%params),('markdown','## 2 · Chạy hai GPU hoặc tổng hợp hai phần đã hoàn thành'),('code',code3)]
    obj=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'),language_info=dict(name='python')),cells=[cell(k,s,i) for i,(k,s) in enumerate(contents)])
    name=f'NICO_P1v2_Part{part}_2xT4.ipynb'
    b=json.dumps(obj,ensure_ascii=False,indent=1).encode()
    assert len(b)<1000000,len(b)
    (D/name).write_bytes(b)
    out[name]=dict(bytes=len(b),sha256=sha(b))
print(out)
(D/'release.json').write_text(json.dumps(dict(bundle=token,notebooks=out,lock='run_lock.json is created on each host after runtime checks'),indent=2))

