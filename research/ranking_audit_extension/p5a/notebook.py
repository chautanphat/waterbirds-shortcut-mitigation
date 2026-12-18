# Executed by build.py after locking all inputs.
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w') as z:
    for n in files+['bundle.json']:z.writestr(zipfile.ZipInfo(n),(D/n).read_bytes())
packed=lzma.compress(buf.getvalue())
token=sha((D/'bundle.json').read_bytes())
intro="""# P5A · Độ ổn định khi xáo trộn trong nhóm

**NICO++ B2 · ResNet-50 CE · ESS/Emax 0,43 · 20 lượt mới × 100 epoch**

Câu hỏi là mức phạt khi đảo thứ hạng có còn lớn hơn lợi ích khi giữ thứ hạng OT nếu thay các hoán vị B của P4. Mỗi training seed có bốn hoán vị ngẫu nhiên mới, cố định suốt 100 epoch. Notebook đã chứa phân phối, split và dự đoán kiểm tra của 15 mô hình A/B/F từ P4A CE. Chỉ huấn luyện thêm B.

### Chạy trên Kaggle

1. Gắn lại **NICO++ Track 1 gốc** như P4 Part 1–3. Có thể dùng thư mục ảnh hoặc track_1.zip. Không cần gắn các ZIP P4.
2. Chọn **GPU T4 ×2**, bật Internet để tải trọng số ResNet-50 V1 hoặc gắn resnet50-0676ba61.pth khi offline. Cần ít nhất 6 GB trống trong working và chỗ cho ảnh ở temp.
3. **Run All**. Khi thấy Smoke OK, Locked và hai hàng đợi 10 lượt là đã vào đúng cấu hình. Ước tính 6,5–7,5 giờ nếu tốc độ tương tự P4. Thời gian có thể thay đổi.
4. Cuối phiên tải **P5A_results.zip**. Không cần gộp notebook hay chạy thêm bước tính test.

### Khi bị ngắt

Lưu checkpoint mỗi 10 epoch. Trong cùng phiên, bấm Run All để bỏ qua lượt hoàn tất và chạy tiếp từ checkpoint gần nhất. Sang phiên khác, gắn **toàn bộ output** đã lưu chứa thư mục P5A_runs cùng ảnh gốc. Chỉ gắn một phiên cũ. ZIP kết quả cuối không chứa trọng số để resume. Nếu phiên mất ổ đĩa trước khi lưu output thì không thể phục hồi từ phiên đó.
"""
config="""from pathlib import Path
import base64, hashlib, io, json, lzma, os, subprocess, sys, threading, time, zipfile
import pandas as pd
from IPython.display import display, FileLink
work=Path('/kaggle/working')
src=Path('/kaggle/temp/P5A_source')
src.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',P5_INPUT='/kaggle/input',P5_WORK=str(work),P5_TEMP='/kaggle/temp')
def args(mode,*rest):
    return [sys.executable,'-u',str(src/'worker.py'),mode,'1',*map(str,rest)]
def pump(proc,label):
    for line in proc.stdout:
        print(label,line.rstrip(),flush=True)
def run(mode):
    q=subprocess.Popen(args(mode),env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
    try:
        pump(q,'')
        if q.wait():raise RuntimeError(mode+' failed. Read the log above.')
    finally:
        if q.poll() is None:q.terminate()
"""
payload="""# Gói nén chỉ gồm mã, vector, manifest, giao thức và dự đoán P4. Kiểm tra SHA-256 trước khi thực thi.
packed=base64.b64decode('%s')
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(packed)=='%s'
with zipfile.ZipFile(io.BytesIO(lzma.decompress(packed))) as z:
    for fn in z.namelist():
        assert Path(fn).name==fn
        (src/fn).write_bytes(z.read(fn))
assert sha((src/'bundle.json').read_bytes())=='%s'
for name,h in json.loads((src/'bundle.json').read_bytes()).items():
    assert sha((src/name).read_bytes())==h
jobs=pd.read_csv(src/'matrix.csv')
assert jobs.job_id.nunique()==len(jobs)==20
print('P5A protocol OK. Historical controls are embedded.')
display(pd.DataFrame({'GPU '+str(i): jobs[jobs.lane==i].job_id.tolist() for i in (0,1)},index=range(1,11)))
print(json.loads((src/'protocol.json').read_bytes())['primary'])
"""%(base64.b64encode(packed).decode(),sha(packed),token)
train="""procs=[]
start=time.monotonic()
try:
    for lane in (0,1):
        proc=subprocess.Popen(args('train',lane),env=dict(env,CUDA_VISIBLE_DEVICES=str(lane)),
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
        procs.append(proc)
        threading.Thread(target=pump,args=(proc,'T4-'+str(lane)),daemon=True).start()
    while True:
        codes=[proc.poll() for proc in procs]
        if any(code not in (None,0) for code in codes):
            raise RuntimeError(f'Worker exit codes {codes}. Keep P5A_runs, resolve the error and Run All again.')
        if all(code==0 for code in codes):break
        time.sleep(4)
finally:
    for proc in procs:
        if proc.poll() is None:proc.terminate()
    for proc in procs:proc.wait()
print('20/20 training jobs ready. Elapsed hours',round((time.monotonic()-start)/3600,2))
"""
end="""run('seal')
result=work/'P5A_results.zip'
with zipfile.ZipFile(result) as z:
    assert z.testzip() is None
    frames={k:pd.read_csv(io.BytesIO(z.read('tables/'+k+'.csv'))) for k in ('contrasts','shuffle_spread','training_audit')}
assert len(frames['training_audit'])==20
print('Selected checkpoints · 1,792 test rows · paired seed intervals')
display(frames['contrasts'].query("sample=='primary' and stage=='selected'")[['scheme','effect','mean','lo95','hi95','positive']].round(3))
display(frames['shuffle_spread'].query("sample=='primary' and stage=='selected'").round(3))
print(result.name,round(result.stat().st_size/1e6,2),'MB')
display(FileLink(result.name if Path.cwd()==work else str(result)))
"""
footer="""### Đọc kết quả

- A giữ thứ hạng OT. F đảo thứ hạng trong từng nhóm. B dùng một hoán vị cố định trong mỗi lượt.
- Tính WGA riêng cho từng mô hình rồi trung bình B trong từng seed. historical là B cũ, all5 là trung bình cả năm, fresh4 chỉ dùng bốn B mới. Số seed huấn luyện vẫn là 5. Không chọn permutation có điểm cao nhất.
- R = B − F, G = A − B, D = R − G. Xem khoảng t ghép cặp 95% của R trước, sau đó D nếu cận dưới R dương. G có khoảng chứa 0 nghĩa là chưa phân biệt được hướng lợi ích. Kiểm tra fresh4 để đánh giá ảnh hưởng của các hoán vị cũ.
- within_seed_sd là độ lệch chuẩn gộp của WGA khi thay permutation trong cùng seed. Nó cũng có thể chứa nhiễu số học. between_seed_var_mom là ước lượng phương sai theo mô hình hiệu ứng ngẫu nhiên lồng nhau, có thể âm khi số seed nhỏ. Không diễn giải nó là tỷ lệ đóng góp nhân quả.
- Các bảng selected là kết quả chính. e100 và tập 1.788 ảnh khác nhau dùng để kiểm tra độ nhạy. Khoảng bootstrap theo ảnh giữ mô hình cố định, tách riêng khỏi khoảng theo seed. Các phép so sánh dùng lại A và F nên đây là kiểm tra độ bền của P4, không phải replication độc lập.
"""
cells=[]
for kind,content in [('markdown',intro),('code',config),('markdown','## 1 · Giải nén và xác minh phiên bản đã khóa'),('code',payload),('markdown','## 2 · Kiểm tra ảnh, phân phối lấy mẫu và một bước cập nhật'),('code',"run('prepare')"),('markdown','## 3 · Huấn luyện song song trên hai T4'),('code',train),('markdown','## 4 · Khóa checkpoint, chấm test và xuất P5A_results.zip'),('code',end),('markdown',footer)]:
    x=dict(cell_type=kind,id='p5a-'+str(len(cells)),metadata={},source=content.splitlines(True))
    if kind=='code':
        compile(content,'cell','exec')
        x.update(execution_count=None,outputs=[])
    if content==payload:x['metadata']={'jupyter':{'source_hidden':True}}
    cells.append(x)
nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'),language_info=dict(name='python')),cells=cells)
name='P5A_NICO_MultiShuffle_2xT4.ipynb'
(D/name).write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
print('Notebook',name,(D/name).stat().st_size,token)
