# Built by assemble.py. No pip/network dependency beyond optional ImageNet weights.
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w') as z:
    for fn in files+['bundle.json']:z.writestr(zipfile.ZipInfo(fn),(S/fn).read_bytes())
packed=lzma.compress(buf.getvalue())
token=sha((S/'bundle.json').read_bytes())
cells=[]
def cell(kind,s,hide=False):
    meta={'jupyter':{'source_hidden':True}} if hide else {}
    x=dict(cell_type=kind,metadata=meta,id='lava-b2-%02d'%len(cells),source=s.strip().splitlines(True))
    if kind=='code':
        compile(s.strip(),x['id'],'exec')
        x.update(outputs=[],execution_count=None)
    cells.append(x)
def md(s):cell('markdown',s)
def code(s):cell('code',s)
md("""# NICO++ B2 · LAVA · A/B/F
**5 seed × 3 cách gán × 100 epoch · ResNet-50 CE · 2 Tesla T4 · tự khôi phục**

Câu hỏi chính là liệu gán theo giá trị LAVA có tăng worst-group accuracy so với một phép xáo cố định bên trong từng nhóm hay không. G là gain, R là reversal cost và D đo chênh lệch R − G. Kết quả sẽ xuất hiện sau khi chạy xong cả 15 mô hình.

### Lần đầu
1. Chọn **GPU T4 ×2**. Add Input bộ **NICO++ Track 1 gốc** như P4/P5A, dạng cây ảnh hoặc ZIP. Đã nhúng split, điểm LAVA và xác suất. Không cần file features, output POTER hay thêm thư viện.
2. Bật **Internet** để torchvision tải ResNet-50 ImageNet V1, hoặc gắn file **resnet50-0676ba61.pth** nếu offline. Nên còn ít nhất 8 GB trong working và đủ chỗ cho ảnh ở temp.
3. **Run All**. Kiểm tra thông báo Smoke OK, Locked 15 fits và hai hàng đợi 8 + 7. Ngân sách tham khảo 5,5–6,5 giờ từ các lượt NICO++ CE trước, tùy tốc độ máy.

### Nếu bị ngắt
- **Cùng phiên**, bấm Run All. Notebook kiểm tra từng lượt, bỏ qua lượt đã hoàn tất và khôi phục checkpoint hợp lệ mới nhất. Lưu mỗi 5 epoch, giữ thêm một bản dự phòng.
- **Phiên khác**, lưu output trước khi phiên cũ kết thúc. Add Input ảnh gốc và output có thư mục **NICO_LAVA_runs** hoặc **NICO_LAVA_resume.zip**. Chạy lại chính notebook này. Dùng output của bạn từ đúng phiên bản. Đừng chỉ gắn ZIP kết quả cuối.
- Nếu phiên bị xóa trước khi lưu output, notebook không thể lấy lại dữ liệu đã mất. Có thể đặt SESSION_HOURS thấp hơn thời gian còn lại để chủ động dừng và đóng gói. Chừa thời gian ghi output. Mốc thời gian được tính từ cell cấu hình.
""")
code("""SESSION_HOURS = 9.0  # Đổi thành ví dụ 4.0 nếu muốn chia phiên. None để chạy tới khi xong.
EXPORT_RESUME_ZIP = True  # Chỉ tạo ZIP này khi dừng sớm có kiểm soát
import base64, hashlib, io, json, lzma, os, shutil, subprocess, sys, threading, time, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import display, FileLink
started=time.time()
work=Path('/kaggle/working')
inputs=Path('/kaggle/input')
temp=Path('/kaggle/temp')
src=temp/'nico_lava_abf_v1'
root=work/'NICO_LAVA_runs'
stop=work/'NICO_LAVA_STOP'
assert work.is_dir() and inputs.is_dir(), 'Run on Kaggle with NICO++ Track 1 attached.'
assert SESSION_HOURS is None or SESSION_HOURS>0
src.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',
         MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LAVA_INPUT=str(inputs),LAVA_TEMP=str(temp),LAVA_WORK=str(work))
env.pop('LAVA_ARCHIVE_ROOT',None)
env['LAVA_DEADLINE']=str(started+SESSION_HOURS*3600 if SESSION_HOURS else float('inf'))
def cmd(mode,*args):
    return [sys.executable,'-u',str(src/'worker.py'),mode,'1',*map(str,args)]
def pump(proc,name):
    for line in proc.stdout: print(name,line.rstrip(),flush=True)
def run(mode):
    proc=subprocess.Popen(cmd(mode),env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
    try:
        pump(proc,'')
        if proc.wait():raise RuntimeError(mode+' failed. Read the log above.')
    finally:
        if proc.poll() is None:proc.terminate();proc.wait()
def link(p):
    display(FileLink(p.name if work==Path.cwd() else str(p)))
print('Working:',work,'| session budget:',SESSION_HOURS,'hours')""")
md("""## 1 · Kiểm tra dữ liệu và phương pháp

[Just et al., LAVA (ICLR 2023)](https://arxiv.org/abs/2305.00054), công thức (1) và (3). Từ 5.400 ảnh train và 300 ảnh tham chiếu nghịch lớp–bối cảnh, dùng đặc trưng ResNet-50 ImageNet V1 đóng băng, khoảng cách Euclid chia cho trung bình, W1 điều kiện theo lớp chính xác và c = 1. Giải bài toán OT toàn cục bằng Sinkhorn ε = 0,1. Giá trị từng điểm là âm của gradient đã hiệu chỉnh. Không dùng 358 ảnh chọn checkpoint hoặc 1.792 ảnh test để tính điểm.

**Chuyển LAVA thành sampler cho thí nghiệm này.** Chuẩn hóa median/MAD trong lớp, softmax, clip 20, khôi phục tổng mỗi lớp bằng 1/6, điều chỉnh nhiệt độ tới ESS/Emax = 0,43. A dùng trực tiếp các xác suất LAVA này. B xáo một lần trong mỗi nhóm bằng luồng RNG riêng theo seed. F đảo thứ tự trong nhóm, xử lý hòa theo ID. Kiểm tra đủ 36 danh sách trước khi train. POTER chỉ được dùng để so tương quan trong báo cáo chẩn đoán.

Cell thu gọn chứa mã Python, manifest, ma trận xác suất và checksum. Bản sao code tính điểm ở score.py. Kết quả test không được nhúng.
""")
cell('code',"""packed=base64.b64decode('%s')
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(packed)=='%s'
with zipfile.ZipFile(io.BytesIO(lzma.decompress(packed))) as z:
    for f in z.namelist():
        assert f==Path(f).name
        (src/f).write_bytes(z.read(f))
token=sha((src/'bundle.json').read_bytes())
assert token=='%s'
for f,h in json.loads((src/'bundle.json').read_bytes()).items():assert sha((src/f).read_bytes())==h
print('Verified',token)"""%(base64.b64encode(packed).decode(),sha(packed),token),True)
code("""jobs=pd.read_csv(src/'matrix.csv')
assert len(jobs)==jobs.job_id.nunique()==15
info=json.loads((src/'score_info.json').read_bytes())
print('ESS',round(info['ess'],2),'| temperature',round(info['temperature'],6),'| marginal L1',info['marginal_L1'])
print('Spearman theo nhóm giữa xác suất LAVA và POTER, trung bình',round(info['group_mean_spearman'],4))
display(pd.DataFrame({f'T4 {i}':jobs.loc[jobs.lane==i,'job_id'].reset_index(drop=True) for i in [0,1]}).fillna('—'))
print('Mã tính điểm, huấn luyện, khôi phục và phân tích nằm ở',src)
# Để xem mã, bỏ dấu # ở dòng tiếp theo
# print((src/'score.py').read_text())""")
md("""## 2 · Tìm checkpoint và kiểm tra đầu vào
Nếu gắn file ZIP dự phòng, cell này đọc đúng các file cần thiết. Các output dạng thư mục được worker tìm tự động. Trước khi train, worker kiểm tra checksum dữ liệu gốc, class mass, ESS, hoán vị, cập nhật thử một batch và thử lưu/nạp trạng thái.""")
code("""def restore_archive():
    archives=list(inputs.rglob('NICO_LAVA_resume.zip'))
    if not archives:return
    if len(archives)>1:raise ValueError('Chỉ gắn một ZIP resume, hoặc dùng output đã giải nén.')
    from tempfile import mkdtemp
    target=Path(mkdtemp(prefix='lava_resume_',dir=temp))
    allowed={'run_lock.json'}|{j+'/'+f for j in jobs.job_id for f in
        ('complete.json','history.json','best.pt','e100.pt','resume.pt','previous.pt','trace.npz')}
    with zipfile.ZipFile(archives[0]) as z:
        lock=json.loads(z.read('NICO_LAVA_runs/run_lock.json'))
        if lock['bundle']!=token:raise ValueError('Resume ZIP khác phiên bản.')
        wanted=[(fi,fi.filename[len('NICO_LAVA_runs/'):]) for fi in z.infolist() if fi.filename.startswith('NICO_LAVA_runs/')]
        assert sum(fi.file_size for fi,k in wanted)<6_000_000_000
        for fi,k in wanted:
            if k not in allowed:continue
            dest=target/k
            dest.parent.mkdir(parents=True,exist_ok=True)
            with z.open(fi) as a,dest.open('wb') as b:shutil.copyfileobj(a,b,1<<20)
    env['LAVA_ARCHIVE_ROOT']=str(target)
    print('Loaded backup',archives[0])
restore_archive()
run('prepare')""")
md("""## 3 · Chạy 2 GPU song song

Mỗi GPU chạy một mô hình tại một thời điểm. Mỗi epoch dùng cùng quy tắc tạo seed như P4A. Chọn checkpoint theo validation WGA, tiếp đến micro accuracy, sau cùng là epoch sớm nhất. Sau 2 epoch mỗi lượt có ước tính thời gian. Nếu dừng thủ công, chờ hai worker lưu xong rồi chạy cell đóng gói bên dưới nếu cần.""")
code("""def launch():
    stop.unlink(missing_ok=True)
    procs=[]
    try:
        for lane in (0,1):
            proc=subprocess.Popen(cmd('train',lane),env=dict(env,CUDA_VISIBLE_DEVICES=str(lane)),
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
            procs.append(proc)
            threading.Thread(target=pump,args=(proc,f'[T4 {lane}]'),daemon=True).start()
        while True:
            codes=[p.poll() for p in procs]
            if any(c not in (None,0) for c in codes):
                raise RuntimeError(f'Worker failure {codes}. Keep NICO_LAVA_runs and inspect the log before rerunning.')
            if all(c==0 for c in codes):break
            time.sleep(3)
    except KeyboardInterrupt:
        print('Đang dừng sau epoch hiện tại. Vui lòng chờ ghi checkpoint.')
    finally:
        if any(p.poll() is None for p in procs):stop.touch()
        for p in procs:
            try:p.wait(timeout=180)
            except subprocess.TimeoutExpired:
                p.terminate()
                try:p.wait(timeout=45)
                except subprocess.TimeoutExpired:p.kill();p.wait()
launch()
print('Elapsed hours:',round((time.time()-started)/3600,2))""")
md("""## 4 · Đóng gói phiên chưa xong hoặc chấm test khi đủ 15 lượt

Khi chưa xong, lưu cả output có thư mục NICO_LAVA_runs. File NICO_LAVA_resume.zip là lựa chọn thay thế. Khi đủ 15 lượt, kết quả gọn để phân tích nằm trong **NICO_LAVA_results.zip**.""")
code("""def archive_run():
    dest=work/'NICO_LAVA_resume.zip'
    tmp=dest.with_suffix('.tmp')
    files=[root/'run_lock.json']
    for j in jobs.job_id:
        folder=root/j
        if (folder/'complete.json').exists():
            names=['complete.json','history.json','best.pt','e100.pt','trace.npz']
        else:names=['resume.pt','previous.pt','e100.pt']
        files.extend(folder/f for f in names if (folder/f).is_file())
    if shutil.disk_usage(work).free<sum(p.stat().st_size for p in files)+100_000_000:
        print('Không đủ chỗ cho bản ZIP phụ. Giữ trọn thư mục NICO_LAVA_runs.');return
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_STORED,allowZip64=True) as z:
        for p in files:z.write(p,p.relative_to(work).as_posix())
    tmp.replace(dest)
    link(dest)
done_jobs=[j for j in jobs.job_id if (root/j/'complete.json').exists()]
print('Completed',len(done_jobs),'/ 15')
if len(done_jobs)<15:
    print('Chưa chấm test. Lưu output, thêm lại vào Input cùng NICO++ và Run All.')
    print('Remaining:',[j for j in jobs.job_id if j not in done_jobs])
    if EXPORT_RESUME_ZIP:archive_run()
else:
    run('seal')
    result=work/'NICO_LAVA_results.zip'
    with zipfile.ZipFile(result) as z:
        assert z.testzip() is None
        tables={k:pd.read_csv(z.open('tables/'+k+'.csv')) for k in ['summary','paired','training_audit']}
    assert len(tables['training_audit'])==15
    print('WGA theo seed, checkpoint được chọn trên validation')
    display(tables['paired'].query("sample=='primary' and stage=='selected' and metric=='wga'").round(3))
    print('Kết quả 5 seed, khoảng t ghép cặp 95%')
    display(tables['summary'].query("sample=='primary' and stage=='selected' and metric in ['wga','macro']").round(3))
    print(result,round(result.stat().st_size/1e6,1),'MB')
    link(result)""")
md("""## Đọc kết quả
- A, B, F là độ chính xác tính theo %. G = A − B, R = B − F, D = R − G và A − F tính bằng điểm phần trăm. Cột positive đếm số seed có đại lượng dương.
- **tables/paired.csv** chứa từng seed. **tables/summary.csv** báo trung bình, SD và khoảng t theo 5 seed. WGA được lấy riêng trên từng mô hình trước khi tính hiệu. Macro là trung bình đều 36 nhóm.
- **primary** có 1.792 bản ghi, **unique** có 1.788 ảnh phân biệt. **selected** là phân tích chính, **e100** kiểm tra độ nhạy. File group_diagnostics.csv trong protocol báo độ tương quan với POTER và coverage.
- ZIP cuối chứa dự đoán, lịch sử, trace, mã nguồn và trọng số lấy mẫu. Các file mô hình để resume nằm riêng trong NICO_LAVA_runs. Không dùng test để chọn lại nhiệt độ, seed, phép xáo hoặc epoch.
""")
nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python'},'kaggle':{'isGpuEnabled':True,'isInternetEnabled':True,'language':'python','sourceType':'notebook'}},cells=cells)
path=D.parents[2]/'notebooks'/'NICO_LAVA_ABF_5seeds_2xT4_AutoResume.ipynb'
path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
print(path,path.stat().st_size,len(cells))
