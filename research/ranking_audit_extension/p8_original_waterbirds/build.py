import io,zipfile,base64,json,hashlib,sys,tempfile,os
from pathlib import Path
D=Path(__file__).resolve().parent
name='P8_Original_POTER_Waterbirds_2xT4'
files='diagnostics.json protocol.json frozen.npz metadata.csv upstream.py freeze.py common.py experiment.py train.py report.py driver.py inputs.py README.md'.split()
buff=io.BytesIO()
with zipfile.ZipFile(buff,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as f:
    for fn in files:f.write(D/fn,fn)
raw=buff.getvalue()
cells=[]
def add(kind,source):
    c=dict(cell_type=kind,metadata={},id='p8-%02d'%len(cells),source=source.strip().splitlines(keepends=True))
    if kind=='code':c.update(outputs=[],execution_count=None)
    cells.append(c)
def md(s):add('markdown',s.replace('§',chr(96)))
def code(s):add('code',s)
md("""
# P8 · Original POTER on Waterbirds
**Kaggle · 2 × T4 · 5 paired seeds · 15 fits · 300 epochs**

Mục tiêu là đo lợi ích của ranking POTER so với hoán vị trong cùng nhóm ở cấu hình Waterbirds do tác giả công bố. So sánh chính là $G=W_A-W_B$ trên test, chọn checkpoint bằng validation WGA.

| Lượt | Trọng số đưa vào sampler |
|---|---|
| A | POTER sau clipping |
| B | Xáo trộn trong từng nhóm, một lần cho mỗi seed |
| F | Đảo thứ tự trong từng nhóm, dùng ID ảnh để xử lý trường hợp bằng nhau |

**Lần đầu** chọn GPU T4 ×2, bật Internet và bấm Run All. Nếu chạy offline, gắn file Stanford §waterbird_complete95_forest2water2.tar.gz§ và §resnet50-0676ba61.pth§. Có thể dùng cây thư mục chứa đủ JPEG gốc. Notebook kiểm tra mã băm trước khi train.

**Từ phiên thứ hai** lưu Output phiên trước rồi thêm Output đó vào Input của phiên mới, hoặc gắn riêng §P8_WB_resume.zip§. Giữ nguyên cấu hình và bấm Run All. Chỉ nạp checkpoint do chính bạn tạo. Khi đủ 15 lượt hãy lấy **P8_WB_results.zip**.
""")
md("""
## 1 · Cấu hình phiên
§PART = 0§ tự lấy việc còn thiếu. Để dư thời gian cho lưu Output. Nếu phiên chỉ còn 6 giờ, đặt §SESSION_HOURS = 5§. Khi tắt máy đột ngột, dữ liệu chưa lưu có thể mất.

- §train§ chạy mỗi GPU một mô hình. Tự lưu sau epoch 1, mỗi 5 epoch và khi dừng có kế hoạch.
- §merge§ dùng CPU để gộp các Output riêng. Nếu chưa đủ 15 lượt, dùng ZIP tích lũy làm Input rồi chuyển về §train§.
- §check§ chỉ kiểm tra metadata và các vector A/B/F đã đóng gói. Không tải ảnh và không train.
""")
code("""
MODE = "train"
PART = 0                # Mặc định 0. Có thể chọn riêng 1 đến 8 theo bảng cuối.
SESSION_HOURS = 10.0    # Đặt thấp hơn thời gian còn lại của phiên
WORKERS_PER_GPU = 2     # Nếu gặp lỗi shared memory, giảm còn 1 hoặc 0
""")
md("""
## 2 · Bộ mã và trọng số cố định
Metadata, mã POTER, các vector trọng số và chương trình train nằm trong cell này. Không cần clone repository. Xem mã sau khi giải gói trong thư mục §src§.
""")
code("""
import os, sys, hashlib, io, base64, zipfile, subprocess, json
from pathlib import Path
src = Path('/kaggle/temp/P8_source')
src.mkdir(exist_ok=True, parents=True)
def unpack_p8(encoded, digest):
    data = base64.b64decode(encoded)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("P8 bundle checksum")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for fn in archive.namelist():
            if Path(fn).name != fn: raise ValueError(fn)
            (src / fn).write_bytes(archive.read(fn))
    print("P8 ready", src, digest[:16])
unpack_p8('"""+base64.b64encode(raw).decode()+"', '"+hashlib.sha256(raw).hexdigest()+"')")
md("""
## 3 · Chạy hai GPU và lưu tiến độ
Log hiển thị seed, nhánh A/B/F, epoch, validation WGA và thời gian dự kiến còn lại của từng lượt. Kiểm tra danh sách §Queue§ khi chạy tiếp.
""")
code("""
if MODE not in ('train','merge','check') or PART not in range(9) or WORKERS_PER_GPU not in (0,1,2,3,4):
    raise ValueError('Kiểm tra cấu hình ở cell đầu')
env = dict(os.environ, P8_MODE=MODE, P8_PART=str(PART), P8_MINUTES=str(60*SESSION_HOURS),
           P8_WORKERS=str(WORKERS_PER_GPU), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
           OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
proc = subprocess.Popen([sys.executable, '-u', str(src/'driver.py')], env=env,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
try:
    for line in proc.stdout:
        print(line.rstrip(), flush=True)
    if proc.wait():
        raise RuntimeError('P8 dừng do lỗi. Xem log phía trên và giữ lại P8_state nếu có.')
except KeyboardInterrupt:
    proc.send_signal(2)
    proc.wait()
    raise
""")
code("""
if MODE != 'check':
    from IPython.display import FileLink, display
    work = Path('/kaggle/working')
    for fn in ('P8_WB_results.zip','P8_WB_resume.zip'):
        if (work/fn).is_file():
            print('Đã đủ 15 lượt.' if 'results' in fn else 'Lưu ZIP này và thêm vào Input của phiên tiếp theo.')
            display(FileLink(fn))
            break
""")
md("""
## 4 · Đọc kết quả
§summary.csv§ chứa trung bình và khoảng tin cậy 95% theo 5 seed ghép cặp. Lọc §endpoint=selected§, §metric=wga§, §term=G§ để xem so sánh chính. §paired.csv§ có từng seed. §runs.csv§ có độ chính xác theo nhóm. §validation.csv§ và §test_predictions.csv§ phục vụ kiểm tra độc lập.

$R=B-F$, $G=A-B$, $D=R-G$. Group macro là trung bình đều của bốn nhóm. Chỉ số chính dùng epoch sớm nhất đạt validation WGA cao nhất. Báo cáo thêm epoch 300.

| Part tùy chọn | Hai lượt train |
|---|---|
| 1 | A 81001 · B 81001 |
| 2 | F 81001 · A 81002 |
| 3 | B 81002 · F 81002 |
| 4 | A 81003 · B 81003 |
| 5 | F 81003 · A 81004 |
| 6 | B 81004 · F 81004 |
| 7 | A 81005 · B 81005 |
| 8 | F 81005 |

**Phạm vi tái lập** dùng cấu hình cố định §f_power=0.1§, §clip_cap=20§, §reg_scale=0.03§ trong [POTER](https://github.com/Sung-Ho-Jo/POTER). Không lặp lại tìm kiếm siêu tham số. 599 ảnh xung đột trong tập validation cũng thuộc tập 1.199 ảnh dùng chọn checkpoint. Vòng train được viết lại để ghép seed và chạy tiếp. Xem §README.md§ trong ZIP để biết chi tiết.
""")
nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python'},'accelerator':'GPU','kaggle':{'isInternetEnabled':True,'language':'python','sourceType':'notebook','isGpuEnabled':True}})
dest=D/(name+'.ipynb')
dest.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
with zipfile.ZipFile(D/(name+'_Kit.zip'),'w',compression=zipfile.ZIP_DEFLATED) as z:
    z.write(dest,dest.name)
    for f in files:z.write(D/f,'source/'+f)
with tempfile.TemporaryDirectory() as tmp:
    state={}
    for cell in json.loads(dest.read_bytes())['cells']:
        if cell['cell_type']=='code':
            src=''.join(cell['source']).replace('/kaggle/temp/P8_source',Path(tmp).as_posix()).replace('MODE = "train"','MODE = "check"')
            exec(src,state)
    for f in files:assert (Path(tmp)/f).read_bytes()==(D/f).read_bytes()
print(dest.name,dest.stat().st_size)
