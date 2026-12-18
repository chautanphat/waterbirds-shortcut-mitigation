from stage_wb import *
import base64,io,ast
def digest(v):return hashlib.sha256(v).hexdigest()
def make(name,title,settings,folder,run,guide):
    cells=[]
    def cell(k,s):
        a=dict(cell_type=k,id="p11-%02d"%len(cells),metadata={},source=s.strip().splitlines(keepends=True))
        if k=='code':
            ast.parse(s);a.update(outputs=[],execution_count=None)
        cells.append(a)
    cell("markdown",title)
    cell("code",settings)
    cell("markdown","### Mã nguồn và dữ liệu đã khóa\nCell này kiểm tra SHA-256 và giải nén các tệp vào thư mục tạm. Có thể đọc mã ở đó trước khi chạy cell tiếp theo.")
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as arc:
        for f in sorted(folder.rglob('*')):
            if f.is_file() and not '__pycache__' in f.parts:arc.write(f,f.relative_to(folder).as_posix())
    raw=buf.getvalue()
    cell("code",'''from pathlib import Path
import os, hashlib, sys, zipfile, io, base64, subprocess, tempfile, time
from IPython.display import display, FileLink
W=Path(os.getenv('P11_WORK','/kaggle/working'))
I=Path(os.getenv('P11_INPUT','/kaggle/input'))
T=Path(os.getenv('P11_TEMP','/kaggle/temp'))
for path in (T,W):path.mkdir(parents=True,exist_ok=True)
src=Path(tempfile.mkdtemp(dir=T,prefix='p11_'))
data=base64.b64decode("'''+base64.b64encode(raw).decode()+'''")
assert hashlib.sha256(data).hexdigest()=="'''+digest(raw)+'''"
with zipfile.ZipFile(io.BytesIO(data)) as z:
    for f in z.namelist():
        assert (src/f).resolve().is_relative_to(src.resolve())
        (src/f).parent.mkdir(parents=True,exist_ok=True)
        (src/f).write_bytes(z.read(f))
print("Verified",src)
print((src/'PLAN.md').read_text(encoding='utf-8'))
''')
    cell('markdown',guide)
    cell('code',run)
    cell("code",'''for item in sorted(W.glob("*.zip")):
    print(item.name,round(item.stat().st_size/1e6,2),"MB")
    display(FileLink(item.name if W.resolve()==Path.cwd().resolve() else str(item)))''')
    nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name="Python 3",language="python",name="python3"),language_info=dict(name="python")),nbformat=4,nbformat_minor=5)
    (out/name).write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
    print(name,len(raw))
shutil.copyfile(p/'refresh.py',d/'refresh.py')
shutil.copytree(proj/'P10/LNCS',d/'template',dirs_exist_ok=True)
for mode in ('p0','p1'):
    head="""# P11 · Waterbirds · """+('P0 hoàn tất seed 81005' if mode=='p0' else 'P1 so sánh OT với kNN')+"""
**Kaggle · GPU T4 ×2 · ResNet-50 CE · 300 epoch · FP32.** Chọn Internet On hoặc thêm bộ Stanford `waterbird_complete95_forest2water2.tar.gz` và `resnet50-0676ba61.pth` nếu chạy offline. Có thể gắn thư mục JPEG đầy đủ. 12 lượt A/B/F đầu đã được nhúng dưới dạng dữ liệu, không có checkpoint mô hình.

"""+("""**Add Input bắt buộc** — thêm bản mới nhất của `P8_WB_resume.zip` có A và B của seed 81005 (hoặc Output đã lưu). Bản 566.308.026 byte trên Desktop có A140, B68. Nếu đã có kết quả cuối thì thêm `P8_WB_results.zip`, chọn merge trên CPU. Không cần gắn bản cũ hơn. Với bản A140/B68, chạy F và B trước, sau đó A trên GPU vừa rảnh. Dự trù khoảng 6,5–7 giờ. Chương trình từ chối khởi động lại A/B từ đầu.
""" if mode=='p0' else """**Chỉ train K** cho 81001–81005. Danh sách trọng số POTER và khoảng cách kNN đã nhúng, không cần tính feature lại. Gắn ZIP kết quả A/B/F P0 nếu đã có để nhận bảng so sánh đầy đủ. Nếu chưa có P0, vẫn chạy được 5 K. Khi có đủ, gắn cả hai Output và chọn merge trên CPU.
 
**Lịch chạy** — PART=0 tự chia việc trong hai phiên. Phiên đầu khoảng 10 giờ, thường hoàn tất 4 seed. Lưu Output, gắn vào phiên 2 và Run All tiếp. Dự trù thêm 4,5–5 giờ. Muốn chia thành ba phiên riêng thì chọn PART 1 (81001–2), 2 (81003–4), 3 (81005). Không cần chạy lại các seed đã lưu. Chỉ đọc bảng A−K sau khi đủ 5 cặp.
""")
    settings='MODE = "'+mode+'''"   # p0, p1, both, merge (CPU), check (CPU)
PART = 0       # 0 tự chia việc, 1/2/3 giới hạn riêng các seed K
SESSION_HOURS = 10.0  # Giới hạn mềm, chừa thời gian lưu Output
WORKERS_PER_GPU = 2'''
    run='''assert MODE in ("check","merge","p0","p1","both") and PART in range(4)
assert 0.25<=SESSION_HOURS<=24 and WORKERS_PER_GPU in range(5)
env=dict(os.environ,P8_WORK=str(W),P8_INPUT=str(I),P8_TEMP=str(T/'p11_images'),
         P11_MODE=MODE,P11_PART=str(PART),P11_HOURS=str(SESSION_HOURS),P8_WORKERS=str(WORKERS_PER_GPU))
subprocess.run([sys.executable,"-u",str(src/"followup.py")],env=env,check=True)
'''
    make(('P11_P0_Waterbirds_Resume_81005' if mode=='p0' else 'P11_P1_Waterbirds_K_5seeds')+'_2xT4.ipynb',head,settings,d,run,
    """### Train hoặc gộp kết quả
Chỉ nạp checkpoint do bạn tạo. Lưu Output trước khi Kaggle ngắt. Sau mỗi 5 epoch hoặc lúc dừng có kế hoạch, checkpoint nằm trong `P8_state`. Để tiếp tục, thêm Output trước hoặc `P11_WB_resume.zip` vào Input. Nếu Kaggle tự giải nén ZIP thì giữ tên các file bên trong. Chọn thời gian phiên ngắn hơn hạn thực tế. Khi đủ 15 A/B/F, notebook xuất ZIP Overleaf đã cập nhật từ dự đoán, cần kiểm tra bản PDF sau khi biên dịch. Khi đủ 20 A/B/F/K, lấy `P11_WB_ABFK_results.zip` với thư mục ABFK. Không đưa bảng K vào paper tự động. Chế độ both ưu tiên xếp P0 trước rồi bắt đầu K khi có GPU rảnh.""")
