"""Build the two notebooks from the archived P11 payloads, without modifying P0."""
from pathlib import Path
import ast,base64,hashlib,io,json,re,zipfile
here=Path(__file__).resolve().parent
out=here.parents[2]/'P11'
def read(name):
    return json.loads((out/name).read_text('utf8'))
def source(nb,i):return ''.join(nb['cells'][i]['source'])
wb=read('P11_P1_Waterbirds_K_5seeds_2xT4.ipynb')
nico=read('P11_P1_NICO_K_5seeds_2xT4.ipynb')
def adapt():
    original=source(wb,3)
    payload=re.search(r'b64decode\("([^"]+)"',original)[1]
    raw=base64.b64decode(payload)
    buf=io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as z,zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as new:
        for name in z.namelist():new.writestr(name,z.read(name))
        train=z.read('train.py').decode()
        guard='stop=time.time()+max(90.,1.6*elapsed)>=deadline'
        assert train.count(guard)==1
        new.writestr('scheduled_train.py',train.replace(guard,guard+' or (e==int(os.environ["SPLIT_LIMIT"])<300)'))
        new.writestr('split_driver.py',(here/'split_driver.py').read_bytes())
    digest=lambda b:hashlib.sha256(b).hexdigest()
    code=original.replace(payload,base64.b64encode(buf.getvalue()).decode()).replace(digest(raw),digest(buf.getvalue()))
    return code+'\nwb_dir=src'
base=adapt()
extra=source(nico,3).split('src=Path(tempfile.mkdtemp',1)[1].split('print((src/',1)[0]
extra='if MODE!="merge":\n'+'\n'.join('    '+s for s in ('src=Path(tempfile.mkdtemp'+extra+'\nnico_dir=src').splitlines())
intro="""### Kiểm tra mã nguồn và trọng số
Các cell sau giải nén mã và trọng số cố định vào thư mục tạm, kiểm tra SHA-256. Dữ liệu cũ gồm dự đoán của 12 lượt Waterbirds A/B/F. Chỉ chạy K mới. Giữ nguyên thứ tự cell khi Run All."""
guide="""### Lưu và tiếp tục
Sau khi chạy, lưu toàn bộ Output. Nếu dừng sớm, gắn Output cũ làm Input cho chính notebook này rồi Run All. Waterbirds lưu mỗi 5 epoch. Chỉ dùng checkpoint của nhóm. Nếu phiên bị ngắt trước khi có ZIP, cần giữ thư mục P8_state. Không cần đợi P0, không cần gắn dữ liệu A/B/F lúc train.

### Gộp Waterbirds khi đủ kết quả
Dùng **một** trong hai notebook trên CPU. Gắn P11_WB_ABF_results.zip của P0, P11_WB_Part1_K.zip và P11_WB_Part2_K.zip hoặc ba Output tương ứng. Đặt MODE = "merge", Run All. Tệp P11_WB_ABFK_results.zip chứa ABFK/table_selected.csv, ABFK/table_selected.tex và ABFK/table_epoch300.csv. NICO++ có bảng riêng trong NICO_MATCH_results.zip tại phần 2. Chế độ merge chỉ gộp Waterbirds, không cần dữ liệu ảnh hay GPU."""
start="""assert MODE in ('train','check','merge')
assert 0.25<=SESSION_HOURS<=24
end=time.time()+SESSION_HOURS*3600
def waterbirds(mode):
    env=dict(os.environ,P8_WORK=str(W),P8_INPUT=str(I),P8_TEMP=str(T/'p11_images'),
             P8_WORKERS='2',SPLIT_END=str(end),SPLIT_MODE=mode,SPLIT_PART=str(PART))
    subprocess.run([sys.executable,'-u',str(wb_dir/'split_driver.py')],env=env,check=True)
"""
both="""if MODE=='merge':
    waterbirds('merge')
else:
    waterbirds('check')
    env=dict(os.environ,MATCH_WORK=str(W),MATCH_INPUT=str(I),MATCH_TEMP=str(T),MATCH_DEADLINE=str(end-300))
    cmd=[sys.executable,'-u',str(nico_dir/'worker.py')]
    subprocess.run(cmd+['check','1'],env=env,check=True)
    if MODE=='train':
        (W/'NICO_MATCH_STOP').unlink(missing_ok=True)
        subprocess.run(cmd+['prepare','1'],env=env,check=True)
        workers=[]
        try:
            for g in (0,1):
                workers.append(subprocess.Popen(cmd+['train','1',str(g)],env=dict(env,CUDA_VISIBLE_DEVICES=str(g))))
            codes=[pr.wait() for pr in workers]
            if any(codes):raise RuntimeError(f'NICO++ GPU workers failed: {codes}')
        finally:
            for pr in workers:
                if pr.poll() is None:pr.terminate()
        state=W/'NICO_MATCH_runs'
        if all((state/f'K_{s}'/'complete.json').is_file() for s in range(41001,41006)):
            subprocess.run(cmd+['seal','1'],env=env,check=True)
            waterbirds('train')
        else:print('NICO++ paused. Save Output incl. NICO_MATCH_runs, reattach and Run All. Waterbirds is still pending.')
"""
for part in [1,2]:
    cells=[]
    def add(kind,s,hidden=False):
        m={'jupyter':{'source_hidden':True}} if hidden else {}
        c=dict(cell_type=kind,id=f'p1-{part}-{len(cells)}',metadata=m,source=s.strip().splitlines(keepends=True))
        if kind=='code':
            ast.parse(s)
            c.update(outputs=[],execution_count=None)
        cells.append(c)
    title=f'# P11 · P1 · Phần {part}/2 · Kaggle T4 ×2\n\n**Internet On · Chạy độc lập với P0 và phần còn lại.** '
    if part==1:
        title+="""Không cần Add Input khi chạy mới. Waterbirds và ResNet-50 V1 được tải và xác minh trước khi huấn luyện. Dự trù 7,5–8 giờ.

| T4 | Lượt đầu | Lượt sau |
|---|---|---|
| 0 | 81001, epoch 1–300 | 81002, epoch 151–300 |
| 1 | 81002, epoch 1–150 | 81003, epoch 1–300 |

Lịch dự kiến cho phiên mới. Seed 81002 lưu mô hình, optimizer, checkpoint tốt nhất và lịch sử sau epoch 150. Lượt sau nạp checkpoint để tiếp tục cùng một lần huấn luyện. Khi resume, máy chỉ chạy các phần còn thiếu. Tải **P11_WB_Part1_K.zip** khi xong."""
    else:
        title+="""**Add Input NICO++ Track 1** như lần chạy LAVA. Waterbirds và ResNet-50 V1 tự tải. Dự trù 7–8 giờ.

| T4 | NICO++ trước, 100 epoch/seed | Waterbirds sau, 300 epoch/seed |
|---|---|---|
| 0 | 41001, 41003, 41005 | 81004 |
| 1 | 41002, 41004 | 81005 |

NICO++ dùng 15 bộ dự đoán P4A đã nhúng. Sau khi kiểm tra đủ 5 K, notebook xuất **NICO_MATCH_results.zip** rồi tự chạy Waterbirds và xuất **P11_WB_Part2_K.zip**. Giữ cả hai. Để resume cần giữ toàn bộ Output gồm thư mục NICO_MATCH_runs và P8_state."""
    add('markdown',title)
    add('code',f'MODE = "train"  # train, check (CPU), merge (CPU)\nSESSION_HOURS = 10.0  # Giới hạn mềm của toàn phiên, tự kết thúc khi xong\nPART = {part}  # Giữ nguyên')
    add('markdown',intro)
    add('code',base,True)
    if part==2:add('code',extra,True)
    add('markdown',guide)
    add('code',start+(both if part==2 else 'waterbirds(MODE)'))
    add('code',source(wb,6))
    nb=dict(wb,cells=cells)
    file=out/f'P11_P1_Part{part}_2xT4.ipynb'
    file.write_text(json.dumps(nb,indent=1,ensure_ascii=False),encoding='utf8')
    print(file.name,file.stat().st_size)
