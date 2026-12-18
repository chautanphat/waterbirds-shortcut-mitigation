from pathlib import Path
import json,lzma,base64,zipfile,hashlib,io,pandas as pd
D=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
files=['active.csv','historical.py','kaggle_inputs.py','matrix.csv','nico.csv','nico.json','nico.npz','nico_input.py','NICO_solver.csv','protocol.json','wb.csv','wb.json','wb.npz','wb_input.py','worker.py','merge.py']
lock={f:sha((D/f).read_bytes()) for f in sorted(files)}
(D/'bundle.json').write_text(json.dumps(lock,indent=2))
token=sha((D/'bundle.json').read_bytes())
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w') as z:
    for name in files+['bundle.json']:z.writestr(zipfile.ZipInfo(name),(D/name).read_bytes())
blob=lzma.compress(buf.getvalue())
code1="""# Mặc định dùng Run All để huấn luyện. Chỉ đổi khi đã có đủ 4 ZIP kết quả.
MERGE_ONLY = False
PART = %d
import os,sys,subprocess,base64,lzma,io,zipfile,hashlib,json,threading,time
from pathlib import Path
src=Path('/kaggle/temp')/f'P4ABC_code_{PART}'
src.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
def cmd(mode,*args):
    return [sys.executable,'-u',str(src/'worker.py'),mode,str(PART),*map(str,args)]
def pump(proc,prefix):
    for line in proc.stdout:
        print(prefix,line.rstrip(),flush=True)
def call(mode):
    proc=subprocess.Popen(cmd(mode),env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
    try:
        pump(proc,'')
        if proc.wait():raise RuntimeError(f'{mode} failed. Read the log above.')
    finally:
        if proc.poll() is None:proc.terminate()
"""
code2="""packed=base64.b64decode('%s')
assert hashlib.sha256(packed).hexdigest()=='%s'
with zipfile.ZipFile(io.BytesIO(lzma.decompress(packed))) as z:
    for fn in z.namelist():
        assert Path(fn).name==fn
        (src/fn).write_bytes(z.read(fn))
assert hashlib.sha256((src/'bundle.json').read_bytes()).hexdigest()=='%s'
for fn,h in json.loads((src/'bundle.json').read_bytes()).items():
    assert hashlib.sha256((src/fn).read_bytes()).hexdigest()==h,fn
print('P4ABC bundle OK · part',PART)
if not MERGE_ONLY:call('prepare')
"""
code3="""if MERGE_ONLY:
    call('merge')
else:
    procs=[];threads=[]
    try:
        for lane in [0,1]:
            proc=subprocess.Popen(cmd('train',lane),env=dict(env,CUDA_VISIBLE_DEVICES=str(lane)),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
            procs.append(proc)
            reader=threading.Thread(target=pump,args=(proc,f'GPU {lane} |'),daemon=True)
            threads.append(reader)
            reader.start()
        for reader in threads:reader.join()
        statuses=[proc.wait() for proc in procs]
        if statuses!=[0,0]:raise RuntimeError(f'Worker codes {statuses}. Keep the P4ABC_part{PART} directory to resume. Read the error above.')
    finally:
        for proc in procs:
            if proc.poll() is None:proc.terminate()
    call('seal')
result=Path('/kaggle/working')/('P4ABC_joint_results.zip' if MERGE_ONLY else f'P4ABC_part{PART}_results.zip')
with zipfile.ZipFile(result) as z:assert z.testzip() is None
print('Đã xong ·',result,'·',round(result.stat().st_size/1e6,1),'MB')
from IPython.display import FileLink,display
display(FileLink(result.name if result.parent==Path.cwd() else str(result)))
"""
def cell(k,s,i):
    obj=dict(cell_type=k,source=s.splitlines(True),metadata={},id='p4abc-'+str(i))
    if k=='code':
        compile(s,str(i),'exec')
        obj.update(outputs=[],execution_count=None)
    return obj
jobs=pd.read_csv(D/'matrix.csv')
assert len(jobs)==jobs.job_id.nunique()==60
release={}
for part in (1,2,3,4):
    wb=part==4
    title='Waterbirds · P4C' if wb else 'NICO++ B2 · P4A và P4B'
    data='Gắn Waterbirds gốc như P2 hoặc bật Internet để tự tải bản Stanford. Khi offline, gắn thêm resnet50-0676ba61.pth.' if wb else 'Gắn NICO++ Track 1 gốc như P3, thư mục ảnh hoặc track_1.zip. Bật Internet để tải trọng số. Khi offline, gắn cả resnet50-0676ba61.pth và convnext_tiny-983f1562.pth.'
    note='15 lượt ResNet-50 CE trên Waterbirds. ESS/Emax 0,70 theo phép co tuyến tính giữ tổng xác suất từng nhóm. Dự kiến 5–6 giờ nếu tốc độ tương đương P2.' if wb else '10 lượt ResNet-50 CE/FastDRO và 5 lượt ConvNeXt-Tiny CE trên cùng vector OT NICO++ mới, ESS/Emax 0,43. Dự trù 6–8 giờ, có thể lâu hơn. Chưa benchmark ConvNeXt trên T4. Hai GPU chạy ConvNeXt trước và báo ETA sau 2 epoch.'
    sub=jobs[jobs.part==part]
    tab='\n'.join('| '+str(i+1)+' | '+x+' | '+y+' |' for i,(x,y) in enumerate(zip(sub[sub.lane==0].job_id,list(sub[sub.lane==1].job_id)+['—'])))
    intro=f"""# {title} · Phần {part}/4

**Kaggle · 2 × T4 · 15 lượt × 100 epoch**  

{note}

1. {data}
2. Chọn GPU T4 ×2. Giữ nguyên PART và MERGE_ONLY = False. Bấm **Run All**. Cần tối thiểu 6 GB trống ở working và dung lượng giải nén dữ liệu trong temp.
3. Kiểm tra Smoke OK và Locked. Mỗi GPU xử lý lần lượt cột của mình. Lưu sau mỗi 10 epoch. Khi chạy lại trong cùng phiên, bấm Run All. Ở phiên mới, gắn toàn bộ output đã lưu có thư mục P4ABC_part{part} và ảnh gốc. Nếu chưa lưu output trước khi phiên mất dữ liệu thì không thể khôi phục.
4. Tải **P4ABC_part{part}_results.zip**. Các trọng số best.pt và e100.pt nằm riêng trong thư mục output. Giữ chúng nếu cần đánh giá bổ sung.

| Lượt | T4 số 0 | T4 số 1 |
|---|---|---|
{tab}

A giữ thứ tự gốc, B xáo trộn cố định trong nhóm, F đảo thứ tự. R = B − F và G = A − B trên WGA từng seed. Mọi checkpoint được chọn theo validation. Kết quả test chỉ tính ở bước gộp.

**Gộp sau cùng** · Dùng bản sao CPU của một trong bốn notebook. Gắn đúng 4 ZIP kết quả, giữ nguyên tên. Chỉ đổi MERGE_ONLY = True và bấm Run All. Tải P4ABC_joint_results.zip. Không cần gắn ảnh khi gộp.
"""
    cells=[('markdown',intro),('code',code1%part),('markdown','## 1 · Kiểm tra dữ liệu, trọng số và thử một bước huấn luyện'),('code',code2%(base64.b64encode(blob).decode(),sha(blob),token)),('markdown','## 2 · Chạy đồng thời hai GPU và lưu ZIP, hoặc gộp bốn phần trên CPU'),('code',code3)]
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'),language_info=dict(name='python')),cells=[cell(k,s,i) for i,(k,s) in enumerate(cells)])
    name=f'P4ABC_Part{part}_'+('Waterbirds' if wb else 'NICO')+'_2xT4.ipynb'
    data=json.dumps(nb,ensure_ascii=False,indent=1).encode()
    (D/name).write_bytes(data)
    release[name]=dict(bytes=len(data),sha256=sha(data))
    print(name,len(data))
(D/'release.json').write_text(json.dumps(dict(bundle=token,notebooks=release),indent=2))
