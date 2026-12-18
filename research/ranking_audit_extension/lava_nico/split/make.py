from pathlib import Path
import json,copy,hashlib
D=Path(__file__).resolve().parent
dest=D.parents[3]/'notebooks'
original=json.loads((dest/'NICO_LAVA_ABF_5seeds_2xT4_AutoResume.ipynb').read_bytes())
def src(i):return ''.join(original['cells'][i]['source'])
def cell(k,t,hide=False):
    c=dict(cell_type=k,source=t.strip().splitlines(True),metadata={'jupyter':{'source_hidden':True}} if hide else {})
    if k=='code':
        compile(t.strip(),'nb','exec')
        c.update(outputs=[],execution_count=None)
    return c
def code(t,hide=False):return cell('code',t,hide)
def md(t):return cell('markdown',t)
def publish(name,cells,gpu=True):
    nb=copy.deepcopy(original)
    for i,c in enumerate(cells):c['id']=f'nico-lava-{i:02}'
    nb['cells']=cells
    nb['metadata']['kaggle'].update(isGpuEnabled=gpu,isInternetEnabled=gpu)
    path=dest/name
    path.write_bytes(json.dumps(nb,ensure_ascii=False,indent=1).encode())
    print(path,path.stat().st_size)
def extra(name):
    raw=(D/name).read_text(encoding='utf8')
    compile(raw,name,'exec')
    return f"\n(src / '{name}').write_bytes({raw.encode()!r})\nassert sha((src / '{name}').read_bytes())=='{hashlib.sha256(raw.encode()).hexdigest()}'\n"
payload=src(3)+'\n'+extra('dispatch.py')
for part,count in [(1,8),(2,7)]:
    prefix=f'NICO_LAVA_P{part}'
    scope=('A/B/F của seed 41001 và 41002, cùng A/B của seed 41003' if part==1 else 'F của seed 41003, cùng A/B/F của seed 41004 và 41005')
    intro=f"""# LAVA · NICO++ B2 | Part {part} / 2
**{count} lượt train · {scope} · 100 epoch mỗi lượt · ResNet-50 CE · T4 ×2**

Chạy hai part cùng lúc trong hai phiên độc lập. Part này không phụ thuộc output của part kia. Giữ nguyên seed, ảnh, trọng số và lịch lấy mẫu của notebook 15 lượt. Hai phần cộng lại có đủ A/B/F cho 5 seed.

### Khởi chạy
1. Chọn **T4 ×2**, gắn **NICO++ Track 1 gốc** như P4/P5A (thư mục ảnh hoặc ZIP).
2. Bật Internet để tải ResNet-50 V1 hoặc gắn **resnet50-0676ba61.pth** nếu offline. Để trống ít nhất 6 GB trong working và đủ chỗ cho ảnh trong temp.
3. **Run All**. Kiểm tra Smoke OK, Locked {part} {count} fits và hai hàng đợi 4 + {count-4}. Dự trù khoảng 3 giờ mỗi part. SESSION_HOURS là mức dừng mềm, mặc định 5 giờ.
4. Khi hoàn tất, giữ **{prefix}_results.zip**. Sau khi cả hai phần xong, gắn hai ZIP kết quả vào notebook **NICO_LAVA_Merge_CPU.ipynb** rồi Run All. Notebook đó không cần ảnh, GPU hay mạng.

### Auto-resume
- Cùng phiên, Run All lại. Phiên mới, gắn NICO++ và **output đã lưu** có thư mục **{prefix}_runs** hoặc **{prefix}_resume.zip**, rồi Run All. Đã hỗ trợ cả checkpoint tương thích của notebook 15 lượt cũ.
- Mỗi 5 epoch lưu trạng thái model, optimizer, AMP, checkpoint tốt nhất, history và trace. Khi chạm giới hạn mềm, lưu tại cuối epoch đang chạy. Bỏ qua lượt đã hoàn thành sau khi kiểm tra checksum. Dùng bản trước nếu bản mới hỏng.
- File results.zip chứa dự đoán để gộp. Để tiếp tục huấn luyện cần thư mục runs hoặc ZIP resume. Dữ liệu chưa được lưu ra output sẽ mất khi phiên bị xóa. Chỉ nạp checkpoint của bạn.
"""
    config=src(1).replace('SESSION_HOURS = 9.0',f'PART = {part}\nSESSION_HOURS = 5.0').replace("'nico_lava_abf_v1'",f"'nico_lava_split_p{part}'").replace('NICO_LAVA_runs',prefix+'_runs').replace("str(src/'worker.py'),mode,'1'","str(src/'dispatch.py'),mode,str(PART)")
    display=src(4).replace("info=json.loads(",f"jobs=jobs.iloc[{':8' if part==1 else '8:'}].copy()\nassert len(jobs)=={count} and jobs.groupby('lane').size().tolist()==[4,{count-4}]\ninfo=json.loads(")
    prepare=src(6).replace("archives=list(inputs.rglob('NICO_LAVA_resume.zip'))",f"""archives=list(inputs.rglob('{prefix}_resume.zip'))
    if not archives:archives=list(inputs.rglob('NICO_LAVA_resume.zip'))""").replace("        lock=json.loads(z.read('NICO_LAVA_runs/run_lock.json'))",f"""        key='{prefix}_runs/' if '{prefix}_runs/run_lock.json' in z.namelist() else 'NICO_LAVA_runs/'
        lock=json.loads(z.read(key+'run_lock.json'))""").replace("len('NICO_LAVA_runs/')","len(key)").replace("startswith('NICO_LAVA_runs/')","startswith(key)")
    end=src(10).split("        tables={")[0].replace('NICO_LAVA_resume',prefix+'_resume').replace('NICO_LAVA_runs',prefix+'_runs').replace('NICO_LAVA_results',prefix+'_results').replace("'/ 15'",f"'/ {count}'").replace('<15:',f'<{count}:')+"""
        assert json.loads(z.read(f'part_{PART}.json'))['jobs']==jobs.job_id.tolist()
    print(result.name,round(result.stat().st_size/1e6,1),'MB')
    link(result)
    print('Part hoàn tất. Giữ ZIP này và ZIP part còn lại để gộp đủ 5 seed.')"""
    publish(f'NICO_LAVA_Part{part}_2xT4_AutoResume.ipynb',[
      md(intro),code(config),md(src(2)),code(payload,True),code(display),
      md(src(5)),code(prepare),md(src(7)),code(src(8)),
      md(f"""## 4 · Xuất kết quả Part {part}
Khóa các checkpoint của part này trước khi xuất dự đoán. Chỉ tính WGA, macro, R, G, D và khoảng t sau khi gộp đủ 15 lượt. Nếu dừng sớm, giữ output để resume."""),
      code(end)])
config="""from pathlib import Path
import base64, hashlib, io, json, os, lzma, zipfile, tempfile, sys, importlib.util
import pandas as pd
from IPython.display import display, FileLink
inputs=Path('/kaggle/input')
work=Path('/kaggle/working')
temp=Path('/kaggle/temp')
temp.mkdir(exist_ok=True,parents=True)
assert inputs.is_dir() and work.is_dir()
src=Path(tempfile.mkdtemp(prefix='lava_abf_merge_',dir=temp))
def module(name):
    spec=importlib.util.spec_from_file_location('lava_'+name,src/(name+'.py'))
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj
"""
merge="""result=module('merge').merge(inputs,work,src,module('analyze').analyze)
with zipfile.ZipFile(result) as z:
    tables={k:pd.read_csv(z.open('tables/'+k+'.csv')) for k in ['summary','paired','training_audit']}
print('15/15 · ResNet-50 CE · 5 seed · 36 nhóm')
display(tables['paired'].query("sample=='primary' and stage=='selected' and metric=='wga'").round(3))
display(tables['summary'].query("sample=='primary' and stage=='selected' and metric in ['wga','macro']").round(3))
display(tables['training_audit'].groupby(['part','lane']).agg(fits=('job','size'),hours=('seconds',lambda x:x.sum()/3600)).round(2))
print(result,round(result.stat().st_size/1e6,1),'MB')
display(FileLink(result.name if work==Path.cwd() else str(result)))"""
publish('NICO_LAVA_Merge_CPU.ipynb',[
    md("""# NICO++ · LAVA | Gộp Part 1 và Part 2
**CPU · không train lại · không cần NICO++ hay Internet.**

Add Input cả hai output chứa **NICO_LAVA_P1_results.zip** và **NICO_LAVA_P2_results.zip**, hoặc hai thư mục giải nén riêng còn nguyên cấu trúc. Bấm Run All. Không trộn hai thư mục đã giải nén vào nhau.

Kiểm tra checksum, ID, danh sách 15 lượt, seed, xác suất và quy tắc chọn epoch. Điểm test được tính sau khi xác nhận đủ cả hai phần. Kết quả cuối là **NICO_LAVA_results.zip**."""),
    code(config),code(payload+extra('merge.py'),True),code(merge),
    md(src(11).split('Các file mô hình')[0]+'Checkpoint nằm trong thư mục runs riêng của từng part.')],False)
