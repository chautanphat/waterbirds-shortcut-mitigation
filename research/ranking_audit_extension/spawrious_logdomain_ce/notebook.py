from build import *
template=read(P/'notebook.py')
config=template.split('config="""')[1].split('"""')[0].replace('P5A','SpawCE').replace('P5_','SPAW_')
train=template.split('train="""')[1].split('"""')[0].replace('P5A','SpawCE').replace('20/20','15/15')
payload="""# Manifest, code and locked float64 vectors. No historical fit results.
packed=base64.b64decode('%s')
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(packed)=='%s'
with zipfile.ZipFile(io.BytesIO(lzma.decompress(packed))) as z:
    for fn in z.namelist():
        assert Path(fn).name==fn
        (src/fn).write_bytes(z.read(fn))
assert sha((src/'bundle.json').read_bytes())=='%s'
for name,h in json.loads((src/'bundle.json').read_bytes()).items():
    assert sha((src/name).read_bytes())==h,name
jobs=pd.read_csv(src/'matrix.csv')
assert jobs.job_id.nunique()==len(jobs)==15
display(pd.DataFrame({'GPU '+str(i):jobs[jobs.lane==i].job_id.reset_index(drop=True) for i in (0,1)}).fillna('—'))
display(pd.read_csv(src/'solver.csv'))
print('ESS',pd.read_csv(src/'sampler.csv').ess.iloc[0])
"""%(base64.b64encode(packed).decode(),sha(packed),token)
intro="""# Spawrious · Log-domain Sinkhorn · ResNet-50 CE
**Kaggle · T4 ×2 · 5 seed × 3 nhánh × 100 epoch**

1. Chọn GPU T4 ×2. Cách nhanh nhất là tạo **Kaggle Dataset riêng tư** từ `Spawrious_CE_inputs.zip` rồi gắn bằng Add Input. Có thể dùng ZIP hoặc dữ liệu đã giải nén. Nếu không gắn dữ liệu, bật Internet để tải M2M (tối đa 7,21 GB) và ResNet-50 V1.
2. Bấm **Run All**. Notebook kiểm tra 4.800 ảnh và chạy thử một bước cập nhật. Khi thấy **Smoke OK** và **Locked**, hai GPU lần lượt chạy 8 và 7 lượt. Để trống ít nhất 6 GB trong working.
3. Tải **SpawCE_results.zip** ở cuối. File gồm lịch sử validation, dự đoán, dữ liệu lấy mẫu, mã và bảng kết quả. Trọng số mô hình nằm riêng trong **SpawCE_runs**.

**Nếu gián đoạn** · Mỗi 10 epoch có một checkpoint. Trong cùng phiên, bấm Run All để tiếp tục. Khi chuyển phiên, gắn thêm toàn bộ output đã lưu chứa SpawCE_runs cùng dữ liệu gốc. Chỉ gắn một phiên cũ. Nếu Kaggle đã xóa ổ đĩa trước khi lưu output, không thể phục hồi từ ZIP kết quả.

**Thiết kế** · Giữ thứ tự manifest R6. 2.000 ảnh train, 240 ảnh tham chiếu, 160 ảnh chọn checkpoint, 800 ảnh audit và 1.600 ảnh test. Đã tính trước các vector từ đặc trưng ResNet-50 V1 cố định với Sinkhorn log-domain float64 và ESS/Emax = 0,43. A giữ trọng số OT, B xáo trong từng nhóm một lần mỗi seed, F đảo thứ hạng trong nhóm. Mã solver và sai số nằm trong thư mục protocol của ZIP. Đây là thí nghiệm tiếp nối sau khi đã biết kết quả R6."""
end="""run('seal')
result=work/'SpawCE_results.zip'
with zipfile.ZipFile(result) as z:
    assert z.testzip() is None
    for filename in ['paired','intervals']:
        table=pd.read_csv(z.open('tables/'+filename+'.csv'))
        display(table[(table.split=='test') & (table.stage=='selected')])
print('Hoàn tất',result,round(result.stat().st_size/1e6,1),'MB')
display(FileLink(result.name if result.parent==Path.cwd() else str(result)))
"""
cells=[]
def cell(content,code=False,hide=False):
    item=dict(cell_type='code' if code else 'markdown',source=content.splitlines(True),metadata={},id='spawce-'+str(len(cells)))
    if code:
        compile(content,'cell','exec')
        item.update(outputs=[],execution_count=None)
    if hide:item['metadata']={'jupyter':{'source_hidden':True}}
    cells.append(item)
cell(intro)
cell(config,True)
cell('## 1 · Kiểm tra mã, phân phối và lịch chạy')
cell(payload,True,True)
cell('## 2 · Xác minh ảnh, kiểm tra sampler và chạy thử')
cell("run('prepare')",True)
cell('## 3 · Huấn luyện song song')
cell(train,True)
cell("""## 4 · Khóa checkpoint, đánh giá và tải kết quả
Chọn WGA validation cao nhất, sau đó accuracy cao nhất rồi epoch sớm nhất. Khóa đủ 15 checkpoint trước khi chấm test và audit. Mỗi mô hình lấy WGA là giá trị nhỏ nhất trên 16 nhóm. Bảng chính báo cáo G = A − B, R = B − F, D = R − G theo điểm phần trăm và khoảng tin cậy t hai phía 95% trên 5 seed. Kết quả epoch 100 và audit nằm riêng trong bảng CSV.""")
cell(end,True)
nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'),language_info=dict(name='python')),cells=cells)
target=R/'notebooks/Spawrious_Log64_CE_2xT4.ipynb'
target.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
print(target,target.stat().st_size)

