"""Render one-page NICO++ summary after sensitivity.py."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd,sys
from pathlib import Path
h=Path(sys.argv[1]);dest=Path(sys.argv[2])
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
ink='#162D42';blue='#2060AB';teal='#007969';ochre='#B2521A';gray='#4B6475';muted='#DCE6EB'
fig=plt.figure(figsize=(8.5,11.7))
def txt(x,y,s,sz=10,b=False,col=ink,align='left'):
    fig.text(x,y,s,fontsize=sz,fontweight='bold' if b else 'normal',color=col,ha=align,va='center',linespacing=1.45)
def line(y):
    fig.add_artist(plt.Line2D([.072,.928],[y,y],lw=.8,color=muted))
def n(x):return f'{x:.2f}'.replace('.',',')
def sign(x):return f'{x:+.2f}'.replace('.',',').replace('-','−')
txt(.072,.959,'PAPER 1     /     P4A + P4B     /     NICO++ B2',9,True,teal)
txt(.928,.959,'15.12.2026     •     PART 1–3',9,True,gray,'right')
line(.938)
txt(.072,.902,'Đảo thứ hạng làm giảm WGA trên ResNet-50',18.2,True)
txt(.072,.854,'Với CE, đảo thứ hạng làm giảm 12,97 điểm so với xáo trộn ở trung bình 5 seed.\nLợi ích của thứ hạng gốc vẫn chưa rõ. Cả hai kết quả dùng checkpoint chọn trên validation.',10,False,gray)
txt(.072,.797,'01    WGA test trung bình trên 1.792 ảnh',12,True)
df=pd.read_csv(h/'metrics.csv').query("test=='primary' and stage=='selected'")
ct=pd.read_csv(h/'paired_sensitivity.csv').query("test=='primary' and stage=='selected'")
items=[('P4A','CE','ResNet-50 · CE'),('P4A','FastDRO','ResNet-50 · FastDRO'),('P4B','CE','ConvNeXt-Tiny · CE')]
xx=[.072,.465,.563,.661,.75,.837,.928]
for j,z in enumerate(['Cấu hình','A (%)','B (%)','F (%)','R','G','D']):txt(xx[j],.757,z,9,True,gray,'right' if j else 'left')
for i,(block,loss,lab) in enumerate(items):
    avg=df[(df.block==block)&(df.loss==loss)].groupby('arm').wga.mean()
    sub=ct[ct.model==block+'_'+loss].set_index('contrast')
    y=.72-.035*i
    line(y+.018)
    for j,z in enumerate([lab,*[n(avg[k]) for k in 'ABF'],*[sign(sub.loc[k,'mean']) for k in 'RGD']]):
        txt(xx[j],y,z,9.6,j==0 or (i==0 and j>3),ink if j<4 else [blue,ochre,teal][j-4],'right' if j else 'left')
line(.63)
txt(.072,.608,'A giữ thứ hạng gốc, B xáo trộn trong nhóm, F đảo thứ hạng. Chênh lệch tính trước khi làm tròn.',8.6,False,gray)
txt(.072,.565,'02    Chênh lệch WGA và khoảng tin cậy 95% theo seed',12,True)
for j,(code,lab,color) in enumerate([('R','R = B − F',blue),('G','G = A − B',ochre),('D','D = R − G',teal)]):
    ax=fig.add_axes([.294+j*.218,.402,.19,.112])
    ax.axvline(0,lw=1,color='#91A8B6',ls='--')
    for i,(block,loss,label) in enumerate(items):
        row=ct[(ct.model==block+'_'+loss)&(ct.contrast==code)].iloc[0]
        ax.plot([row.seed_low,row.seed_high],[2-i,2-i],lw=2.2,color=color,solid_capstyle='round')
        ax.scatter([row['mean']],[2-i],s=38,c=color,zorder=4,edgecolor='white',lw=.75)
        if j==0:txt(.072,.402+.112*(2.5-i)/3,label,8.6)
    ax.set(xlim=(-13,27),ylim=(-.5,2.5),xticks=[-10,0,10,20],yticks=[])
    for spine in ax.spines.values():spine.set_visible(False)
    ax.tick_params(axis='x',length=0,colors=gray,labelsize=8)
    ax.set_title(lab,color=color,weight='bold',fontsize=9.7,pad=5)
txt(.072,.353,'ResNet-50 với CE có R và D dương ở cả 5 seed. Trên ConvNeXt-Tiny, khoảng của R đi qua 0.\nKhi lấy mẫu lại ảnh test trên 1.788 ảnh phân biệt, khoảng của D trên ConvNeXt cũng đi qua 0.',9.1,False,gray)
line(.316)
txt(.072,.286,'03    Điều giải thích kết quả',12,True)
txt(.072,.241,'Nhóm yếu nhất thay đổi. Với ResNet-50 và CE, từ B sang A, landways/water tăng 6,12 điểm,\nnhưng airways/autumn giảm 15,60 điểm và trở thành nhóm yếu nhất ở 4/5 seed.',9.4)
txt(.072,.18,'FastDRO bù một phần trọng số. Khi đảo thứ hạng, tại epoch 100, tỷ trọng hệ số loss của\n20% ảnh xếp đầu tăng từ 3,75% lên 4,49%. Mức giảm R chưa chắc chắn ở checkpoint đã chọn.',9.4)
line(.134)
txt(.072,.083,'45 lượt huấn luyện  •  4.500 epoch validation  •  36 nhóm  •  58 bước AMP bị bỏ qua trong 193.500 bước\nKhoảng t ghép cặp theo 5 seed. Bootstrap theo ảnh giữ cố định mô hình. P4B thay cả kiến trúc và optimizer.\nPhân tích NICO++ trước khi có Part 4 Waterbirds, sớm hơn lịch gộp bốn phần. Chưa có kết quả P4C.',8.25,False,gray)
fig.savefig(dest)
