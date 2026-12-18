import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from pathlib import Path
w=Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
ink='#162D42';blue='#2060AB';teal='#007969';orange='#B4501A';gray='#4B6475';light='#DCE6EB'
fig=plt.figure(figsize=(8.5,11))
def txt(x,y,s,sz=10,b=False,col=ink,ha='left'):
    fig.text(x,y,s,fontsize=sz,fontweight='bold' if b else 'normal',color=col,ha=ha,va='center',linespacing=1.48)
def line(y):
    fig.add_artist(plt.Line2D([.069,.931],[y,y],lw=.9,color=light))
def n(x):return f'{x:.2f}'.replace('.',',').replace('-','−')
txt(.07,.955,'PAPER 1    /    P4ABC     •     60 LƯỢT HUẤN LUYỆN',9,True,teal)
txt(.93,.955,'15.12.2026',9,True,gray,'right')
line(.935)
txt(.07,.895,'Chốt thí nghiệm, chuyển sang viết Paper 1',19.5,True)
txt(.07,.842,'Trên Waterbirds, làm đều trọng số trong nhóm giúp giảm thiệt hại khi đảo thứ hạng,\nđồng thời làm giảm lợi ích khi giữ thứ hạng gốc. Trên NICO++, hai hiệu ứng khác nhau rõ\nvới ResNet-50 và CE. Bằng chứng trên ConvNeXt-Tiny còn yếu.',10)
txt(.07,.777,'Waterbirds   /   WGA test trung bình, ResNet-50 với CE',12,True)
res=pd.read_csv(w/'Waterbirds_paired.csv',dtype={'ESS_ratio':str}).query("stage=='selected'")
ax=fig.add_axes([.133,.512,.386,.21])
for id,col,mark in [('0.43',blue,'o'),('0.70',teal,'s')]:
    f=res[res.ESS_ratio==id].set_index('effect').loc[['A','B','F']]
    a=f['mean'].values
    ax.plot([0,1,2],a,marker=mark,lw=2,ms=6,color=col,label=id.replace('.',','))
    for i,y in enumerate(a):
        dy=2 if (id=='0.43')==(i==0) else -2.2
        ax.text(i,y+dy,n(y),color=col,fontsize=8.6,ha='center',va='center',weight='bold')
ax.set(xlim=(-.28,2.28),ylim=(47,76),xticks=[0,1,2],xticklabels=['A · Gốc','B · Xáo trộn','F · Đảo'],yticks=[50,55,60,65,70,75])
ax.set_axisbelow(True);ax.grid(axis='y',color=light,lw=.7)
for sp in ax.spines.values():sp.set_visible(False)
ax.tick_params(axis='both',labelsize=8.4,length=0,pad=5,colors=gray)
ax.legend(loc='upper right',frameon=False,ncol=2,fontsize=8,title='ESS / Emax',title_fontsize=8)
txt(.563,.704,'Thay đổi từ 0,43 lên 0,70',10,True)
txt(.563,.672,'Điểm WGA [khoảng 95% theo seed]',8.3,False,gray)
for i,(label,e) in enumerate([('R','R'),('G','G'),('A − F','A-F')]):
    a=res[(res.ESS_ratio=='0.70 minus 0.43')&(res.effect==e)].iloc[0]
    txt(.563,.635-.035*i,label,9.2,True)
    txt(.925,.635-.035*i,n(a['mean'])+'  ['+n(a.seed_lo)+' đến '+n(a.seed_hi)+']',9,False,ink,'right')
txt(.563,.512,'Cả 5 seed đều có A > B > F ở hai mức.\nTổng xác suất mỗi nhóm được giữ nguyên.',8.5,False,gray)
line(.459)
txt(.07,.424,'Đối chiếu với NICO++   /   5 seed mỗi cấu hình',12,True)
txt(.07,.393,'R = B − F đo thiệt hại khi đảo. G = A − B đo lợi ích khi giữ thứ hạng. D = R − G.',9,False,gray)
ct=pd.read_csv(w/'P4ABC_joint/contrasts.csv').query("test=='primary' and metric=='wga' and stage=='selected' and loss=='CE'")
for x,label in zip([.545,.735,.927],['R','G','D']):txt(x,.357,label,9.5,True,teal,'right')
txt(.07,.357,'Cấu hình CE',9.5,True,teal)
for i,(block,label) in enumerate([('P4A','NICO++ · ResNet-50'),('P4B','NICO++ · ConvNeXt-Tiny'),('P4C','Waterbirds · 0,70')]):
    y=.319-i*.04
    line(y+.02);txt(.07,y,label,9,True)
    for x,k in zip([.545,.735,.927],'RGD'):
        a=ct[(ct.block==block)&(ct.contrast==k)].iloc[0]
        txt(x,y,n(a['mean'])+' ['+n(a.lo95)+', '+n(a.hi95)+']',8.05,False,ink,'right')
line(.218)
txt(.07,.166,'Quyết định đề xuất   /   Giữ trọng tâm ở kiểm tra thứ hạng OT. Chưa cần scorer mới.\nNếu muốn tách biến động do xáo trộn khỏi ngẫu nhiên khi huấn luyện, ưu tiên lặp lại B trên\nNICO++ với ResNet-50 và CE. Trình bày ConvNeXt-Tiny là kiểm tra thay cả kiến trúc và optimizer.',9.3)
line(.108)
txt(.07,.066,'WGA là độ chính xác thấp nhất theo nhóm của từng lượt, rồi lấy trung bình. Dùng checkpoint chọn bằng validation.\nCác khoảng t ghép cặp không bao gồm bất định theo ảnh. P4B và P4C mang tính thăm dò. Đã xem kết quả NICO++\ntrước khi có Part 4, sau đó gộp lại cả bốn phần và xác nhận số liệu không đổi.',7.85,False,gray)
fig.savefig(w/'P4ABC_Decision_VI.pdf')