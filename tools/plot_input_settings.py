"""Render Figures 2 and 3 from the grouped cross-validation means and SDs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "input_settings"
OUT.mkdir(parents=True, exist_ok=True)
data = pd.read_csv(ROOT / "results/figure_data.csv")
cv = data[data.figure == 2].set_index(["fruit", "direction", "source_rep"])
avocado = data[data.figure == 3].set_index(["direction", "source_rep", "target_rep"])
families = {f.name for f in font_manager.fontManager.ttflist}
cjk = next((n for n in ["SimSun", "Noto Serif CJK SC", "Source Han Serif SC",
                        "Microsoft YaHei", "Songti SC", "Noto Sans CJK SC",
                        "Noto Serif CJK JP", "Noto Sans CJK JP"] if n in families), None)
if not cjk:
    raise SystemExit("Install a Chinese font such as Noto Serif CJK SC or SimSun.")
latin = "Times New Roman" if "Times New Roman" in families else "DejaVu Serif"
plt.rcParams.update({
    'font.family': [latin, cjk], 'font.size': 9,
    'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'axes.unicode_minus': True, 'axes.linewidth': .65,
    'pdf.fonttype': 42, 'svg.fonttype': 'path', 'mathtext.fontset': 'stix',
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'axes.grid': False,
    'xtick.top': False, 'ytick.right': False, 'hatch.linewidth': .65,
})


def save(fig, name):
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / f"{name}.{ext}", dpi=600)
    plt.close(fig)


# Figure 2: aligned label columns and the original paired mean/SD comparison.
groups = [('Avocado', '鳄梨', 'NIR->VIS', 'VIS->NIR'),
          ('Avocado', '鳄梨', 'VIS->VIS_COR', 'VIS_COR->VIS'),
          ('Kaki', '柿', 'VIS->VIS_COR', 'VIS_COR->VIS'),
          ('Kiwi', '猕猴桃', 'NIR->VIS', 'VIS->NIR'),
          ('Mango', '芒果', 'VIS->VIS_COR', 'VIS_COR->VIS'),
          ('Papaya', '番木瓜', 'VIS->VIS_COR', 'VIS_COR->VIS')]
fig = plt.figure(figsize=(170 / 25.4, 100 / 25.4))
ax = fig.add_axes([.425, .078, .55, .808])
ax.set_ylim(14.35, -.7)
ax.set_xlim(-.5, .9)
group_center = .130
direction_right = .405
def figure_y(y):
    return fig.transFigure.inverted().transform(ax.transData.transform((0, y)))[1]

for g, (fruit, zh, d1, d2) in enumerate(groups):
    start = g * 2.55
    if g % 2 == 0:
        ax.axhspan(start - .52, start + 1.52, color='#F3F5F6', zorder=0)
    pair = 'VIS/NIR' if 'NIR' in d1 else 'VIS/VIS_COR'
    fig.text(group_center, figure_y(start + .5), zh + '\n' + pair,
             ha='center', va='center', fontsize=9, linespacing=1.5)
    for j, direction in enumerate([d1, d2]):
        y = start + j
        fig.text(direction_right, figure_y(y), direction.replace('->', '→'),
                 ha='right', va='center', fontsize=9)
        for rep, offset, color, marker in [
            ('common20', -.17, '#727D85', 'o'),
            ('fullrange20', .17, '#007C78', 'D'),
        ]:
            row = cv.loc[fruit, direction, rep]
            assert -.5 < row.R2_mean - row.R2_std < row.R2_mean + row.R2_std < .9
            ax.errorbar(row.R2_mean, y + offset, xerr=row.R2_std,
                        fmt=marker, markersize=4.3,
                        mfc='white' if rep == 'common20' else color,
                        color=color, mew=.9, elinewidth=.9, capsize=2, zorder=3)
ax.axvline(0, color='#9CA6AC', lw=.7, ls=(0, (3, 3)), zorder=1)
ax.set_yticks([])
ax.set_xticks([-.4, 0, .4, .8])
ax.tick_params(axis='x', length=3, pad=4)
ax.spines[['left', 'right', 'top']].set_visible(False)
ax.text(.8, .047, r'$R^2$', transform=ax.get_xaxis_transform(),
        ha='center', va='bottom', fontsize=11)
header_y = .949
fig.text(group_center, header_y, '水果/相机组合', ha='center', va='center', fontsize=9)
fig.text(direction_right, header_y, '传递方向', ha='right', va='center', fontsize=9)
for x, label, color, marker, fill in [
    (.466, '公共波长区间设置', '#727D85', 'o', 'white'),
    (.802, '全量程设置', '#007C78', 'D', '#007C78'),
]:
    fig.add_artist(Line2D([x - .014, x + .014], [header_y, header_y],
                         transform=fig.transFigure, color=color, lw=.9))
    fig.add_artist(Line2D([x], [header_y], transform=fig.transFigure,
                         color=color, marker=marker, mfc=fill, mew=.9, ms=4.3))
    fig.text(x + .025, header_y, label, ha='left', va='center', fontsize=9)
save(fig, 'figure2')

# Figure 3: hold the NIR setting fixed within each row.
ink, gray, teal, line = '#18252D', '#526471', '#007A76', '#B3C0C6'
fig = plt.figure(figsize=(170/25.4,59/25.4),dpi=220)
def label(x,y,t,sz=9,c=ink,align='center'):
    return fig.text(x/170,1-y/59,t,fontsize=sz,color=c,va='center',ha=align)
def rule(x1,x2,y,c,lw):
    fig.add_artist(Line2D([x1/170,x2/170],[1-y/59]*2,color=c,lw=lw,
                          transform=fig.transFigure,zorder=-1))
ax=fig.add_axes([68/170,8/59,87/170,41/59])
ax.set_ylim(51,10)
ax.set_xlim(-.2,.8)
ax.set_yticks([])
ax.spines[['left','top','right']].set_visible(False)
ax.spines['bottom'].set_linewidth(.65)
ax.spines['bottom'].set_color(ink)
ax.set_xticks([-.2,0,.2,.4,.6,.8],['−0.2','0.0','0.2','0.4','0.6','0.8'])
ax.tick_params(axis='x',length=2.6,pad=3,width=.65,colors=ink)
ax.axvline(0, color='#9DAAB1',lw=.6,ls=(0,(3,3)),zorder=0)
ax.patch.set_visible(False)
label(164,51,r'$R^2$',10.5)
label(12.2,5.25,'传递方向')
label(39.7,5.25,'NIR 输入设置')
label(84,5.25,'VIS 输入设置')
def key(x,marker,color,fill):
    fig.add_artist(Line2D([x/170],[1-5.25/59],marker=marker,mec=color,mfc=fill,
                          ms=5,mew=1,transform=fig.transFigure))
key(101,'o',gray,'white')
label(105,5.25,'公共波长区间',c=gray,align='left')
key(132,'D',teal,teal)
label(136,5.25,'全量程',c=teal,align='left')
rule(1,169,10,'#74828A',.55)
rule(1,169,30.5,'#CBD3D6',.4)
reps=['common20','fullrange20']
for i,d in enumerate(['NIR->VIS','VIS->NIR']):
    cy=20.25+i*20.5
    label(12.2,cy,d.replace('->','→'),9.8)
    for j,nir in enumerate(reps):
        y=cy+(j-.5)*9.5
        label(39.7,y,['公共波长区间','全量程'][j])
        pairs=[]
        for vis in reps:
            sr,tr=(nir,vis) if i==0 else (vis,nir)
            m,sd=avocado.loc[(d,sr,tr),["R2_mean","R2_std"]]
            pairs.append((m,sd))
        ax.plot([m for m,s in pairs],[y,y],color=line,lw=1.5,solid_capstyle='butt')
        for k,(m,sd) in enumerate(pairs):
            color=teal if k else gray
            ax.plot(m,y,marker='D' if k else 'o',markersize=5.3,mec=color,
                    mfc=color if k else 'white',mew=1.1,zorder=4)
            ax.annotate(f'{m:.3f} ± {sd:.3f}'.replace('-','−'),(m,y),
                        ha='left' if k else 'right',va='center',
                        xytext=(8 if k else -8,0),textcoords='offset points',
                        color=teal if k else ink,fontsize=9,annotation_clip=False)
save(fig, 'figure3')
