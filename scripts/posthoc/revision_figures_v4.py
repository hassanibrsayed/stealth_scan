import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e5e4e0", "#ffffff"
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]; MARK=["o","s","^"]
SEQ = LinearSegmentedColormap.from_list("blue", ["#f3f7fc", "#2a78d6", "#0f3d77"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
 "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF,
 "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False})
# ---- Fig 6: learning curve (Table K, lc.log / lc_sf.log)
K=range(7)
LC={"Count-based features (19)":{"DT":[.672,.828,.897,.942,.944,.956,.952],"RF":[.720,.891,.972,.994,.995,.995,.992],"MLP":[.364,.683,.856,.932,.962,.976,.978]},
    "Volume-normalised features (14)":{"DT":[.939,.889,.903,.921,.916,.940,.950],"RF":[.933,.973,.979,.979,.978,.974,.974],"MLP":[.924,.956,.968,.968,.966,.961,.959]}}
fig,axs=plt.subplots(1,2,figsize=(7.2,3.0),sharey=True)
for ax,(t,d) in zip(axs,LC.items()):
    for (m,v),c,mk in zip(d.items(),CAT,MARK):
        ax.plot(K,v,color=c,lw=2,marker=mk,ms=6,mec=SURF,mew=1.2,label=m)
    ax.set_title(t,fontsize=9,loc="left"); ax.set_xticks(list(K))
    ax.set_xlabel("k = conditions added to T3+T4 in training")
    ax.grid(axis="y",color=GRID,lw=0.8); ax.set_axisbelow(True); ax.set_ylim(0.3,1.02)
axs[0].set_ylabel("Correct-class scan recall, unseen condition")
axs[0].legend(frameon=False,fontsize=8,loc="lower right")
plt.tight_layout(); plt.savefig("figures/v4/fig6_learning_curve.png",dpi=300); plt.close()
# ---- Fig 7: batch C recall by timing x ports (eval_batchC.log)
rows=["T3","T4","T5 (2 s)","T6 (10 s)","T7 (20 s)","T8 (frag.)","T9 (pad, TTL)"]; cols=["3","5","10","16"]
cnt=np.array([[.62,.86,.97,.99],[.63,.86,.97,.99],[.33,.44,.53,.34],[.18,.21,.19,.18],[.10,.14,.13,.13],[.55,.85,1,1],[.18,.31,.48,.57]])
sf=np.array([[.83,.90,.99,1],[.83,.90,.99,1],[.93,.95,1,.91],[.92,.88,.94,.89],[.90,.84,.84,.81],[.95,.95,1,1],[.52,.53,.56,.61]])
ru=np.array([[.91,1,1,1],[.91,1,1,1],[1,1,1,1],[1,1,1,1],[.86,.94,.93,.96],[1,1,1,1],[1,1,1,1]])
pk=np.array([[5,7,12,18],[5,7,12,18],[5,7,13,9.5],[3,3,3,3],[2,2,2,2],[5,7,12,18],[5,7,12.5,18.5]])
fig,axs=plt.subplots(1,3,figsize=(7.6,3.6),sharey=True)
for ax,M,t in zip(axs,[cnt,sf,ru],["Count-based models","Volume-normalised models","Rules (no training)"]):
    ax.imshow(M,cmap=SEQ,vmin=0,vmax=1,aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            col="white" if M[i,j]>0.55 else INK
            if ax is axs[0]:
                ax.text(j,i-0.13,f"{M[i,j]:.2f}",ha="center",va="center",fontsize=7.5,color=col)
                ax.text(j,i+0.25,f"{pk[i,j]:g} pkt",ha="center",va="center",fontsize=5.8,color=col)
            else: ax.text(j,i,f"{M[i,j]:.2f}",ha="center",va="center",fontsize=7.5,color=col)
    ax.set_xticks(range(4)); ax.set_xticklabels(cols); ax.set_xlabel("Ports probed")
    ax.set_title(t,fontsize=8.5,loc="left"); ax.spines[:].set_visible(False); ax.tick_params(length=0)
axs[0].set_yticks(range(len(rows))); axs[0].set_yticklabels(rows)
plt.tight_layout(); plt.savefig("figures/v4/fig7_batchC_volume.png",dpi=300); plt.close()
