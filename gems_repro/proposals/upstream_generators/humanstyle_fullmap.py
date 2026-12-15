import sys, numpy as np, rasterio, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage; from matplotlib.lines import Line2D; from matplotlib.colors import ListedColormap
n=sys.argv[1]; a=rasterio.open(f"/workspace/candidates/{n}.tif").read(1); valid=np.isfinite(a); hum=valid&(a>0)
F=rasterio.open("/workspace/doe-gems-prize/raw-drivendata/existing_faults.tif").read(1)==1
el=rasterio.open("/workspace/dem/derived/dem3dep_100m_features.tif").read(4).astype(float); el=np.where(np.isfinite(el),el,np.nanmean(el))
gy,gx=np.gradient(el,100); sl=np.arctan(np.hypot(gx,gy)); asp=np.arctan2(-gx,gy); az,alt=np.radians(315),np.radians(45)
hs=np.where(valid,np.sin(alt)*np.cos(sl)+np.cos(alt)*np.sin(sl)*np.cos(az-asp),np.nan)
fig,ax=plt.subplots(figsize=(14,16)); ax.imshow(hs,cmap="gray",vmin=.2,vmax=1)
ax.imshow(np.ma.masked_where(~F,F),cmap=ListedColormap(["black"]),interpolation="nearest")
t=ndimage.binary_dilation(hum,iterations=2); ax.imshow(np.ma.masked_where(~t,t),cmap=ListedColormap(["magenta"]),interpolation="nearest")
ax.legend(handles=[Line2D([],[],color="magenta",lw=3,label=f"{n} traces (thickened for display)"),Line2D([],[],color="black",lw=1,label="known faults (not in file)")],loc="lower left",fontsize=12)
ax.set_title(f"{n} — {int(hum.sum()):,} px"); ax.axis("off"); fig.tight_layout(); fig.savefig(f"/workspace/candidates/humanstyle/{n}_fullmap.png",dpi=100)
