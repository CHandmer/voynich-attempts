import sys, numpy as np; S = sys.argv[1]; sys.path.insert(0, "scripts/explore/rings")
from PIL import Image; import cellrow as CR
rgb = np.asarray(Image.open(f"{S}/ring5.jpg").convert("RGB"))
rough = [20,65,150,230,300,410,530,595,670,740,805,885,940,1000,1105, 1187,1242,1337,1417,1547,1602,1662,1752,1812,1882,1997,2062]
labs = ["o","v (a?)","l","r","m","aiin","d","@170","c","f","s (r?)","y","l","k","x","l","r","@171","ar","o","r","a (?)","t","l","s (r?)","d","y"]
nums = ["1","5","2","4/12","8","-","3","13","16","9","- (4/12?)","15","2","7","6","2","4/12","14","-","1","4/12","-","11","2","- (4/12?)","3","15"]
cen = CR.refine(rgb, rough, band=(20, 170)); print([int(x) for x in cen])
print(CR.grid([("start", rgb, cen[:14], labs[:14], nums[:14]), ("cont.", rgb, cen[14:], labs[14:], nums[14:])], f"{S}/ring5_grid.png", y0c=10, y1c=175))
