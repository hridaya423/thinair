from pathlib import Path
import sys
from PIL import Image, ImageDraw

folder = Path(__file__).resolve().parents[3] / '.cache/front/shell' / sys.argv[1]
sources = [folder.parents[2]/'shots/critic_5_title.jpg']+[folder/(v+'.jpg') for v in ['rest','wide','right','left','lip','brow','hinge','back']]
images = [path for path in sources if path.exists()]
w = int(sys.argv[2])
h = w*9//16
out = Image.new('RGB',(w*2,((len(images)+1)//2)*(h+22)),(19,24,31))
draw = ImageDraw.Draw(out)
for i,path in enumerate(images):
    x,y = i%2*w,i//2*(h+22)
    out.paste(Image.open(path).resize((w,h),Image.Resampling.LANCZOS),(x,y))
    draw.text((x+10,y+h+4),path.stem,fill='white')
out.save(folder/'sheet.jpg',quality=96)
