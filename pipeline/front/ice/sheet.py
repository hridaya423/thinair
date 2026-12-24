from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parents[3]
cache = root/'.cache/front/ice'
folder = cache/'engine'
width,height = 1024,576
sheet = Image.new('RGB',(2*width,5*(height+40)),'#101722')
pen = ImageDraw.Draw(sheet)
font = ImageFont.truetype('segoeui.ttf',21)

def tile(i,path,title,crop=None):
    x,y = i%2*width,i//2*(height+40)
    im = Image.open(path).convert('RGB')
    if crop:
        im = im.crop(crop)
    im.thumbnail((width,height),Image.Resampling.LANCZOS)
    sheet.paste(im,(x+(width-im.width)//2,y+(height-im.height)//2))
    pen.text((x+17,y+height+5),title,font=font,fill='#d5dce7')

tile(0,root/'.cache/shots/critic_5_title.jpg','Reference   /   thawed')
for i,name,title in [
    (1,'rest','Thawed   /   resting view'),(3,'frozen','Frozen   /   resting view'),
    (4,'left','Left   /   25°'),(5,'right','Right   /   25°'),
    (6,'wide','Opening view'),(7,'partial','Mid thaw')]:
    tile(i,folder/(name+'.jpg'),title)
tile(8,folder/'rest.jpg','Lettering   /   1:1',(768,80,1792,656))
tile(9,folder/'partial.jpg','Rime   /   1:1',(768,864,1792,1440))
sheet.save(cache/'sheet.jpg',quality=95,subsampling=0)

