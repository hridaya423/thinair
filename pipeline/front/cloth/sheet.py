from pathlib import Path
from PIL import Image
import sys

cache = Path(__file__).resolve().parents[3]/'.cache'
out = cache/'front/cloth'
sheet = Image.new('RGB',(1664,2340 if 'engine' in sys.argv else 1872))
def paste(img,x,y,w,h):
    sheet.paste(img.resize((w,h),Image.Resampling.LANCZOS),(x,y))
ref = Image.open(cache/'shots/critic_5_title.jpg')
paste(ref,0,0,832,468)
files = ['rest_0','left_0','right_0','wide_0'] if 'engine' in sys.argv else ['rest','left','right','wide']
for i,name in enumerate(files):
    im = Image.open(out/(name+'.jpg'))
    if i==0:
        rest=im
    paste(im,832*((i+1)%2),468*((i+1)//2),832,468)
for i,(x,y,w,h) in enumerate([(864,972,832,468),(0,972,832,468),(1728,972,832,468)]):
    box = rest.crop((x,y,x+w,y+h))
    box.save(out/('crop%d.jpg'%i),quality=98)
    paste(box,(1-i%2)*832,936+468*min(i,1),832,468)
if 'engine' in sys.argv:
    paste(Image.open(out/'pointer_0.jpg'),0,1872,832,468)
    paste(Image.open(out/'wide_0.jpg').crop((824,972,1656,1440)),832,1872,832,468)
sheet.save(out/(sys.argv[1]+'.jpg'),quality=96)

