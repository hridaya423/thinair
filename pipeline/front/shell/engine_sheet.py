from pathlib import Path
from PIL import Image, ImageDraw

out = Path(__file__).resolve().parents[3]/'.cache/front/shell'
sheet = Image.new('RGB',(1920,2860),(19,24,31))
draw = ImageDraw.Draw(sheet)
views = [
    (out.parents[1]/'shots/critic_5_title.jpg','Reference'),
    (out/'review_0.jpg','WebGPU   |   thaw 90%'),
    (out/'review_1.jpg','Partial melt'),
    (out/'review_2.jpg','Wide'),
    (out/'swing_0.jpg','25 degrees left'),
    (out/'swing_1.jpg','25 degrees right'),
    (out/'swing_2.jpg','Approach'),
    (out/'review_0.jpg','Paint and rubber', (223,0)),
    (out/'review_0.jpg','Ivory paint and hinge', (1600,0)),
    (out/'review_0.jpg','Nose seal', (750,869))
]
for i,(file,name,*crop) in enumerate(views):
    im = Image.open(file)
    if crop:
        x,y = crop[0]
        im = im.crop((x,y,x+960,y+540))
    x,y = i%2*960,i//2*572
    sheet.paste(im.resize((960,540),Image.Resampling.LANCZOS),(x,y))
    draw.text((x+15,y+550),name,fill=(218,228,233))
sheet.save(out/'engine.jpg',quality=97)
