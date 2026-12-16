"""Compose three unretouched EEVEE renders using system Python and Pillow."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def system_python():
    override=os.environ.get('CH2_BOARD_PYTHON')
    if override:
        return override
    launcher=shutil.which('py')
    candidates=[]
    if launcher:
        listing=subprocess.run([launcher,'-0p'],capture_output=True,text=True,errors='replace')
        candidates=re.findall(r'(?im)([a-z]:\\[^\r\n]*?python\.exe)\s*$',listing.stdout)
    fallback=shutil.which('python')
    if fallback and 'windowsapps' not in fallback.lower():
        candidates.append(fallback)
    for path in candidates:
        if Path(path).is_file() and subprocess.run([path,'-B','-c','import PIL,numpy'],capture_output=True).returncode==0:
            return path
    raise RuntimeError('Set CH2_BOARD_PYTHON to a system Python with Pillow and NumPy.')


def compose(folder, output, meta):
    from PIL import Image, ImageDraw, ImageFont
    board = Image.new('RGB',(1280,720),'#171e21')
    draw = ImageDraw.Draw(board)
    def label(x,y,s,font,size,ink):
        draw.text((x,y),s,font=ImageFont.truetype('C:/Windows/Fonts/'+font,size),fill=ink,anchor='lm')
    ivory,muted,gold = '#f0ede3','#aab7b8','#d7a96c'
    label(20,17,'BLACKANVIL   /   ENVIRONMENT ART', 'consolab.ttf',12,gold)
    label(18,47,meta['en'],'georgia.ttf',31,ivory)
    label(819,23,meta['zh'],'msyhbd.ttc',21,ivory)
    label(820,52,'CHAPTER II    /    ASSET LIBRARY    /    '+meta['plate'],'consola.ttf',13,muted)
    for i,(x,y,w,h) in enumerate(((14,77,788,584),(816,77,450,278),(816,383,450,278))):
        with Image.open(Path(folder)/(str(i)+'.png')) as im:
            board.paste(im.convert('RGB').resize((w,h),Image.Resampling.LANCZOS),(x,y))
    label(817,369,'02   EYE LEVEL  /  1.70 M','consola.ttf',12,gold)
    label(1053,368,meta['eye'],'msyh.ttc',13,muted)
    label(16,681,'01   TACTICAL  /  45 DEG','consola.ttf',13,gold)
    label(816,681,'03   MATERIAL DETAIL','consola.ttf',13,gold)
    label(1053,680,meta['detail'],'msyh.ttc',13,muted)
    draw.line((14,698,1266,698),fill='#3c484a')
    label(16,709,meta['note'],'msyh.ttc',12,muted)
    label(1039,710,'WO-009   /   EEVEE   /   5.2','consola.ttf',12,muted)
    board.save(output,optimize=True)


def inspect(path):
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        result=dict(size=list(im.size),format=im.format,panels={})
        im.load()
        for name,rect in (('tactical',(14,77,802,661)),('eye',(816,77,1266,355)),('detail',(816,383,1266,661))):
            values=np.asarray(im.convert('RGB').crop(rect)).astype(float) @ [.2126,.7152,.0722]
            result['panels'][name]=dict(mean=round(float(values.mean()),2),stdev=round(float(values.std()),2),
                p05_p95=[round(float(x),2) for x in np.percentile(values,[5,95])])
        return result


if __name__ == '__main__':
    if sys.argv[1]=='--inspect':
        print(json.dumps(inspect(sys.argv[2])))
    else:
        compose(sys.argv[1],sys.argv[2],json.loads(sys.argv[3]))

