import json
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'datasets/ai-regeneration-20261022'
items=json.loads((Path(__file__).parent/'selection.json').read_text())['records']
for start in range(0,15,3):
    board=Image.new('RGB',(1280,1320),'white'); draw=ImageDraw.Draw(board)
    for ri,r in enumerate(items[start:start+3]):
        sid=r['selection_id']
        paths=[DATA/'references'/(sid+'.png')]+[DATA/'generated'/(sid+'-'+c+'.png') for c in 'ABC']
        for col,(label,path) in enumerate(zip(['SOURCE','A background/light','B viewpoint','C combined'],paths)):
            draw.text((col*320+7,ri*440+8),sid+' '+label,fill='black')
            if not path.exists(): continue
            with Image.open(path) as im: small=ImageOps.contain(im.convert('RGB'),(310,400))
            board.paste(small,(col*320+(320-small.width)//2,ri*440+35+(400-small.height)//2))
    board.save(DATA/'review'/f'comparison-{start+1:02d}-{start+3:02d}.jpg',quality=95)
print('Comparison sheets refreshed; display only, not used for model inference.')
