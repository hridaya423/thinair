import os
import html
import json
import re
import sys
import time
from urllib.parse import unquote
from pathlib import Path
import requests
from paths import WORK

cache = WORK / 'v2'
cache.mkdir(parents=True, exist_ok=True)
session = requests.Session()
session.headers['User-Agent'] = 'AlpineGameAudio/2.0'

def download(sid):
    out = cache / f'{sid}.ogg'
    if out.exists():
        return
    p = session.get(f'https://freesound.org/s/{sid}/', timeout=10)
    p.raise_for_status()
    lic = re.search(r'creativecommons.org/(publicdomain/zero/1.0|licenses/by/[234].0)/', p.text)
    if not lic:
        return
    tag = lambda key: html.unescape(re.search(f'data-{key}="([^"]+)"', p.text)[1])
    url = f'https://cdn.freesound.org/previews/{sid//1000}/{sid}_{tag("user-id")}-hq.ogg'
    data = dict(title=tag('title'), author=unquote(p.url.split('/')[4]), link=p.url, licence=lic[1], preview=url)
    r = session.get(url, timeout=15, headers={'Range':'bytes=0-' + os.getenv('SFX_LIMIT','5400000')})
    r.raise_for_status()
    assert r.content.startswith(b'OggS')
    out.write_bytes(r.content)
    out.with_suffix('.json').write_text(json.dumps(data, ensure_ascii=False), 'utf8')
    print(sid, len(r.content), flush=True)

if __name__ == '__main__':
    for sid in map(int, sys.argv[1:]):
        try:
            download(sid)
        except Exception as exc:
            print(sid, str(exc), flush=True)
        time.sleep(.45)

