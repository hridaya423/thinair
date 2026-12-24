import json, os, subprocess, sys

from build_list import ASSETS

root = sys.argv[1]


def get(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        subprocess.check_call(['curl', '-sS', '--fail', '-A', 'Mozilla/5.0 (generic-client)', '-o', path + '.part', url])
        os.replace(path + '.part', path)


for name in ASSETS:
    folder = os.path.join(root, name)
    meta = os.path.join(folder, 'files.json')
    get('https://api.polyhaven.com/files/' + name, meta)
    with open(meta, encoding='utf-8') as file:
        gltf = json.load(file)['gltf']['2k']['gltf']
    get(gltf['url'], os.path.join(folder, name + '.gltf'))
    for relative, part in gltf['include'].items():
        if '..' in relative or os.path.isabs(relative):
            raise SystemExit('bad path ' + relative)
        get(part['url'], os.path.join(folder, relative))
    print(name)
