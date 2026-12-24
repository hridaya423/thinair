import requests, json, sys
from concurrent.futures import ThreadPoolExecutor
B="984000,6567000,996000,6579000"
def get(t):
    out=[];start=0
    while True:
        u=f"https://data.geopf.fr/wfs/ows?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature&TYPENAMES={t}&SRSNAME=EPSG:2154&BBOX={B},EPSG:2154&OUTPUTFORMAT=application/json&COUNT=5000&STARTINDEX={start}"
        r=requests.get(u,timeout=120)
        try: j=r.json()
        except Exception: return t,'ERR '+r.text[:300]
        out+=j['features']; start+=5000
        if len(j['features'])<5000: break
    json.dump(out,open(t.split(':')[1]+'.json','w')); 
    return t,len(out),(json.dumps(out[0]['properties'])[:900] if out else '')
T=["BDTOPO_V3:batiment","BDTOPO_V3:zone_de_vegetation","BDTOPO_V3:transport_par_cable","BDTOPO_V3:pylone","BDTOPO_V3:troncon_de_route","BDTOPO_V3:surface_hydrographique","BDTOPO_V3:cours_d_eau","BDTOPO_V3:troncon_hydrographique","BDTOPO_V3:piste_d_aerodrome","BDTOPO_V3:zone_d_activite_ou_d_interet","BDTOPO_V3:detail_orographique","BDTOPO_V3:lieu_dit_non_habite","BDTOPO_V3:construction_ponctuelle","BDTOPO_V3:construction_surfacique","BDTOPO_V3:construction_lineaire"]
with ThreadPoolExecutor(5) as ex:
    for r in ex.map(get,T): print(r)
