"""Build the v8 page: main = MoGe-2 side grip; comparison with VDA at the end.
usage: page_v8.py <eps_moge.json> <eps_vda.json> <depth_compare.json> <out.html> [--embed <videos dir> <videos_vda dir>]"""
import json, sys, base64, os, statistics as st
em, ev, dc, out = sys.argv[1:5]
EPM, EPV = json.load(open(em)), json.load(open(ev))
D = json.load(open(dc))
def med(v):
    v = [x for x in v if x == x]; return round(st.median(v), 1) if v else None
NAMES = {"MoGe+Kabsch (current)": "MoGe-2 (used for the main replays)", "VDA offline+Kabsch": "VDA offline (used for the comparison replays)",
         "VDA offline+PnP": "VDA offline + MediaPipe PnP", "oVDA stream+Kabsch": "VDA streaming (online)", "oVDA stream+PnP": "VDA streaming + MediaPipe PnP"}
DEPTH = [dict(name=NAMES.get(k, k), rel=med([a for a, b in v]), drift=med([b for a, b in v])) for k, v in D.items()]
embed = {}
if "--embed" in sys.argv:
    i = sys.argv.index("--embed")
    for key, d in (("m", sys.argv[i + 1]), ("v", sys.argv[i + 2])):
        for f in sorted(os.listdir(d)):
            if f.endswith("_compare.mp4"):
                embed[key + ":" + f.split("_compare")[0]] = "data:video/mp4;base64," + base64.b64encode(open(os.path.join(d, f), "rb").read()).decode()
html = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "page_v8_template.html")).read()
html = html.replace("/*EPM*/[]", json.dumps(EPM)).replace("/*EPV*/[]", json.dumps(EPV)).replace("/*DEPTH*/[]", json.dumps(DEPTH))
html = html.replace("/*EMBED*/{}", json.dumps(embed))
open(out, "w").write(html)
print(out, round(len(html) / 1e6, 1), "MB")
