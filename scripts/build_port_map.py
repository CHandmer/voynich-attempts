"""Map of the ports of European contact by 1440 (Context tab). Land: Natural Earth 1:50m (public domain), data/geo/ne_50m_land.geojson.
Port coordinates are approximate (one point per port group, hand-entered). -> site/data/port_map.json"""
import json, math, pathlib, datetime
R = pathlib.Path(__file__).resolve().parents[1]
LON0, LON1, LAT0, LAT1, W = -20.0, 123.0, -3.0, 56.0, 1000.0
CX = math.cos(math.radians(32)); K = W / ((LON1 - LON0) * CX); H = round((LAT1 - LAT0) * K)
def xy(lon, lat): return round((lon - LON0) * CX * K, 1), round((LAT1 - lat) * K, 1)
XY = {  # (lon, lat), approximate
 "Caffa (Feodosia)": (35.38, 45.03), "Soldaia (Sudak)": (34.97, 44.84), "Cembalo (Balaklava)": (33.6, 44.5), "Tana (Azov)": (39.42, 47.1),
 "Matrega and Copa (Taman)": (36.7, 45.2), "Sevastopolis (Sukhumi)": (41.0, 43.0), "Trebizond": (39.72, 41.0),
 "Moncastro and Licostomo (Danube–Dniester mouths)": (30.35, 46.2), "Pera / Galata (Constantinople)": (28.97, 41.03),
 "Sarai and Astrakhan (Golden Horde, inland via Tana)": (46.5, 47.6), "Tabriz and Sultaniyya (inland via Trebizond)": (46.3, 38.1),
 "Chios, Lesbos, Phocaea": (26.1, 38.4), "Crete (Candia), Negroponte, Modon, Coron, Corfu": (25.13, 35.34), "Rhodes": (28.22, 36.43),
 "Famagusta and Nicosia (Cyprus)": (33.94, 35.12), "Beirut, Tripoli, Damascus, Aleppo": (35.5, 33.9), "Alexandria and Cairo": (29.92, 31.2),
 "Tunis, Bougie, Honaine": (10.18, 36.8), "Ceuta": (-5.32, 35.89), "Granada and Málaga": (-4.4, 36.9), "Majorca, Valencia, Barcelona": (2.65, 39.57),
 "Malta and Sicily": (14.4, 36.4), "Ragusa (Dubrovnik)": (18.09, 42.65), "Canary Islands": (-15.5, 28.1),
 "Morocco and Saharan coast (Cape Bojador 1434, Rio de Oro 1436)": (-14.5, 26.1), "Ethiopian court (inland via the Red Sea)": (39.0, 11.6),
 "Aden and Jeddah": (45.03, 12.8), "Hormuz": (56.46, 27.06), "Thana and Sopara (near Mumbai)": (72.97, 19.2), "Cambay and Broach (Gujarat)": (72.6, 22.3),
 "Honavar and the Kanara coast (Pacamuria, Mount Eli)": (74.45, 14.28), "Calicut": (75.78, 11.25), "Cochin": (76.26, 9.96), "Quilon (Kollam)": (76.6, 8.89),
 "Vijayanagara (inland)": (76.47, 15.33), "Mylapore (San Thomé)": (80.27, 13.03), "Bengal and the Ganges ports": (89.6, 22.6),
 "Inland India (Deccan and eastern hills, trading through these ports)": (79.0, 19.5), "Ceylon": (80.6, 7.5), "Maldives": (73.5, 4.2),
 "Arakan, Pegu, Ava, Tenasserim": (96.5, 17.3), "Sumatra (Samudra-Pasai) and Java": (97.2, 5.1), "Champa": (109.2, 13.8),
 "Zaytun (Quanzhou), Canton, Khanbaliq": (118.6, 24.9)}
HOME = [("Venice", 12.33, 45.44), ("Genoa", 8.93, 44.41), ("Barcelona", 2.17, 41.39), ("Lisbon", -9.14, 38.72), ("Florence", 11.25, 43.77)]
def ring_path(ring):
    pts = [xy(lo, la) for lo, la in ring]
    if all(x < -5 or x > W + 5 for x, _ in pts) or all(y < -5 or y > H + 5 for _, y in pts): return ""
    out = [pts[0]]
    for p in pts[1:]:
        if abs(p[0] - out[-1][0]) + abs(p[1] - out[-1][1]) >= 1.2: out.append(p)
    if len(out) < 3: return ""
    return "M" + "L".join(f"{x:g},{y:g}" for x, y in out) + "Z"
G = json.load(open(R / "data/geo/ne_50m_land.geojson"))
paths = []
for f in G["features"]:
    g = f["geometry"]; polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    for poly in polys:
        for ring in poly[:1]: paths.append(ring_path(ring))
land = "".join(p for p in paths if p)
ctx = json.load(open(R / "site/data/context.json")); P = ctx["ports2"]["ports"]
miss = [p["port"] for p in P if p["port"] not in XY]; assert not miss, miss
ports = []
for p in P:
    x, y = xy(*XY[p["port"]]); ports.append(dict(port=p["port"], x=x, y=y, evidence=p["evidence"], region=p["region"], presence=p["presence"], langs=[l["lang"] for l in p["langs"]]))
# spread overlapping dots for display (min 13 px apart); true position kept as tx, ty with a leader line
for q in ports: q["tx"], q["ty"] = q["x"], q["y"]
for _ in range(400):
    moved = False
    for i, a in enumerate(ports):
        for b in ports[i + 1:]:
            dx, dy = b["x"] - a["x"], b["y"] - a["y"]; d = math.hypot(dx, dy)
            if d < 13:
                if d < 1e-6: dx, dy, d = 1.0, 0.3, math.hypot(1.0, 0.3)
                f = (13 - d) / 2 / d; a["x"] -= dx * f; a["y"] -= dy * f; b["x"] += dx * f; b["y"] += dy * f; moved = True
    if not moved: break
for q in ports: q["x"], q["y"] = round(q["x"], 1), round(q["y"], 1)
assert min(math.hypot(a["x"] - b["x"], a["y"] - b["y"]) for i, a in enumerate(ports) for b in ports[i + 1:]) >= 12.9, "dots overlap"
print("max displacement px:", round(max(math.hypot(q["x"] - q["tx"], q["y"] - q["ty"]) for q in ports), 1))
langs = {}
for p in P:
    for l in p["langs"]: langs.setdefault(l["lang"], []).append(p["port"])
out = dict(updated=datetime.date.today().isoformat(), w=W, h=H, land=land, ports=ports, home=[dict(name=n, x=xy(lo, la)[0], y=xy(lo, la)[1]) for n, lo, la in HOME],
           grid=[dict(lon=lo, x=xy(lo, 0)[0]) for lo in range(0, 121, 20)] , grid_lat=[dict(lat=la, y=xy(0, la)[1]) for la in range(0, 56, 10)],
           n_langs=len(langs), lang_ports=sorted(([k, len(v)] for k, v in langs.items()), key=lambda t: (-t[1], t[0])))
json.dump(out, open(R / "site/data/port_map.json", "w"), ensure_ascii=False)
print(len(ports), "ports", len(langs), "languages", round(len(land) / 1024), "KB land, H =", H)
