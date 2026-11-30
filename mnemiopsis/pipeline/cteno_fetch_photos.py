"""Fetch real photos of Mnemiopsis leidyi from Wikimedia Commons (CC licenses).
Downloads the exact set used by the director + credits.json for attribution.
Usage: python3 cteno_fetch_photos.py   (writes into photos/)
"""
import urllib.request, urllib.parse, json, os, time, sys

TITLES = [
    "File:Ctenophora Mnemiopsis leidyi 2.png",
    "File:Mnemiopsis leidyi.png",
    "File:Mnemiopsis leidyi (I0853) (14921061575).jpg",
    "File:Mnemiopsis leidyi - Oslofjord, Norway.jpg",
    "File:Mnemiopsis leidyi 001.png",
    "File:Mnemiopsis leidyi 004.png",
    "File:Mnemiopsis leidyi 007.png",
    "File:Sea walnut, Boston Aquarium.jpg",
]
NAMES = {
    "File:Ctenophora Mnemiopsis leidyi 2.png": "ph_00_Ctenophora_Mnemiopsis_leidyi_2_png.jpg",
    "File:Mnemiopsis leidyi.png": "ph_01_Mnemiopsis_leidyi_png.jpg",
    "File:Mnemiopsis leidyi (I0853) (14921061575).jpg": "ph_02_Mnemiopsis_leidyi__I0853___14921061.jpg",
    "File:Mnemiopsis leidyi - Oslofjord, Norway.jpg": "ph_03_Mnemiopsis_leidyi___Oslofjord__Norw.jpg",
    "File:Mnemiopsis leidyi 001.png": "ph_04_Mnemiopsis_leidyi_001_png.jpg",
    "File:Mnemiopsis leidyi 004.png": "ph_05_Mnemiopsis_leidyi_004_png.jpg",
    "File:Mnemiopsis leidyi 007.png": "ph_06_Mnemiopsis_leidyi_007_png.jpg",
    "File:Sea walnut, Boston Aquarium.jpg": "ph_20_Sea_walnut__Boston_Aquarium_jpg.jpg",
}
UA = {"User-Agent": "ScienceTikTokPipeline/1.0 (one-shot fetch for CC-licensed photos)"}

def main():
    os.makedirs("photos", exist_ok=True)
    url = ("https://commons.wikimedia.org/w/api.php?action=query&format=json"
           "&prop=imageinfo&iiprop=url%7Csize%7Cextmetadata&iiurlwidth=2160&titles="
           + urllib.parse.quote("|".join(TITLES)))
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        d = json.load(r)
    meta = []
    for p in d["query"]["pages"].values():
        title = p["title"]
        if title not in NAMES:
            continue
        ii = p.get("imageinfo", [{}])[0]
        em = ii.get("extmetadata", {})
        tu = ii.get("thumburl") or ii.get("url")
        dest = "photos/" + NAMES[title]
        if os.path.exists(dest):
            print("skip", dest); continue
        for attempt in range(3):
            try:
                with urllib.request.urlopen(urllib.request.Request(tu, headers=UA), timeout=120) as r2:
                    data = r2.read()
                open(dest, "wb").write(data)
                meta.append({"file": NAMES[title], "title": title,
                             "license": em.get("LicenseShortName", {}).get("value", "?"),
                             "artist": em.get("Artist", {}).get("value", "?")})
                print("ok", dest, len(data) // 1024, "KB")
                break
            except Exception as e:
                print("retry", title, e); time.sleep(20)
        time.sleep(2.0)
    if os.path.exists("photos/credits.json"):
        meta = json.load(open("photos/credits.json"))
    else:
        json.dump(meta, open("photos/credits.json", "w"), indent=1, ensure_ascii=False)
    print("done:", len(meta))

if __name__ == "__main__":
    main()
