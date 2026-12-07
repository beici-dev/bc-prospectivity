"""下载全部公开数据。幂等：已存在则跳过。"""
import sys, zipfile, urllib.request, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
(ROOT / "out").mkdir(exist_ok=True)
(ROOT / "data").mkdir(exist_ok=True)
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

ITEMS = [
    ("rgs.zip",
     "https://cmscontent.nrs.gov.bc.ca/geoscience/PublicationCatalogue/GeoFile/BCGS_GF2020-08.zip",
     "rgs", "BC 省区域化探（RGS）"),
    ("minfile.csv",
     "https://catalogue.data.gov.bc.ca/dataset/92206d94-bc64-4111-a295-cd14eb5a501c/resource/"
     "120d5ee6-bff5-4cbe-b106-e419c790c395/download/minfile_mineral.csv",
     None, "MINFILE 矿床数据库"),
    ("ngs.zip",
     "https://mrdata.usgs.gov/ngs/ngs.zip",
     "ngs", "USGS 全国化探（对照）"),
]

def fetch(name, url, extract_to, label):
    dst = DATA / name
    if dst.exists():
        print(f"[跳过] {label} 已存在 ({dst.stat().st_size/1e6:.1f} MB)")
    else:
        print(f"[下载] {label} ...", flush=True)
        urllib.request.urlretrieve(url, dst)
        print(f"       完成 {dst.stat().st_size/1e6:.1f} MB")
    if extract_to:
        out = DATA / extract_to
        if not out.exists():
            out.mkdir()
            with zipfile.ZipFile(dst) as z:
                z.extractall(out)
            print(f"       解压到 {out}")

def main():
    for item in ITEMS:
        try:
            fetch(*item)
        except Exception as e:
            print(f"[失败] {item[3]}: {e}", file=sys.stderr)
    print("\n数据就绪。下一步: python src/01_profile.py")

if __name__ == "__main__":
    main()
