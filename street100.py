"""Select 100 labelled street scenes from the official OSV-5M test split."""
import csv, hashlib, io, random, zipfile
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps

def build(root, folder):
    archive = root/"images/test/00.zip"
    meta = root/"test.csv"
    if not archive.is_file() or not meta.is_file():
        raise FileNotFoundError("Choose the folder containing test.csv and images/test/00.zip")
    if (folder/"answers.csv").exists() or (folder.parent/"Street100.zip").exists():
        raise FileExistsError("A benchmark already exists. Keep it for consistent comparisons.")
    with meta.open(encoding="utf-8-sig", newline="") as fp:
        labels = {Path(r["id"].strip()).stem:r for r in csv.DictReader(fp)}
    chosen, seen, hashes, gps, counts = [], set(), set(), set(), Counter()
    with zipfile.ZipFile(archive) as z:
        names = sorted(n for n in z.namelist() if n.lower().endswith((".jpg",".jpeg",".png",".webp")))
        random.Random(0).shuffle(names)
        names = names[5000:]
        random.Random(517).shuffle(names)
        for cap in (2, 5, 100):
            for n in names:
                key = Path(n).stem
                r = labels.get(key)
                if not r or key in seen:
                    continue
                cc = r["country"].strip().upper()
                if not cc or counts[cc] >= cap:
                    continue
                try:
                    lat,lon = float(r["latitude"]),float(r["longitude"])
                    loc = round(lat,5),round(lon,5)
                    if not (-90<=lat<=90 and -180<=lon<=180) or loc in gps:
                        continue
                    with Image.open(io.BytesIO(z.read(n))) as im:
                        rgb = ImageOps.exif_transpose(im).convert("RGB")
                        rgb.info.clear()
                        buf = io.BytesIO()
                        rgb.save(buf, "JPEG", quality=95)
                    data = buf.getvalue()
                    digest = hashlib.sha256(data).hexdigest()
                    if digest in hashes:
                        continue
                    with Image.open(io.BytesIO(data)) as check:
                        check.load()
                        if check.getexif():
                            continue
                except (OSError,ValueError,zipfile.BadZipFile):
                    continue
                seen.add(key)
                hashes.add(digest)
                gps.add(loc)
                counts[cc]+=1
                chosen.append((lat,lon,cc,key,digest,data))
                if len(chosen)==100:
                    break
            if len(chosen)==100:
                break
    if len(chosen)!=100:
        raise ValueError(f"Only {len(chosen)} matches. Check test.csv and the first OSV-5M test archive.")
    random.Random(5).shuffle(chosen)
    photos = folder/"photos"
    photos.mkdir(exist_ok=True,parents=True)
    table = io.StringIO()
    rows = csv.writer(table)
    rows.writerow(["filename","lat","lon","country","id","sha256"])
    for i,(lat,lon,cc,key,digest,data) in enumerate(chosen,1):
        name = f"view_{i:03d}.jpg"
        (photos/name).write_bytes(data)
        rows.writerow([name,lat,lon,cc,key,digest])
    note = ("OpenStreetView-5M, OSV-5M authors and Mapillary contributors, test split, archive 00.\n"
            "https://huggingface.co/datasets/osv5m/osv5m\n"
            "CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/\n"
            "Original image IDs in answers.csv. Rotated per EXIF, metadata removed, renamed and JPEG re-encoded.\n"
            "Country-diverse diagnostic sample. No guarantee of disjointness from prior evaluations.\n")
    (folder/"CREDITS.txt").write_text(note,encoding="utf-8")
    (folder/"answers.csv").write_bytes(table.getvalue().encode())
    target=folder.parent/"Street100.zip"
    with zipfile.ZipFile(target,"x") as z:
        for p in [folder/"answers.csv",folder/"CREDITS.txt",*sorted(photos.glob("view_???.jpg"))]:
            z.write(p,p.relative_to(folder.parent))
    with zipfile.ZipFile(target) as z:
        if z.testzip() or len(z.namelist())!=102:
            raise ValueError("Street100 archive verification failed.")
    print("Verified 100 photos and answers in",target)

if __name__ == "__main__":
    build(Path("."), Path("Street100"))
