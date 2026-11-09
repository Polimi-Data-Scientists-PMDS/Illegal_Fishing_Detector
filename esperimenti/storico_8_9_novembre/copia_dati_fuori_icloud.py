"""Copia fuori da iCloud i dati che servono al ramo guglielmo (cadenza 300 s).
Gli originali su iCloud restano dove sono. Le destinazioni sono gia' in .gitignore."""
import filecmp
import os
import shutil
import subprocess
import sys
import time

SRC = "/Users/wax/Desktop/ais_model"
DST = "/Users/wax/codici/Illegal_Fishing_Detector"
CARTELLE = ["dataset_dnmk/dataset_pulito/300s/training",
            "dataset_dnmk/dataset_pulito/300s/validation"]
FILE_SINGOLI = ["training/checkpoints/300s/sequences.npz"]
DATALESS = 0x40000000

rel = list(FILE_SINGOLI)
for c in CARTELLE:
    rel += [os.path.join(c, f) for f in sorted(os.listdir(os.path.join(SRC, c)))
            if not f.startswith(".")]

def dataless(p):
    return bool(os.stat(p).st_flags & DATALESS)

tot = sum(os.stat(os.path.join(SRC, r)).st_size for r in rel)
print(f"{len(rel)} file, {tot / 1e9:.2f} GB", flush=True)
for r in rel:
    if dataless(os.path.join(SRC, r)):
        subprocess.run(["brctl", "download", os.path.join(SRC, r)], check=False)

# un file finale esiste solo se e' gia' stato copiato e verificato (si scrive su .parziale e poi si rinomina)
fatti, t0 = {r for r in rel if os.path.exists(os.path.join(DST, r))}, time.time()
print(f"gia' copiati prima: {len(fatti)}", flush=True)
while len(fatti) < len(rel):
    for r in rel:
        s, d = os.path.join(SRC, r), os.path.join(DST, r)
        if r in fatti or dataless(s):
            continue
        os.makedirs(os.path.dirname(d), exist_ok=True)
        tmp = d + ".parziale"
        shutil.copyfile(s, tmp)
        if not filecmp.cmp(s, tmp, shallow=False):
            sys.exit(f"ERRORE: copia diversa dall'originale: {r}")
        os.replace(tmp, d)
        fatti.add(r)
        print(f"[{time.time() - t0:5.0f} s] copiato e verificato ({len(fatti)}/{len(rel)}): {r}", flush=True)
    if len(fatti) < len(rel):
        if time.time() - t0 > 3 * 3600:
            sys.exit("ERRORE: dopo 3 ore iCloud non ha ancora scaricato tutto")
        time.sleep(20)
print(f"FATTO: {len(rel)} file copiati e verificati in {time.time() - t0:.0f} s", flush=True)
