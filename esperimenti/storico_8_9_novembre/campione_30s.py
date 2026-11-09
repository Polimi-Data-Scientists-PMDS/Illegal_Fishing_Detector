"""Esperimento 30 s: campione di navi dai blocchi puliti a 30 s (in iCloud) nel clone.

Tiene circa 1 nave su 6, scelta da una funzione fissa dell'MMSI (la stessa nave e' tenuta o
tolta in tutti i blocchi), cosi' le righe sono circa quante quelle del 300 s (10,1 GB contro
1,66 GB di training: rapporto 6,1). Copia le righe tenute cosi' come sono (niente
riformattazione dei numeri). Legge un file alla volta e poi lo rimette solo in iCloud
(brctl evict: il file resta in iCloud, si libera solo la copia locale), per non riempire il disco.
Nell'originale non scrive niente.

  python campione_30s.py [--ogni 6]
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

SORGENTE = Path.home() / "Desktop/ais_model/dataset_dnmk/dataset_pulito/30s"
DEST = Path.home() / "codici/Illegal_Fishing_Detector/dataset_dnmk/dataset_pulito"


def tenuta(mmsi, ogni):
    """Scelta fissa e uniforme dall'MMSI (blake2b: molti MMSI finiscono con degli zeri e un
    hash moltiplicativo li sceglieva troppo spesso)."""
    return int.from_bytes(hashlib.blake2b(str(int(mmsi)).encode(), digest_size=8).digest(), "big") % ogni == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ogni", type=int, default=6)
    a = ap.parse_args()
    out_base = DEST / f"30s_campione{a.ogni}"
    riepilogo = {"ogni": a.ogni, "file": {}}
    for split in ("training", "validation"):
        (out_base / split).mkdir(parents=True, exist_ok=True)
        for src in sorted((SORGENTE / split).glob("block_*_clean_30s.csv")):
            dst = out_base / split / src.name
            if dst.exists() and (out_base / split / (src.name + ".fatto")).exists():
                print(f"{split}/{src.name}: gia' fatto", flush=True)
                continue
            t0 = time.time()
            scelte, righe, tenute = {}, 0, 0
            with open(src, "r") as fi, open(dst, "w") as fo:
                fo.write(fi.readline())                         # intestazione
                for riga in fi:
                    righe += 1
                    m = riga.split(",", 2)[1]
                    k = scelte.get(m)
                    if k is None:
                        k = scelte[m] = tenuta(m, a.ogni)
                    if k:
                        fo.write(riga)
                        tenute += 1
            navi = len(scelte)
            navi_t = sum(scelte.values())
            riepilogo["file"][f"{split}/{src.name}"] = {"righe": righe, "righe_tenute": tenute,
                                                        "navi": navi, "navi_tenute": navi_t}
            (out_base / split / (src.name + ".fatto")).write_text("")
            ev = subprocess.run(["brctl", "evict", str(src)], capture_output=True, text=True)
            print(f"{split}/{src.name}: {righe} righe, tenute {tenute} ({tenute / max(righe, 1):.1%}); "
                  f"navi {navi}, tenute {navi_t}; {time.time() - t0:.0f} s; evict {'ok' if ev.returncode == 0 else ev.stderr.strip()}",
                  flush=True)
            (out_base / "campione.json").write_text(json.dumps(riepilogo, indent=2))
    print("fatto", flush=True)


if __name__ == "__main__":
    main()
