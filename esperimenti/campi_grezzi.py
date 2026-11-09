"""Quali campi ci sono davvero in un file giornaliero grezzo della DMA, e quanto sono pieni.

Legge lo zip senza estrarlo. Conta:
- le colonne del file;
- per ogni colonna, quante righe (navi Class A/B) hanno un valore vero (non vuoto, non "Undefined"/"Unknown");
- per nave (MMSI): tipo piu' frequente, lunghezza, larghezza, pescaggio, destinazione, stati di navigazione;
- le stesse cose ristrette alle navi e ai punti del nostro dataset a 300 s di quel giorno;
- le navi delle 20 tracce del visore.

Uso: python -I campi_grezzi.py <zip> <giorno AAAA-MM-GG> <cartella di uscita>
"""

import io
import json
import re
import sys
import zipfile
import glob
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
SRC = REPO / "dataset_dnmk" / "dataset_pulito" / "300s"
VISORE = REPO / "valutazione" / "visore" / "visore_inferenza.html"
VUOTI = {"", "undefined", "unknown", "nan", "none", "not available", "unknown value"}
CLASSI = {"Class A", "Class B"}


def pieno(s):
    return ~s.astype(str).str.strip().str.lower().isin(VUOTI) & s.notna()


def punti_nostri(giorno):
    parti = []
    for f in glob.glob(str(SRC / "*" / "block_*_clean_300s.csv")):
        a, b = re.search(r"block_(\d{4}-\d{2}-\d{2})_to_(\d{4}-\d{2}-\d{2})", f).groups()
        if not (a <= giorno <= b):
            continue
        for ch in pd.read_csv(f, usecols=["Timestamp", "MMSI", "SOG"], chunksize=2_000_000):
            ch = ch[ch["Timestamp"].str.startswith(giorno)]
            parti.append(ch.assign(split=Path(f).parent.name))
    return pd.concat(parti, ignore_index=True)


def main():
    zp, giorno, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(zp)
    csv = [n for n in z.namelist() if n.endswith(".csv")][0]
    with z.open(csv) as fh:
        testa = pd.read_csv(io.TextIOWrapper(fh), nrows=0).columns.tolist()
    print("file:", csv, "\ncolonne:", testa, flush=True)

    righe = Counter()
    piene = Counter()
    classi = Counter()
    tipo = defaultdict(Counter)        # MMSI -> Ship type -> righe
    stato = defaultdict(Counter)       # MMSI -> Navigational status -> righe
    dest = defaultdict(Counter)
    num = {c: defaultdict(list) for c in ("Length", "Width", "Draught") if c in testa}
    stati_righe = Counter()
    classe_nave = {}
    with z.open(csv) as fh:
        for ch in pd.read_csv(io.TextIOWrapper(fh), dtype=str, chunksize=2_000_000, keep_default_na=False):
            classi.update(ch["Type of mobile"].value_counts().to_dict())
            ch = ch[ch["Type of mobile"].isin(CLASSI)]
            ch = ch[ch["MMSI"].str.fullmatch(r"\d+")]
            m = ch["MMSI"].astype(np.int64)
            righe["tutte"] += len(ch)
            for c in testa:
                piene[c] += int(pieno(ch[c]).sum())
            for (k, v), n in ch.groupby([m, ch["Ship type"]]).size().items():
                tipo[k][v] += int(n)
            for (k, v), n in ch.groupby([m, ch["Navigational status"]]).size().items():
                stato[k][v] += int(n)
            stati_righe.update(ch["Navigational status"].value_counts().to_dict())
            if "Destination" in testa:
                ok = pieno(ch["Destination"])
                for (k, v), n in ch[ok].groupby([m[ok], ch["Destination"][ok].str.strip().str.upper()]).size().items():
                    dest[k][v] += int(n)
            for c in num:
                v = pd.to_numeric(ch[c], errors="coerce")
                ok = v > 0
                for k, x in v[ok].groupby(m[ok]).median().items():
                    num[c][k].append(float(x))
            for k, v in zip(m, ch["Type of mobile"]):
                classe_nave[k] = v
            print(f"  {righe['tutte']:,} righe Class A/B", flush=True)

    def valido(cnt):
        c = {k: v for k, v in cnt.items() if str(k).strip().lower() not in VUOTI}
        return max(c, key=c.get) if c else None

    navi = pd.DataFrame({
        "MMSI": list(tipo),
        "classe": [classe_nave.get(k) for k in tipo],
        "tipo": [valido(tipo[k]) for k in tipo],
        "lunghezza": [np.median(num["Length"][k]) if num.get("Length", {}).get(k) else np.nan for k in tipo],
        "larghezza": [np.median(num["Width"][k]) if num.get("Width", {}).get(k) else np.nan for k in tipo],
        "pescaggio": [np.max(num["Draught"][k]) if num.get("Draught", {}).get(k) else np.nan for k in tipo],
        "destinazione": [valido(dest[k]) for k in tipo],
        "stati": [";".join(f"{s}:{n}" for s, n in stato[k].most_common(4)) for k in tipo],
        "righe": [sum(tipo[k].values()) for k in tipo],
    })
    navi["pesca_dichiarata"] = [stato[k].get("Engaged in fishing", 0) for k in navi["MMSI"]]
    navi.to_csv(out / f"navi_{giorno}.csv", index=False)

    ris = {"giorno": giorno, "colonne": testa, "righe_classe_A_B": righe["tutte"], "tipi_di_mobile": dict(classi),
           "righe_piene": {c: piene[c] / max(righe["tutte"], 1) for c in testa},
           "stati_navigazione_righe": dict(stati_righe.most_common())}
    print("\n=== tutte le navi Class A/B del giorno:", len(navi))
    print("righe con un valore vero, per colonna:")
    for c in testa:
        print(f"  {c:32s} {ris['righe_piene'][c]:6.1%}")
    print("navi con: tipo", f"{navi['tipo'].notna().mean():.0%}", " lunghezza", f"{navi['lunghezza'].notna().mean():.0%}",
          " pescaggio", f"{navi['pescaggio'].notna().mean():.0%}", " destinazione", f"{navi['destinazione'].notna().mean():.0%}")
    print("tipo di nave (navi):", navi["tipo"].fillna("(vuoto)").value_counts().to_dict())
    print("stato di navigazione (righe):", dict(stati_righe.most_common(12)))
    pd_ = navi[navi["pesca_dichiarata"] > 0]
    print(f"navi che dichiarano almeno una volta 'Engaged in fishing': {len(pd_)}; il loro tipo:",
          pd_["tipo"].fillna("(vuoto)").value_counts().to_dict())
    print("Class A/B (navi):", navi["classe"].value_counts().to_dict())
    print("tipo per classe:", navi.groupby("classe")["tipo"].apply(lambda s: s.fillna("(vuoto)").value_counts().head(6).to_dict()).to_dict())

    # nostro dataset di quel giorno
    nostri = punti_nostri(giorno)
    mov = nostri[nostri["SOG"] >= 2.0]
    t = navi.set_index("MMSI")
    for nome, d in (("tutti i nostri punti", nostri), ("nostri punti in movimento (SOG >= 2)", mov)):
        tp = d["MMSI"].map(t["tipo"])
        print(f"\n=== {nome}: {len(d):,} punti di {d['MMSI'].nunique():,} navi")
        print(f"  punti con tipo noto {tp.notna().mean():.1%}, con lunghezza {d['MMSI'].map(t['lunghezza']).notna().mean():.1%}, "
              f"con pescaggio {d['MMSI'].map(t['pescaggio']).notna().mean():.1%}, con destinazione {d['MMSI'].map(t['destinazione']).notna().mean():.1%}")
        print("  punti per tipo:", (tp.fillna("(vuoto)").value_counts(normalize=True).round(3) * 100).head(14).to_dict())
        ris[nome] = {"punti": len(d), "navi": int(d["MMSI"].nunique()), "tipo_noto": float(tp.notna().mean()),
                     "per_tipo": tp.fillna("(vuoto)").value_counts(normalize=True).to_dict()}

    # tracce del visore
    s = VISORE.read_text(encoding="utf-8")
    i = s.index("const D = ") + len("const D = ")
    D, _ = json.JSONDecoder().raw_decode(s[i:])
    print("\n=== navi delle tracce del visore presenti nel file:")
    ris["visore"] = {}
    for k, tr in enumerate(D["tracce"]):
        mm = tr["mmsi"]
        if mm in t.index:
            r = t.loc[mm]
            print(f"  traccia {k + 1:2d} MMSI {mm}: tipo {r['tipo']}, {r['classe']}, lunga {r['lunghezza']} m, larga {r['larghezza']} m, "
                  f"pescaggio {r['pescaggio']} m, destinazione {r['destinazione']}, stati {r['stati']}")
            ris["visore"][k + 1] = {c: (None if pd.isna(r[c]) else (r[c].item() if hasattr(r[c], "item") else r[c]))
                                    for c in ("tipo", "classe", "lunghezza", "larghezza", "pescaggio", "destinazione", "stati")}
        else:
            print(f"  traccia {k + 1:2d} MMSI {mm}: non trasmette quel giorno")
    (out / f"campi_{giorno}.json").write_text(json.dumps(ris, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
