"""MMSI e ora esatta di ogni punto delle sequenze della v3 (le stesse usate da v4–v9c).

`sequences.npz` e `sequences_validation.npz` hanno solo le feature normalizzate e la maschera:
l'MMSI si perde. Per attaccare le colonne AIS in piu' (colonne_extra.py) serve sapere di che
nave e di che ora e' ogni punto. Questo script rifa' le sequenze con la funzione del training
(build_sequences_from_csvs, stessi parametri della v3) e intanto registra MMSI e ore; poi
controlla che le sequenze rifatte siano identiche a quelle salvate, cosi' l'ordine e' lo stesso.

  python dataset_dnmk/locale/sequenze_mmsi.py            # training e validazione
  python dataset_dnmk/locale/sequenze_mmsi.py --test     # sequenze del test delle anomalie
  (--uscita CARTELLA per scrivere altrove, per esempio per controllare un risultato)

Uscita: dataset_dnmk/dataset_pulito/300s_extra/sequenze_mmsi_{training,validation}.npz
  mmsi (N,)      MMSI della sequenza
  ts   (N, 32)   ora del punto in secondi dal 1970 (UTC come i file), -1 nei punti di riempimento
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
import dati  # noqa: E402
import train_in_locale as til  # noqa: E402

V3 = REPO / "training" / "checkpoints" / "300s_v3"
OUT = REPO / "dataset_dnmk" / "dataset_pulito" / "300s_extra"

# build_sequences_from_csvs (dati.py) chiama window_to_raw_sequence per ogni finestra: la si sostituisce
# in dati con una versione che, per ogni finestra tenuta, registra MMSI e ore dei punti.
registro = []
_originale = dati.window_to_raw_sequence


def _con_registro(df, seq_len, feature_order, max_delta_t_seconds=None, drop_moored=True, v_max_kn=None):
    x, mask, esito = _originale(df, seq_len, feature_order, max_delta_t_seconds, drop_moored, v_max_kn)
    if esito == "ok":
        d = dati.build_features_for_chunk(df)
        togli = dati.maschera_punti_impossibili(d, v_max_kn)
        if togli.any():
            d = d.loc[~togli]
        ts = d["Timestamp"].iloc[:seq_len].to_numpy().astype("datetime64[s]").astype(np.int64)
        assert len(ts) == int(mask.sum()), (len(ts), mask.sum())
        t = np.full(seq_len, -1, np.int64)
        t[:len(ts)] = ts
        registro.append((int(df["MMSI"].iloc[0]), t))
    return x, mask, esito


dati.window_to_raw_sequence = _con_registro


def main(out=OUT):
    conf = json.loads((V3 / "config.json").read_text())
    stats = json.loads((V3 / "normalization_stats.json").read_text())
    fo = conf["feature_order"]
    out.mkdir(parents=True, exist_ok=True)
    for nome, cartella, rif in (("training", til.CSV_INPUT_DIR, V3 / "sequences.npz"),
                                ("validation", til.CSV_VALID_DIR, V3 / "sequences_validation.npz")):
        t0 = time.time()
        registro.clear()
        x_raw, mask, conti = dati.build_sequences_from_csvs(
            cartella, seq_len=conf["seq_len"], feature_order=fo,
            max_delta_t_seconds=conf["max_delta_t_seconds"], chunksize=til.cfg.chunksize,
            drop_moored=True, v_max_kn=conf["v_max_implicita_nodi"])
        x = dati.normalize_sequences(x_raw, stats, fo)
        r = np.load(rif)
        assert x.shape == r["x"].shape, (x.shape, r["x"].shape)
        assert np.array_equal(mask, r["mask"]), "maschere diverse"
        diff = float(np.abs(x - r["x"]).max())
        assert diff < 1e-5, f"sequenze diverse (differenza massima {diff})"
        mmsi = np.array([a for a, _ in registro], np.int64)
        ts = np.stack([b for _, b in registro])
        assert len(mmsi) == len(x)
        np.savez_compressed(out / f"sequenze_mmsi_{nome}.npz", mmsi=mmsi, ts=ts)
        print(f"\n{nome}: {len(x):,} sequenze identiche a {rif.name} (differenza massima {diff:.1e}), "
              f"{len(np.unique(mmsi)):,} navi; {time.time() - t0:.0f} s", flush=True)


def test(out=OUT):
    """Le sequenze del test delle anomalie (valutazione/verifica_inferenza.sequenze_grezze: blocchi di
    validazione uno per uno, finestre ormeggiate tenute, non normalizzate), con lo stesso controllo
    sulla cache del test. Uscita: sequenze_mmsi_test.npz (mmsi, ts, blocco)."""
    import hashlib
    import os
    import tempfile
    cache_dir = REPO / "valutazione" / "risultati" / "300s"
    files = sorted(str(p.resolve()) for p in (REPO / "dataset_dnmk" / "dataset_pulito" / "300s" / "validation")
                   .glob("block_*.csv"))
    T, max_dt = 32, dati.MAX_DELTA_T_SECONDS
    mm, tt, bb = [], [], []
    for b, f in enumerate(files):
        t0 = time.time()
        registro.clear()
        with tempfile.TemporaryDirectory() as tmp:
            os.symlink(f, os.path.join(tmp, os.path.basename(f)))
            x, m, _ = dati.build_sequences_from_csvs(tmp, seq_len=T, feature_order=dati.FEATURE_ORDER,
                                                    max_delta_t_seconds=max_dt, drop_moored=False,
                                                    v_max_kn=dati.V_MAX_IMPLICITA_NODI)
        firma = hashlib.sha1(json.dumps([os.path.basename(f), os.path.getsize(f), T, max_dt,
                                         dati.FEATURE_ORDER, dati.V_MAX_IMPLICITA_NODI]).encode()).hexdigest()[:8]
        c = np.load(cache_dir / f"sequenze_{Path(f).stem}_{firma}.npz")
        assert c["x"].shape == x.shape and np.array_equal(c["mask"], m), f"{f}: diverse dalla cache"
        diff = float(np.abs(c["x"] - x).max())
        assert diff < 1e-3, f"{f}: differenza {diff}"
        mm.append(np.array([a for a, _ in registro], np.int64))
        tt.append(np.stack([t for _, t in registro]))
        bb.append(np.full(len(x), b, np.int16))
        print(f"\ntest, {Path(f).name}: {len(x):,} sequenze identiche alla cache ({diff:.1e}); {time.time() - t0:.0f} s",
              flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "sequenze_mmsi_test.npz", mmsi=np.concatenate(mm), ts=np.concatenate(tt),
                        blocco=np.concatenate(bb))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true", help="le sequenze del test delle anomalie invece di training e validazione")
    ap.add_argument("--uscita", type=Path, default=OUT, help="cartella dove scrivere (default 300s_extra)")
    a = ap.parse_args()
    (test if a.test else main)(a.uscita)
