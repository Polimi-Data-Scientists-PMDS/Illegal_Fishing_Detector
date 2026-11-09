"""MMSI e ora esatta di ogni punto delle sequenze della v3 (le stesse usate da v4–v9c).

`sequences.npz` e `sequences_validation.npz` hanno solo le feature normalizzate e la maschera:
l'MMSI si perde. Per attaccare le colonne AIS in piu' (colonne_extra.py) serve sapere di che
nave e di che ora e' ogni punto. Questo script rifa' le sequenze con la funzione del training
(build_sequences_from_csvs, stessi parametri della v3) e intanto registra MMSI e ore; poi
controlla che le sequenze rifatte siano identiche a quelle salvate, cosi' l'ordine e' lo stesso.

  python esperimenti/sequenze_mmsi.py

Uscita: dataset_dnmk/dataset_pulito/300s_extra/sequenze_mmsi_{training,validation}.npz
  mmsi (N,)      MMSI della sequenza
  ts   (N, 32)   ora del punto in secondi dal 1970 (UTC come i file), -1 nei punti di riempimento
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
import train_in_locale as til  # noqa: E402

V3 = REPO / "training" / "checkpoints" / "300s_v3"
OUT = REPO / "dataset_dnmk" / "dataset_pulito" / "300s_extra"

registro = []
_originale = til.window_to_raw_sequence


def _con_registro(df, seq_len, feature_order, max_delta_t_seconds=None, drop_moored=True, v_max_kn=None):
    x, mask, esito = _originale(df, seq_len, feature_order, max_delta_t_seconds, drop_moored, v_max_kn)
    if esito == "ok":
        d = til.build_features_for_chunk(df)
        togli = til.maschera_punti_impossibili(d, v_max_kn)
        if togli.any():
            d = d.loc[~togli]
        ts = d["Timestamp"].iloc[:seq_len].to_numpy().astype("datetime64[s]").astype(np.int64)
        assert len(ts) == int(mask.sum()), (len(ts), mask.sum())
        t = np.full(seq_len, -1, np.int64)
        t[:len(ts)] = ts
        registro.append((int(df["MMSI"].iloc[0]), t))
    return x, mask, esito


til.window_to_raw_sequence = _con_registro


def main():
    conf = json.loads((V3 / "config.json").read_text())
    stats = json.loads((V3 / "normalization_stats.json").read_text())
    fo = conf["feature_order"]
    OUT.mkdir(parents=True, exist_ok=True)
    for nome, cartella, rif in (("training", til.CSV_INPUT_DIR, V3 / "sequences.npz"),
                                ("validation", til.CSV_VALID_DIR, V3 / "sequences_validation.npz")):
        t0 = time.time()
        registro.clear()
        x_raw, mask, conti = til.build_sequences_from_csvs(
            cartella, seq_len=conf["seq_len"], feature_order=fo,
            max_delta_t_seconds=conf["max_delta_t_seconds"], chunksize=til.cfg.chunksize,
            drop_moored=True, v_max_kn=conf["v_max_implicita_nodi"])
        x = til.normalize_sequences(x_raw, stats, fo)
        r = np.load(rif)
        assert x.shape == r["x"].shape, (x.shape, r["x"].shape)
        assert np.array_equal(mask, r["mask"]), "maschere diverse"
        diff = float(np.abs(x - r["x"]).max())
        assert diff < 1e-5, f"sequenze diverse (differenza massima {diff})"
        mmsi = np.array([a for a, _ in registro], np.int64)
        ts = np.stack([b for _, b in registro])
        assert len(mmsi) == len(x)
        np.savez_compressed(OUT / f"sequenze_mmsi_{nome}.npz", mmsi=mmsi, ts=ts)
        print(f"\n{nome}: {len(x):,} sequenze identiche a {rif.name} (differenza massima {diff:.1e}), "
              f"{len(np.unique(mmsi)):,} navi; {time.time() - t0:.0f} s", flush=True)


def test():
    """Le sequenze del test delle anomalie (valutazione/verifica_inferenza.sequenze_grezze: blocchi di
    validazione uno per uno, finestre ormeggiate tenute, non normalizzate), con lo stesso controllo
    sulla cache del test. Uscita: sequenze_mmsi_test.npz (mmsi, ts, blocco)."""
    import hashlib
    import os
    import tempfile
    sys.path.insert(0, str(REPO / "valutazione"))
    cache_dir = REPO / "valutazione" / "risultati" / "300s"
    files = sorted(str(p.resolve()) for p in (REPO / "dataset_dnmk" / "dataset_pulito" / "300s" / "validation")
                   .glob("block_*.csv"))
    T, max_dt = 32, til.MAX_DELTA_T_SECONDS
    mm, tt, bb = [], [], []
    for b, f in enumerate(files):
        t0 = time.time()
        registro.clear()
        with tempfile.TemporaryDirectory() as tmp:
            os.symlink(f, os.path.join(tmp, os.path.basename(f)))
            x, m, _ = til.build_sequences_from_csvs(tmp, seq_len=T, feature_order=til.FEATURE_ORDER,
                                                    max_delta_t_seconds=max_dt, drop_moored=False,
                                                    v_max_kn=til.V_MAX_IMPLICITA_NODI)
        firma = hashlib.sha1(json.dumps([os.path.basename(f), os.path.getsize(f), T, max_dt,
                                         til.FEATURE_ORDER, til.V_MAX_IMPLICITA_NODI]).encode()).hexdigest()[:8]
        c = np.load(cache_dir / f"sequenze_{Path(f).stem}_{firma}.npz")
        assert c["x"].shape == x.shape and np.array_equal(c["mask"], m), f"{f}: diverse dalla cache"
        diff = float(np.abs(c["x"] - x).max())
        assert diff < 1e-3, f"{f}: differenza {diff}"
        mm.append(np.array([a for a, _ in registro], np.int64))
        tt.append(np.stack([t for _, t in registro]))
        bb.append(np.full(len(x), b, np.int16))
        print(f"\ntest, {Path(f).name}: {len(x):,} sequenze identiche alla cache ({diff:.1e}); {time.time() - t0:.0f} s",
              flush=True)
    np.savez_compressed(OUT / "sequenze_mmsi_test.npz", mmsi=np.concatenate(mm), ts=np.concatenate(tt),
                        blocco=np.concatenate(bb))


if __name__ == "__main__":
    if "--test" in sys.argv:
        test()
    else:
        main()
