"""Esperimento 30 s: stesso modello e training del 300 s, su un campione di navi a 30 s
(campione_30s.py, circa 1 nave su 6) con finestre di 320 punti (2 h 40 di storia come le 32
del 300 s).

  python esperimento_30s.py --solo-dati                    # sequenze e statistiche (una volta)
  python esperimento_30s.py --base dritta_tempo --tag v5    # training in 30s_campione6_v5
  python esperimento_30s.py --base none --tag v3            # come la v3 (senza base)
Riprende da last_epoch.json se c'e'.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
import train_in_locale as til  # noqa: E402

tf = til.tf
CK = REPO / "training" / "checkpoints"
SEQ_LEN, CADENZA = 320, 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campione", default="30s_campione6")
    ap.add_argument("--base", default="dritta_tempo", help='none, "dritta" o "dritta_tempo"')
    ap.add_argument("--tag", default="v5")
    ap.add_argument("--solo-dati", action="store_true")
    a = ap.parse_args()
    base = None if a.base == "none" else a.base

    csv = REPO / "dataset_dnmk" / "dataset_pulito" / a.campione
    dati = CK / f"{a.campione}_dati"
    dati.mkdir(exist_ok=True)
    til.CADENCE_SEC = CADENZA                      # finisce in config.json
    til.cfg.seq_len = SEQ_LEN
    npz, npz_v, st = dati / "sequences.npz", dati / "sequences_validation.npz", dati / "normalization_stats.json"
    if not (npz.exists() and st.exists()):
        t0 = time.time()
        stats, c = til.prepare_npz(str(csv / "training"), str(npz), None, SEQ_LEN, til.FEATURE_ORDER,
                                   til.MAX_DELTA_T_SECONDS, til.cfg.chunksize, drop_moored=True,
                                   v_max_kn=til.V_MAX_IMPLICITA_NODI)
        st.write_text(json.dumps(stats, indent=2))
        (dati / "dataset_info_training.json").write_text(json.dumps(c, indent=2))
        print(f"[DATI] training in {(time.time() - t0) / 60:.1f} min", flush=True)
    stats = json.loads(st.read_text())
    if not npz_v.exists():
        t0 = time.time()
        _, c = til.prepare_npz(str(csv / "validation"), str(npz_v), stats, SEQ_LEN, til.FEATURE_ORDER,
                               til.MAX_DELTA_T_SECONDS, til.cfg.chunksize, drop_moored=True,
                               v_max_kn=til.V_MAX_IMPLICITA_NODI)
        (dati / "dataset_info_validation.json").write_text(json.dumps(c, indent=2))
        print(f"[DATI] validazione in {(time.time() - t0) / 60:.1f} min", flush=True)
    if a.solo_dati:
        return

    til.cfg.base_generativa = base
    conf = json.loads(json.dumps(til.model_config_dict(til.cfg, stats, til.FEATURE_ORDER)))
    conf["model_tag"] = a.tag
    c3 = json.loads((CK / "300s_v3" / "config.json").read_text())
    diverse = sorted(k for k in set(conf) | set(c3) if conf.get(k) != c3.get(k))
    ammesse = {"model_tag", "base_generativa", "base_stats", "cadence_sec", "seq_len", "generative_sigma_min"}
    if not set(diverse) <= ammesse:
        raise SystemExit(f"config diversa dalla v3 anche in {set(diverse) - ammesse}")
    out = CK / f"{a.campione}_{a.tag}"
    wdir = out / "weights"
    out.mkdir(exist_ok=True)
    print(f"config {a.tag} a {CADENZA} s (base {base}) = config v3 salvo {diverse}", flush=True)
    (out / "config.json").write_text(json.dumps(conf, indent=2))
    shutil.copy2(st, out / "normalization_stats.json")
    (out / "dati_usati.json").write_text(json.dumps({"training": str(npz), "validazione": str(npz_v)}, indent=2))
    info, start = None, 1
    if (out / "last_epoch.json").exists():
        info = json.loads((out / "last_epoch.json").read_text())
        start = info["last_epoch"] + 1
        print(f"[RESUME] riprendo dall'epoca {start}")
    model = til.build_model_from_config(conf, random_seed=til.cfg.seed)
    trainer = til.VRNNTrainer(model=model, optimizer=tf.keras.optimizers.Adam(learning_rate=til.cfg.learning_rate),
                              loss_module=til.VRNNLossModule(beta=til.cfg.beta, normalize_by_valid_steps=True),
                              grad_clip_norm=til.cfg.grad_clip_norm)
    if start > 1:
        model.load_weights(str(wdir / f"weights_epoch{start - 1:03d}.weights.h5"))
    t0 = time.time()
    state = til.train_from_npy(
        npy_path=str(npz), trainer=trainer, epochs=til.cfg.epochs, batch_size=til.cfg.batch_size,
        print_every=200, checkpoint_dir=str(out), weights_dir=str(wdir), start_epoch=start,
        log_path=str(out / "training_log.csv"), valid_npy_path=str(npz_v),
        val_batch_size=64, early_stop_patience=til.cfg.early_stop_patience,
        lr_patience=til.cfg.lr_patience, lr_min=til.cfg.lr_min, resume_state=info)
    print(f"\nTraining {a.tag} a {CADENZA} s finito in {(time.time() - t0) / 60:.1f} min; migliore epoca "
          f"{state['best_epoch']} (loss {state['best_val_loss']})")


if __name__ == "__main__":
    main()
