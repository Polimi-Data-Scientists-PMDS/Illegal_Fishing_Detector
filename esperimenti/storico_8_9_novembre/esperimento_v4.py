"""Training v4 "base dritta": stesso training della v3 (stesse sequenze .npz, stesse statistiche,
stessi iperparametri e seme), con una sola differenza: il generativo parte dalla regola
"va dritta" (VRNNCell.media_base) e la rete impara la correzione.

  python esperimento_v4.py --prova 1500     # A/B veloce: 1500 passi con e senza base, niente salvato
  python esperimento_v4.py                  # training completo in training/checkpoints/300s_v4
                                            # (riprende da last_epoch.json se c'e')
  python esperimento_v4.py --base dritta_tempo --tag v5 --cartella 300s_v5   # v5: tempo vero del ping
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
import train_in_locale as til  # noqa: E402

tf = til.tf
CK = REPO / "training" / "checkpoints"
V3 = CK / "300s_v3"


def configurazione(base, tag="v4"):
    stats = json.loads((V3 / "normalization_stats.json").read_text())
    til.cfg.base_generativa = base
    conf = json.loads(json.dumps(til.model_config_dict(til.cfg, stats, til.FEATURE_ORDER)))
    c3 = json.loads((V3 / "config.json").read_text())
    if base:
        conf["model_tag"] = tag
    diverse = sorted(k for k in set(conf) | set(c3) if conf.get(k) != c3.get(k))
    ammesse = {"model_tag", "base_generativa", "base_stats"}
    if not set(diverse) <= ammesse:
        raise SystemExit(f"config diversa dalla v3 anche in {set(diverse) - ammesse}")
    return conf, stats, diverse


def nuovo_trainer(conf):
    model = til.build_model_from_config(conf, random_seed=til.cfg.seed)
    opt = tf.keras.optimizers.Adam(learning_rate=til.cfg.learning_rate)
    loss = til.VRNNLossModule(beta=til.cfg.beta, normalize_by_valid_steps=True)
    return til.VRNNTrainer(model=model, optimizer=opt, loss_module=loss, grad_clip_norm=til.cfg.grad_clip_norm)


def prova(n_passi, basi=(None, "dritta")):
    d = np.load(V3 / "sequences.npz")
    x, m = d["x"], d["mask"]
    dv = np.load(V3 / "sequences_validation.npz")
    rv = np.random.default_rng(1).choice(len(dv["x"]), 5000, replace=False)
    xv, mv = dv["x"][rv], dv["mask"][rv]
    for base in basi:
        conf, _, diverse = configurazione(base)
        tf.random.set_seed(til.cfg.seed)
        trainer = nuovo_trainer(conf)
        rng = np.random.default_rng(42)
        t0 = time.time()
        for s in range(1, n_passi + 1):
            i = rng.choice(len(x), til.cfg.batch_size, replace=False)
            met = trainer.train_step(x[i], m[i])
            if s % 250 == 0 or s == 1:
                print(f"  base={base} passo {s:5d} loss {float(met['loss']):9.4f} recon {float(met['recon_loss']):9.4f} "
                      f"kl {float(met['kl_loss']):7.4f}", flush=True)
        v = til.evaluate_npy(trainer, xv, mv, 512)
        print(f"base={base} (diverse dalla v3: {diverse}): {n_passi} passi in {time.time() - t0:.0f} s, "
              f"validazione loss {v['loss']:.4f} recon {v['recon_loss']:.4f} kl {v['kl_loss']:.4f}\n", flush=True)


def completo(cartella, base="dritta", tag="v4"):
    out = CK / cartella
    wdir = out / "weights"
    out.mkdir(exist_ok=True)
    conf, stats, diverse = configurazione(base, tag)
    print(f"config {tag} (base {base}) = config v3 salvo {diverse}")
    (out / "config.json").write_text(json.dumps(conf, indent=2))
    shutil.copy2(V3 / "normalization_stats.json", out / "normalization_stats.json")
    (out / "dati_usati.json").write_text(json.dumps({
        "nota": "stesse sequenze della v3 (non copiate per non occupare disco)",
        "training": str(V3 / "sequences.npz"), "validazione": str(V3 / "sequences_validation.npz")}, indent=2))
    info, start = None, 1
    if (out / "last_epoch.json").exists():
        info = json.loads((out / "last_epoch.json").read_text())
        start = info["last_epoch"] + 1
        print(f"[RESUME] riprendo dall'epoca {start}")
    trainer = nuovo_trainer(conf)
    if start > 1:
        trainer.model.load_weights(str(wdir / f"weights_epoch{start - 1:03d}.weights.h5"))
    t0 = time.time()
    state = til.train_from_npy(
        npy_path=str(V3 / "sequences.npz"), trainer=trainer, epochs=til.cfg.epochs,
        batch_size=til.cfg.batch_size, print_every=1000, checkpoint_dir=str(out), weights_dir=str(wdir),
        start_epoch=start, log_path=str(out / "training_log.csv"),
        valid_npy_path=str(V3 / "sequences_validation.npz"), val_batch_size=til.cfg.val_batch_size,
        early_stop_patience=til.cfg.early_stop_patience, lr_patience=til.cfg.lr_patience,
        lr_min=til.cfg.lr_min, resume_state=info)
    print(f"\nTraining {tag} finito in {(time.time() - t0) / 60:.1f} min; migliore epoca {state['best_epoch']} "
          f"(loss {state['best_val_loss']})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prova", type=int, default=0)
    ap.add_argument("--cartella", default="300s_v4")
    ap.add_argument("--base", default="dritta", help='"dritta" (v4) o "dritta_tempo" (v5)')
    ap.add_argument("--tag", default="v4")
    a = ap.parse_args()
    if a.prova:
        prova(a.prova, (None, "dritta", "dritta_tempo") if a.base == "dritta_tempo" else (None, "dritta"))
    else:
        completo(a.cartella, a.base, a.tag)
