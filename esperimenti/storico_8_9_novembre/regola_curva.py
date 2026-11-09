"""Regole fisiche semplici per la previsione, senza rete: quanto si guadagna sapendo che la
nave sta girando? Stesse finestre di validazione della prova v6 (12.000, seme 0), partenza
al punto 19, 12 passi, tempi veri, solo finestre in navigazione (SOG >= 2 al punto 19 e
mediana >= 2).

  dritta        SOG e COG del punto 19 per il tempo vero
  curva tau     come dritta, ma la rotta continua a cambiare alla velocita' di virata
                misurata fra il punto 18 e il 19 (o fra 17 e 19, "curva2"), che si spegne
                con tempo caratteristico tau (inf = curva costante per sempre)
  media_vel     dritta, ma con la SOG media degli ultimi 3 punti

Esempio: la nave al punto 18 aveva rotta 80 gradi e al 19 ne ha 90, 300 s dopo: vira di 2
gradi al minuto. Con tau 10 minuti la virata totale prevista e' al massimo 20 gradi.
"""

import json
import sys
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
NODO = 1852.0 / 3600.0
FO = ["Latitude", "Longitude", "dN", "dE", "SOG", "COG_sin", "COG_cos", "delta_t"]


def carica():
    st = json.loads((Path.home() / "codici/Illegal_Fishing_Detector/training/checkpoints/300s_v3/normalization_stats.json").read_text())
    d = np.load(QUI / "v6_dati" / "sequences_validation_12000.npz")
    x, m = d["x"], d["mask"]
    raw = x * np.array([st[f]["std"] for f in FO]) + np.array([st[f]["mean"] for f in FO])
    return raw, m


def prevedi(raw, t0, H, omega, tau, sog=None):
    """Posizioni (B, H) sommate dal punto t0. omega in rad/s, tau in s (np.inf = costante)."""
    i = {f: k for k, f in enumerate(FO)}
    v = (raw[:, t0, i["SOG"]] if sog is None else sog) * NODO
    th0 = np.arctan2(raw[:, t0, i["COG_sin"]], raw[:, t0, i["COG_cos"]])
    t = np.cumsum(raw[:, t0 + 1:t0 + H + 1, i["delta_t"]], 1)          # (B, H) secondi dal punto t0
    # integrazione numerica fine (passi di 30 s) per avere la stessa formula per ogni tau
    tmax = t.max()
    s = np.arange(0, tmax + 30, 30.0)
    if np.isinf(tau):
        ang = th0[:, None] + omega[:, None] * s[None]
    else:
        ang = th0[:, None] + omega[:, None] * tau * (1 - np.exp(-s[None] / tau))
    dn = np.cumsum(np.cos(ang) * 30.0, 1) * v[:, None]
    de = np.cumsum(np.sin(ang) * 30.0, 1) * v[:, None]
    k = np.clip((t / 30.0).astype(int), 0, len(s) - 1)
    return np.take_along_axis(dn, k, 1), np.take_along_axis(de, k, 1)


def main(t0=19, H=12):
    raw, m = carica()
    i = {f: k for k, f in enumerate(FO)}
    ok = m[:, t0 - 2:t0 + H + 1].min(1) > 0
    sog = raw[:, :, i["SOG"]]
    ok &= (sog[:, t0] >= 2) & (np.median(sog[:, t0:t0 + H + 1], 1) >= 2)
    r = raw[ok]
    vn = np.cumsum(r[:, t0 + 1:t0 + H + 1, i["dN"]], 1)
    ve = np.cumsum(r[:, t0 + 1:t0 + H + 1, i["dE"]], 1)
    th = np.arctan2(r[:, :, i["COG_sin"]], r[:, :, i["COG_cos"]])

    def vir(a, b):
        d = (th[:, b] - th[:, a] + np.pi) % (2 * np.pi) - np.pi
        dt = r[:, a + 1:b + 1, i["delta_t"]].sum(1)
        return np.clip(d / np.maximum(dt, 1.0), -np.radians(10) / 60, np.radians(10) / 60)   # max 10 gradi/min

    zero = np.zeros(len(r))
    modi = {"dritta": prevedi(r, t0, H, zero, np.inf),
            "media_vel": prevedi(r, t0, H, zero, np.inf, r[:, t0 - 2:t0 + 1, i["SOG"]].mean(1))}
    for nome, om in (("curva", vir(t0 - 1, t0)), ("curva2", vir(t0 - 2, t0))):
        for tau in (300.0, 600.0, 1200.0, np.inf):
            modi[f"{nome}_tau{int(tau / 60) if np.isfinite(tau) else 'inf'}"] = prevedi(r, t0, H, om, tau)
    E = {k: np.hypot(pn - vn, pe - ve) for k, (pn, pe) in modi.items()}
    base = E["dritta"]
    gira = np.abs(np.degrees(vir(t0 - 1, t0))) * 60 >= 1.0              # navi che giravano di >= 1 grado/min
    print(f"{len(r)} finestre in navigazione; {gira.mean():.0%} giravano di almeno 1 grado al minuto al punto 19")
    print(f"{'modo':16s} {'6 passi':>8s} {'12 passi':>9s} {'p90 12':>8s} {'meglio 12':>9s} | solo chi gira: {'6':>6s} {'12':>7s}")
    out = {}
    for k, e in E.items():
        out[k] = {"med6": float(np.median(e[:, 5])), "med12": float(np.median(e[:, 11])),
                  "p90_12": float(np.percentile(e[:, 11], 90)), "meglio12": float(np.mean(e[:, 11] < base[:, 11])),
                  "gira_med6": float(np.median(e[gira, 5])), "gira_med12": float(np.median(e[gira, 11]))}
        o = out[k]
        print(f"{k:16s} {o['med6']:8.0f} {o['med12']:9.0f} {o['p90_12']:8.0f} {100 * o['meglio12']:8.0f}% | "
              f"{o['gira_med6']:13.0f} {o['gira_med12']:7.0f}")
    (QUI / "regola_curva.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
