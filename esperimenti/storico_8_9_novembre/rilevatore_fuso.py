"""Rilevatori nuovi sopra gli stessi punteggi (9 novembre notte, dopo §10.10).

Fase 1 (--calcola): per ogni modello calcola UNA volta, sulle stesse sequenze di
punteggio_orizzonte.py --tutti (stesso seme), il rilevamento di oggi (A_oggi), i sospetti
ELBO e i punteggi a orizzonte, e li salva in rilevatore_dati/<modello>.npz.
Fase 2 (--analizza): prova rilevatori diversi in pochi secondi:
  - orizzonte globale (come §10.10, per controllo: deve dare gli stessi numeri);
  - orizzonte "per zona": il punteggio log(distanza/ventaglio) normalizzato con mediana e
    larghezza della sua casella (posizione della partenza), ristretta verso il globale se la
    casella ha pochi punti; soglia = quantile basso globale del punteggio normalizzato;
  - quote rilevate per fascia di SOG (dove si perdono le virate).

  python rilevatore_fuso.py --calcola --modelli 300s_v9c:best 300s_v5:best
  python rilevatore_fuso.py --analizza --modelli 300s_v9c:best 300s_v5:best
"""
import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import punteggio_orizzonte as po  # noqa: E402

til, inf, ta, tf = po.til, po.inf, po.ta, po.tf
DATI = QUI / "rilevatore_dati"
T, INIZIO, H_MIN = 32, 16, 30


def prepara(seed=0, max_soglie=20000, max_prova=1000, max_normali=2000):
    """Stesse estrazioni di punteggio_orizzonte.main con --cadenza 300 --tutti."""
    til.cfg.seq_len = T
    ta.INIZIO = INIZIO
    ta.inserisci.__defaults__ = (INIZIO,)
    inf.PASSI_RISCALDAMENTO = 3
    cache = po.REPO / "valutazione" / "risultati" / "300s"
    rng = np.random.default_rng(seed)
    fo8, max_dt = til.FEATURE_ORDER, til.MAX_DELTA_T_SECONDS
    files = sorted(str(p.resolve()) for p in (ta.DATASET_BASE / "300s" / "validation").glob("block_*.csv"))
    raw8, mask, blocco = ta.sequenze_grezze(til, files, cache, T, max_dt)
    mask = mask.astype(np.float32)
    gruppi = ta.gruppi_sequenze(til, raw8, mask)
    non_orm = ~gruppi["ormeggiate"]
    cal, prova = (blocco < 4) & non_orm, (blocco >= 4) & non_orm

    def campione(sel, n):
        i = np.flatnonzero(sel)
        return np.sort(rng.choice(i, min(n, len(i)), replace=False))

    i_cal = campione(cal, max_soglie)
    pieni_mov = (mask.min(1) > 0) & gruppi["movimento"] & (raw8[:, INIZIO - 1, fo8.index("SOG")] >= 2.0)
    i_prova = campione(prova & pieni_mov, max_prova)
    i_norm = campione(prova, max_normali)
    i_cal_mov = campione(cal & pieni_mov, max_prova)
    serie = {an: ta.sequenze_con_anomalia(til, raw8[i_prova], an, T, max_dt) for an in ta.ANOMALIE}
    serie_cal = ta.sequenze_con_anomalia(til, raw8[i_cal_mov], "nessuna", T, max_dt)
    return SimpleNamespace(raw8=raw8, mask=mask, gruppi=gruppi, i_cal=i_cal, i_prova=i_prova, i_norm=i_norm,
                           serie=serie, serie_cal=serie_cal, max_dt=max_dt)


def calcola(spec, d, K=8, lotto=256, suff="", minuti=H_MIN):
    ts = time.time()
    fo8 = til.FEATURE_ORDER
    la8, lo8, so8 = fo8.index("Latitude"), fo8.index("Longitude"), fo8.index("SOG")
    cartella, pesi = spec.split(":")
    model, conf, stats = po.carica(cartella, pesi)
    fo = list(conf["feature_order"])
    idx = [fo8.index(x) for x in fo]
    args = SimpleNamespace(campioni=K, batch=lotto)
    raw8, mask, i_cal, i_norm = d.raw8, d.mask, d.i_cal, d.i_norm
    pieni = np.ones((len(d.i_prova), T), np.float32)
    pieni_cal = np.ones((len(d.serie_cal), T), np.float32)
    x = inf.normalize_sequences(raw8[i_cal][..., idx], stats, fo)
    out = inf.punteggi_a_lotti(model, x, mask[i_cal], K, lotto)
    v = mask[i_cal][:, 1:] > 0
    v[:, :inf.PASSI_RISCALDAMENTO] = False
    soglie = inf.calcola_soglie(out["elbo"][v], raw8[i_cal][:, 1:, la8][v], raw8[i_cal][:, 1:, lo8][v])
    t_estr = float(np.quantile(out["elbo"][v], 1e-3))
    S = {an: ta.sospetti(inf, model, conf, stats, d.serie[an], pieni, soglie, fo8, args) for an in ta.ANOMALIE}
    S_norm = ta.sospetti(inf, model, conf, stats, raw8[i_norm], mask[i_norm], soglie, fo8, args)
    S_cal = ta.sospetti(inf, model, conf, stats, d.serie_cal, pieni_cal, soglie, fo8, args)
    eps = min(ta.EPSILON_GRIGLIA)
    for e in sorted(ta.EPSILON_GRIGLIA, reverse=True):
        if ta.contrario_matrice(inf, S_cal[2], e)[:, INIZIO:].any(1).mean() <= 0.01:
            eps = e
            break

    def oggi(Ss):
        S_, s_, C_ = Ss
        with np.errstate(invalid="ignore"):
            return (ta.contrario_matrice(inf, C_, eps) > 0) | (S_ & (s_ < t_estr))
    print(f"  {spec}: oggi pronto (epsilon {eps:g}) in {time.time() - ts:.0f} s", flush=True)
    H = minuti * 60 // 300
    origini = list(range(inf.PASSI_RISCALDAMENTO, T - H))
    pof = lambda r, m: po.punteggi_orizzonte(model, conf, stats, r, m, H, origini, K, lotto, "medoide", "latente")
    tf.random.set_seed(0)
    salva = {"epsilon": eps, "t_estr": t_estr, "H": H}
    salva["P_cal"] = pof(raw8[i_cal], mask[i_cal])
    for an in ta.ANOMALIE:
        salva[f"P_{an}"] = pof(d.serie[an], pieni)
        salva[f"A_{an}"] = oggi(S[an])
        salva[f"S_{an}"], salva[f"s_{an}"] = S[an][0], S[an][1]
        salva[f"lat_{an}"], salva[f"lon_{an}"] = d.serie[an][..., la8], d.serie[an][..., lo8]
        salva[f"sog_{an}"] = d.serie[an][..., so8]
    salva["P_norm"], salva["A_norm"] = pof(raw8[i_norm], mask[i_norm]), oggi(S_norm)
    salva["P_calm"], salva["A_calm"] = pof(d.serie_cal, pieni_cal), oggi(S_cal)
    salva["S_norm"], salva["s_norm"] = S_norm[0], S_norm[1]
    salva["S_calm"], salva["s_calm"] = S_cal[0], S_cal[1]
    for nome, r in (("cal", raw8[i_cal]), ("norm", raw8[i_norm]), ("calm", d.serie_cal)):
        salva[f"lat_{nome}"], salva[f"lon_{nome}"], salva[f"sog_{nome}"] = r[..., la8], r[..., lo8], r[..., so8]
    salva["sog_prova"] = d.serie["nessuna"][..., so8]
    salva["mov"], salva["lente"] = d.gruppi["movimento"][i_norm], d.gruppi["lente"][i_norm]
    DATI.mkdir(exist_ok=True)
    np.savez_compressed(DATI / f"{spec.replace(':', '_')}{suff}.npz", **salva)
    print(f"  {spec}: salvato in {time.time() - ts:.0f} s", flush=True)


# ----------------------------------------------------------------------------
# Fase 2
# ----------------------------------------------------------------------------
def celle(lat, lon, passo):
    return np.floor(lat / passo).astype(np.int64) * 100000 + np.floor(lon / passo).astype(np.int64)


class PerZona:
    """log(distanza/ventaglio) normalizzato per casella della partenza (passo in gradi)."""

    def __init__(self, P, lat, lon, H, passo=0.1, k=50, mezzo=0.5):
        self.H, self.passo, self.k = H, passo, k
        y, c = self._punti(P, lat, lon)
        self.med_g = np.median(y)
        q_hi = np.quantile(y, 0.9)
        self.lar_g = q_hi - self.med_g
        tab = {}
        ordine = np.argsort(c, kind="stable")
        cs, ys = c[ordine], y[ordine]
        tagli = np.flatnonzero(np.diff(cs)) + 1
        for blocco_c, blocco_y in zip(np.split(cs, tagli), np.split(ys, tagli)):
            n = len(blocco_y)
            med = np.median(blocco_y)
            lar = np.quantile(blocco_y, 0.9) - med if n >= 10 else self.lar_g
            w = n / (n + k)
            tab[int(blocco_c[0])] = (w * med + (1 - w) * self.med_g, w * lar + (1 - w) * self.lar_g)
        self.tab = tab

    def _punti(self, P, lat, lon):
        ok = np.isfinite(P)
        r_, c_ = np.nonzero(ok)
        y = np.log(np.maximum(-P[ok], 1e-6))
        c = celle(lat[r_, c_ - self.H], lon[r_, c_ - self.H], self.passo)
        return y, c

    def normalizza(self, P, lat, lon):
        """-> stesso formato di P (piu' basso = piu' strano), NaN dove P e' NaN."""
        out = np.full(P.shape, np.nan)
        ok = np.isfinite(P)
        r_, c_ = np.nonzero(ok)
        y = np.log(np.maximum(-P[ok], 1e-6))
        c = celle(lat[r_, c_ - self.H], lon[r_, c_ - self.H], self.passo)
        med = np.array([self.tab.get(int(ci), (self.med_g, self.lar_g))[0] for ci in c])
        lar = np.array([self.tab.get(int(ci), (self.med_g, self.lar_g))[1] for ci in c])
        out[r_, c_] = -(y - med) / np.maximum(lar, 1e-3)
        return out


def analizza(spec, z, passi=(0.2, 0.3, 0.5, 1.0), kk=(50, 200, 1000)):
    an_ = [x for x in ta.ANOMALIE if x != "nessuna"]
    H = int(z["H"])
    mov, lente = z["mov"], z["lente"]
    quota = lambda A: float(A[:, INIZIO:].any(1).mean())
    quota_tutta = lambda A: float(A.any(1).mean())

    def sotto(Pm, t):
        with np.errstate(invalid="ignore"):
            return np.isfinite(Pm) & (Pm < t)

    def riga(nome, Q, P_cal_val, qs=(3e-3, 1e-3, 5e-4, 3e-4)):
        """Q: dict nome -> punteggi (stesso formato di P); soglia = quantile q di P_cal_val."""
        for q in qs:
            t = np.quantile(P_cal_val, q)
            A = {an: sotto(Q[an], t) | z[f"A_{an}"] for an in ta.ANOMALIE}
            An = sotto(Q["norm"], t) | z["A_norm"]
            Ac = sotto(Q["calm"], t) | z["A_calm"]
            print(f"  {nome:28s} q={q:<7g}" + " ".join(f"{quota(A[x]):9.1%}" for x in an_)
                  + f" {quota(Ac):9.1%} {quota_tutta(An[mov]):9.1%} {quota_tutta(An[lente]):7.1%}")

    print(f"\n==== {spec}: oggi + orizzonte 30 min, varianti (falsi: calibrazione in movimento, normali in movimento, lente)")
    print(f"  {'':38s}" + " ".join(f"{x[:9]:>9s}" for x in an_) + f" {'f.cal':>9s} {'f.mov':>9s} {'f.lente':>7s}")
    A0 = {an: z[f"A_{an}"] for an in ta.ANOMALIE}
    print(f"  {'oggi':38s}" + " ".join(f"{quota(A0[x]):9.1%}" for x in an_)
          + f" {quota(z['A_calm']):9.1%} {quota_tutta(z['A_norm'][mov]):9.1%} {quota_tutta(z['A_norm'][lente]):7.1%}")
    Pg = {an: z[f"P_{an}"] for an in ta.ANOMALIE}
    Pg["norm"], Pg["calm"] = z["P_norm"], z["P_calm"]
    ok = np.isfinite(z["P_cal"])
    riga("orizzonte globale", Pg, z["P_cal"][ok])
    for passo in passi:
        for k in kk:
            pz = PerZona(z["P_cal"], z["lat_cal"], z["lon_cal"], H, passo=passo, k=k)
            Q = {an: pz.normalizza(z[f"P_{an}"], z[f"lat_{an}"], z[f"lon_{an}"]) for an in ta.ANOMALIE}
            Q["norm"] = pz.normalizza(z["P_norm"], z["lat_norm"], z["lon_norm"])
            Q["calm"] = pz.normalizza(z["P_calm"], z["lat_calm"], z["lon_calm"])
            Qc = pz.normalizza(z["P_cal"], z["lat_cal"], z["lon_cal"])
            riga(f"per zona {passo} gradi k={k}", Q, Qc[np.isfinite(Qc)], qs=(1e-3, 7e-4, 5e-4))
    if "S_norm" in z.files:
        for passo in (0.2, 0.5):
            contrario_misto(z, H, quota, quota_tutta, an_, passo=passo, k=200)
    # dove si perdono le virate: quota rilevata per fascia di SOG (oggi + orizzonte globale q 1e-3)
    t = np.quantile(z["P_cal"][ok], 1e-3)
    sog = z["sog_prova"][:, INIZIO - 1]
    print("  per fascia di SOG prima dell'anomalia (oggi + orizzonte globale q=0.001):")
    for a_, b_ in ((2, 4), (4, 7), (7, 10), (10, 15), (15, 99)):
        g = (sog >= a_) & (sog < b_)
        if g.sum() == 0:
            continue
        r = " ".join(f"{quota((sotto(z[f'P_{x}'], t) | z[f'A_{x}'])[g]):9.1%}" for x in an_)
        print(f"    SOG {a_:>2}-{b_:<2} n={g.sum():4d} {r}")


def contrario_misto(z, H, quota, quota_tutta, an_, passo=0.1, k=50):
    """A contrario su sospetti ELBO + sospetti a orizzonte (per zona, sotto il quantile qs della
    calibrazione). p dell'a contrario = quota di sospetti sulla calibrazione; epsilon scelto con
    <= 1% di falsi allarmi sulle sequenze di calibrazione in movimento (come oggi). Piu' il punto
    estremo ELBO di oggi."""
    soglia_fermo = getattr(inf, "SOG_FERMO_CONTRARIO", 1.0)
    pz = PerZona(z["P_cal"], z["lat_cal"], z["lon_cal"], H, passo=passo, k=k)
    Qc = pz.normalizza(z["P_cal"], z["lat_cal"], z["lon_cal"])
    mov, lente = z["mov"], z["lente"]
    t_estr = float(z["t_estr"])
    nomi = list(ta.ANOMALIE) + ["norm", "calm"]

    def fermi(sog):
        prima = np.concatenate([sog[:, :1], sog[:, :-1]], 1)
        return (sog < soglia_fermo) & (prima < soglia_fermo)

    sog = {n: z[f"sog_{n}"] if f"sog_{n}" in z.files else z["sog_prova"] for n in ta.ANOMALIE}
    sog["norm"], sog["calm"] = z["sog_norm"], z["sog_calm"]
    Q = {n: pz.normalizza(z[f"P_{n}"], z[f"lat_{n}"], z[f"lon_{n}"]) for n in nomi}
    for qs in (0.1, 0.05, 0.02):
        t_or = np.quantile(Qc[np.isfinite(Qc)], qs)
        Sm, E = {}, {}
        for n in nomi:
            with np.errstate(invalid="ignore"):
                So = np.isfinite(Q[n]) & (Q[n] < t_or)
                Se = z[f"S_{n}"]
                E[n] = Se & (z[f"s_{n}"] < t_estr)
            Sm[n] = (Se | So) & ~fermi(sog[n])
        # p = quota di sospetti misti nei punti di calibrazione in movimento (dopo il riscaldamento)
        p = float(Sm["calm"][:, inf.PASSI_RISCALDAMENTO + 1:].mean())
        eps = min(ta.EPSILON_GRIGLIA)
        for e in sorted(ta.EPSILON_GRIGLIA + [1e-12, 1e-15], reverse=True):
            if ta.contrario_matrice(inf, Sm["calm"], e, p)[:, INIZIO:].any(1).mean() <= 0.01:
                eps = e
                break
        A = {n: (ta.contrario_matrice(inf, Sm[n], eps, p) > 0) | E[n] for n in nomi}
        print(f"  {'a c. misto ' + str(passo) + ' qs=' + str(qs) + ' p=' + format(p, '.3f') + ' eps=' + format(eps, 'g'):38s}"
              + " ".join(f"{quota(A[x]):9.1%}" for x in an_)
              + f" {quota(A['calm']):9.1%} {quota_tutta(A['norm'][mov]):9.1%} {quota_tutta(A['norm'][lente]):7.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calcola", action="store_true")
    ap.add_argument("--analizza", action="store_true")
    ap.add_argument("--modelli", nargs="+", required=True)
    ap.add_argument("--seme", type=int, default=0)
    ap.add_argument("--minuti", type=int, default=H_MIN)
    a = ap.parse_args()
    suff = ("" if a.seme == 0 else f"_seme{a.seme}") + ("" if a.minuti == H_MIN else f"_m{a.minuti}")
    if a.calcola:
        t0 = time.time()
        d = prepara(seed=a.seme)
        print(f"[DATI] soglie {len(d.i_cal)}, prova {len(d.i_prova)}, normali {len(d.i_norm)}, "
              f"calibrazione {len(d.serie_cal)}; {time.time() - t0:.0f} s", flush=True)
        for spec in a.modelli:
            calcola(spec, d, suff=suff, minuti=a.minuti)
    if a.analizza:
        for spec in a.modelli:
            z = np.load(DATI / f"{spec.replace(':', '_')}{suff}.npz")
            analizza(spec + suff, z)


if __name__ == "__main__":
    main()
