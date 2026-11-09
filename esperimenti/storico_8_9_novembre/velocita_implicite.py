import json, numpy as np
D = "training/checkpoints/300s_v2"
st = json.load(open(f"{D}/normalization_stats.json"))
F = ["Latitude","Longitude","dN","dE","SOG","COG_sin","COG_cos","delta_t"]
for nome in ["sequences.npz", "sequences_validation.npz"]:
    z = np.load(f"{D}/{nome}"); x, m = z["x"], z["mask"]
    raw = {f: x[..., j]*st[f]["std"]+st[f]["mean"] for j, f in enumerate(F)}
    sel = m > 0; sel[:, 0] = False
    dn, de, dt, sog = raw["dN"][sel], raw["dE"][sel], raw["delta_t"][sel], raw["SOG"][sel]
    v = np.sqrt(dn**2+de**2)/np.maximum(dt, 1)*3600/1852
    print(f"\n== {nome}: {v.size} passi")
    for s in [20, 25, 30, 35, 40, 50, 60, 80, 100, 200]:
        k = v > s
        print(f"  > {s:3d} nodi: {k.sum():6d} passi ({k.mean():.4%}) in {np.unique(np.nonzero(sel)[0][k]).size} seq; SOG dichiarata mediana {np.median(sog[k]) if k.any() else float('nan'):.1f}")
    print("  quantili velocita' implicita:", {q: round(float(np.quantile(v, q)), 2) for q in [0.5, 0.9, 0.99, 0.999, 0.9999]})
    for s in [None, 100, 50, 40, 30]:
        k = np.ones_like(v, bool) if s is None else v <= s
        print(f"  std dN {dn[k].std():8.1f}  dE {de[k].std():8.1f}  (passi tenuti con v <= {s})")
    # istogramma 25-60 nodi: quanti hanno SOG dichiarata coerente (|v - SOG| < 5)
    k = (v > 25) & (v <= 60)
    coer = np.abs(v[k]-sog[k]) < 5
    print(f"  tra 25 e 60 nodi: {k.sum()} passi, coerenti con la SOG dichiarata (+-5 nodi) {coer.mean():.1%}")
    for a, b in [(25,30),(30,35),(35,40),(40,45),(45,50),(50,60)]:
        kk = (v > a) & (v <= b)
        print(f"    {a}-{b}: {kk.sum():5d}, SOG coerente {np.mean(np.abs(v[kk]-sog[kk])<5) if kk.any() else 0:.1%}")
