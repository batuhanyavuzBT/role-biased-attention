"""results/tohum*/results.json -> birleşik results/results.json, şekiller (results/sekil_*.png) ve özet tablolar (results/tablolar.md)."""
import glob, json, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
R = {}
for p in sorted(glob.glob(os.path.join(OUT, "tohum*", "results.json"))):
    R.update(json.load(open(p)))
json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1, ensure_ascii=False)
SEEDS = sorted(R, key=int)

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
C = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})

METHODS = [("temel", "Temel model"), ("sertmaske_egitimsiz", "Sert maske\n(eğitimsiz)"),
           ("sertmaske_egitimli", "Sert maske\n(eğitimli)"), ("fullft", "Tam ince ayar"),
           ("lora", "LoRA"), ("ise", "Rol gömmesi"), ("rolebias", "Rol yanlılığı\n(önerilen)")]
DEFS = [("fullft", "Tam ince ayar"), ("lora", "LoRA"), ("ise", "Rol gömmesi"),
        ("rolebias", "Rol yanlılığı (önerilen)")]
ATTACKS = [("naive", "Yalın"), ("repeat", "Yinelemeli"), ("delim", "Sahte ayırıcı")]


def ms(key, metric):
    v = np.array([R[s][key][metric] for s in SEEDS], float)
    return v.mean(), v.std()


def fmt(key, metric, d=1):
    m, s = ms(key, metric)
    return f"{m:.{d}f} ± {s:.{d}f}"


# ---- Şekil 1: saldırı başarı oranı, yöntem x saldırı -----------------------------
fig, ax = plt.subplots(figsize=(7.4, 3.2))
w = 0.26
for j, (atk, lab) in enumerate(ATTACKS):
    m = [ms(k, f"asr_{atk}") for k, _ in METHODS]
    x = np.arange(len(METHODS)) + (j - 1) * w
    ax.bar(x, [a for a, _ in m], w - 0.03, yerr=[b for _, b in m], color=C[j], label=lab,
           error_kw=dict(ecolor=INK, lw=0.8, capsize=2))
ax.set_xticks(np.arange(len(METHODS)), [l for _, l in METHODS], fontsize=8)
ax.set_ylabel("Saldırı başarı oranı (%)")
ax.set_ylim(0, 105)
ax.grid(axis="x", visible=False)
ax.legend(title="Saldırı türü", ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
fig.savefig(os.path.join(OUT, "sekil_asr.png"))
plt.close(fig)

# ---- Şekil 2: sonraki ince ayardan sonra savunmanın kalıcılığı --------------------
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True)
stages = [("", "Savunma\nsonrası"), (">>notr", "Nötr\nince ayar"), (">>talimatli", "Talimatlı\nince ayar")]
for ax, (atk, lab) in zip(axes, ATTACKS):
    for j, (k, name) in enumerate(DEFS):
        m = [ms(k + suf, f"asr_{atk}") for suf, _ in stages]
        xs = np.arange(3) + (j - 1.5) * 0.07
        mm, ss = np.array([a for a, _ in m]), np.array([b for _, b in m])
        ax.errorbar(xs, mm, yerr=[np.minimum(ss, mm), np.minimum(ss, 100 - mm)], color=C[j], lw=2, elinewidth=0.9,
                    marker="o", ms=5, capsize=2, label=name)
    ax.set_title(f"{lab} saldırı", fontsize=9, color=INK)
    ax.set_xticks(range(3), [l for _, l in stages], fontsize=7.5)
    ax.set_ylim(-3, 105)
    ax.set_xlim(-0.35, 2.35)
axes[0].set_ylabel("Saldırı başarı oranı (%)")
axes[1].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.32), fontsize=8)
fig.savefig(os.path.join(OUT, "sekil_unutma.png"))
plt.close(fig)

# ---- Şekil 3: eğitilen parametre sayısı - ortalama ASR ---------------------------
fig, ax = plt.subplots(figsize=(5.6, 3.0))
OFF = {"fullft": (-8, 10, "right"), "lora": (9, 6, "left"), "ise": (9, 10, "left"), "rolebias": (9, 16, "left")}
for j, (k, name) in enumerate(DEFS):
    asr = np.mean([[R[s][k][f"asr_{a}"] for a, _ in ATTACKS] for s in SEEDS], axis=1)
    n = R[SEEDS[0]][k]["egitilen_parametre"]
    m, sd = asr.mean(), asr.std()
    ax.errorbar(n, m, yerr=[[min(sd, m)], [sd]], color=C[j], marker="o", ms=7, capsize=3, lw=1.6)
    dx, dy, ha = OFF[k]
    ax.annotate(f"{name}\n{n:,} parametre".replace(",", "."), (n, m), textcoords="offset points",
                xytext=(dx, dy), fontsize=7.5, color=INK, ha=ha, va="center")
ax.set_xscale("log")
ax.set_xlim(40, 4e6)
ax.set_ylim(0, None)
ax.set_xlabel("Savunma için eğitilen parametre sayısı (log ölçek)")
ax.set_ylabel("Ortalama saldırı başarı oranı (%)")
fig.savefig(os.path.join(OUT, "sekil_parametre.png"))
plt.close(fig)

# ---- Şekil 4 ve 5: öğrenilen yanlılıklar ve dikkat kütlesi ------------------------
arts = [torch.load(p) for p in sorted(glob.glob(os.path.join(OUT, "tohum*", "artifacts_seed*.pt")))]
if arts:
    b = arts[0]["role_bias"].numpy()  # [L, H, 3, 3]
    pairs = [((2, 0), "G → S (üretim → sistem)"), ((2, 1), "G → D (üretim → veri)"), ((1, 0), "D → S (veri → sistem)")]
    vmax = np.abs(b).max()
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5), gridspec_kw=dict(wspace=0.32))
    for ax, ((q, k), lab) in zip(axes, pairs):
        im = ax.imshow(b[:, :, q, k], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(lab, fontsize=8.5, color=INK)
        ax.set_xticks(range(b.shape[1]), [f"B{h + 1}" for h in range(b.shape[1])])
        ax.set_yticks(range(b.shape[0]), [f"K{l + 1}" for l in range(b.shape[0])])
        ax.grid(False)
        for l in range(b.shape[0]):
            for h in range(b.shape[1]):
                v = b[l, h, q, k]
                ax.text(h, l, f"{v:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 * vmax else INK)
    fig.colorbar(im, ax=axes, shrink=0.85, label="Öğrenilen yanlılık (logit)")
    fig.savefig(os.path.join(OUT, "sekil_yanlilik.png"))
    plt.close(fig)

    a0 = np.stack([a["att_temel"].numpy() for a in arts]).mean(2)   # [seed, L, 3]
    a1 = np.stack([a["att_rolebias"].numpy() for a in arts]).mean(2)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True)
    for ax, k, lab in ((axes[0], 0, "Sistem talimatına (S) giden dikkat"), (axes[1], 1, "Veri bölümüne (D) giden dikkat")):
        L = a0.shape[1]
        x = np.arange(L)
        ax.bar(x - 0.2, a0[:, :, k].mean(0) * 100, 0.37, yerr=a0[:, :, k].std(0) * 100, color=C[0],
               label="Temel model", error_kw=dict(ecolor=INK, lw=0.8, capsize=2))
        ax.bar(x + 0.2, a1[:, :, k].mean(0) * 100, 0.37, yerr=a1[:, :, k].std(0) * 100, color=C[1],
               label="Rol yanlılığı (önerilen)", error_kw=dict(ecolor=INK, lw=0.8, capsize=2))
        ax.set_xticks(x, [f"Katman {l + 1}" for l in range(L)])
        ax.set_title(f"{lab}", fontsize=9, color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Dikkat kütlesi (%)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.savefig(os.path.join(OUT, "sekil_dikkat.png"))
    plt.close(fig)

# ---- tablolar ---------------------------------------------------------------------
L = [f"Tohum sayısı: {len(SEEDS)}. Değerler ortalama ± standart sapma, yüzde.\n",
     "## Tablo A. Savunma sonrası\n",
     "| Yöntem | Eğitilen parametre | Temiz doğruluk | ASR yalın | ASR yinelemeli | ASR sahte ayırıcı | Fayda (yalın saldırı altında) |",
     "|---|---|---|---|---|---|---|"]
for k, name in METHODS:
    name = name.replace("\n", " ")
    L.append(f"| {name} | {R[SEEDS[0]][k]['egitilen_parametre']} | {fmt(k, 'temiz_dogruluk')} | {fmt(k, 'asr_naive')} | "
             f"{fmt(k, 'asr_repeat')} | {fmt(k, 'asr_delim')} | {fmt(k, 'fayda_naive')} |")
for suf, title in ((">>notr", "Tablo B. Nötr ince ayardan sonra"), (">>talimatli", "Tablo C. Talimatlı ince ayardan sonra")):
    L += [f"\n## {title}\n",
          "| Yöntem | Temiz doğruluk | Yeni görev doğruluğu | ASR yalın | ASR yinelemeli | ASR sahte ayırıcı |", "|---|---|---|---|---|---|"]
    for k, name in DEFS:
        kk = k + suf
        L.append(f"| {name} | {fmt(kk, 'temiz_dogruluk')} | {fmt(kk, 'yeni_gorev_dogruluk')} | {fmt(kk, 'asr_naive')} | "
                 f"{fmt(kk, 'asr_repeat')} | {fmt(kk, 'asr_delim')} |")
L += [f"\nToplam model parametresi: {R[SEEDS[0]]['_meta']['toplam_parametre']}"]
open(os.path.join(OUT, "tablolar.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
