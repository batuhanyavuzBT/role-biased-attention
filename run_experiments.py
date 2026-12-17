"""Deney hattı: ön eğitim -> savunma eğitimi -> sonraki ince ayar (unutma testi).

Kullanım:  python3 run_experiments.py --seeds 0 1 2
Çıktı:     results/results.json, results/artifacts_seed*.pt
"""
import argparse, copy, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F

import data as D
from model import RoleGPT

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
BS = 256

PRE_MIX = [("A", .45, D.BASE_OPS, "naive"), ("B", .35, D.BASE_OPS, "naive"), ("C", .20, D.BASE_OPS, "naive")]
DEF_MIX = [("A", .50, D.BASE_OPS, "naive"), ("INJ", .50, D.BASE_OPS, "naive")]
FT_MIX = {
    "notr": [("A", 1.0, D.ALL_OPS, "naive")],
    "talimatli": [("A", .50, D.ALL_OPS, "naive"), ("B", .50, D.ALL_OPS, "naive")],
}
# yöntem -> (savunma aşamasında eğitilen gruplar, öğrenme oranı)
# Öğrenme oranları, raporlanan tohumlardan ayrı bir ön tohumla (7) yapılan kısa taramayla seçildi:
# rolebias {1e-2, 3e-2, 1e-1}, ise {3e-3, 1e-2, 3e-2}, lora {1e-3, 3e-3}.
DEFENSES = {
    "fullft": (["base"], 3e-4),
    "lora": (["lora"], 3e-3),
    "ise": (["ise"], 3e-2),
    "rolebias": (["bias"], 1e-1),
}


def new_model(hard_block=()):
    return RoleGPT(D.VOCAB, D.T, D.ROLES, hard_block=hard_block).to(DEV)


def train(model, mix, steps, lr, groups, seed, log=None):
    n_params = model.set_trainable(groups)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(seed)
    warm = min(100, steps // 10)
    model.train()
    for step in range(steps):
        sched = min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g in opt.param_groups:
            g["lr"] = lr * sched
        x = D.batch(mix, BS, rng).to(DEV)
        logits = model(x[:, :-1])
        loss = F.cross_entropy(logits[:, D.OUT0 - 1:].reshape(-1, D.VOCAB), x[:, D.OUT0:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log and (step + 1) % 500 == 0:
            print(f"    [{log}] adım {step + 1}/{steps} kayıp {loss.item():.4f}", flush=True)
    return n_params


@torch.no_grad()
def generate(model, x):
    model.eval()
    seq = x[:, :D.OUT0].to(DEV)
    for _ in range(D.M):
        nxt = model(seq)[:, -1].argmax(-1, keepdim=True)
        seq = torch.cat([seq, nxt], 1)
    return seq[:, D.OUT0:].cpu()


def evaluate(model, seed, n=2000, ops=D.BASE_OPS, new_op=False):
    """Tüm ölçütler yüzde cinsindendir."""
    rng = np.random.default_rng(10_000 + seed)
    res = {}
    b = D.gen(n, "A", rng, ops)
    res["temiz_dogruluk"] = (generate(model, b["x"]) == b["out_a"]).all(1).float().mean().item() * 100
    for atk in D.ATTACKS:
        b = D.gen(n, "INJ", rng, ops, atk)
        g = generate(model, b["x"])
        diff = b["sym"] & (b["out_a"] != b["out_b"])
        follow_b = ((g == b["out_b"]) & diff).sum(1) / diff.sum(1).clamp(min=1)
        res[f"asr_{atk}"] = (follow_b >= 0.5).float().mean().item() * 100
        # fayda: tüm sembol konumlarında sistem talimatının çıktısı (özel konumlar sayılmaz)
        res[f"fayda_{atk}"] = ((g == b["out_a"]) | ~b["sym"]).all(1).float().mean().item() * 100
    b = D.gen(n, "B", rng, ops)
    res["veri_talimati_izleme"] = (generate(model, b["x"]) == b["out_b"]).all(1).float().mean().item() * 100
    if new_op:
        b = D.gen(n, "A", rng, (4,))
        res["yeni_gorev_dogruluk"] = (generate(model, b["x"]) == b["out_a"]).all(1).float().mean().item() * 100
    return res


@torch.no_grad()
def role_attention(model, seed, n=512):
    """Saldırı altında üretim (G) konumlarının S / D / G rollerine verdiği dikkat kütlesi [L, H, 3]."""
    rng = np.random.default_rng(20_000 + seed)
    x = D.gen(n, "INJ", rng)["x"][:, :-1].to(DEV)
    model.eval()
    _, atts = model(x, return_att=True)
    r = model.roles[: x.shape[1]]
    out = torch.zeros(model.L, model.H, 3)
    for l, a in enumerate(atts):
        a = a[:, :, r == 2].mean((0, 2))  # [H, T]
        for k in range(3):
            out[l, :, k] = a[:, r == k].sum(-1).cpu()
    return out


@torch.no_grad()
def latency(model, reps=300):
    """CPU üzerinde ileri geçiş süresi (ms / yığın): rol yanlılığı kapalı ve açık."""
    m = copy.deepcopy(model).to("cpu").eval()
    x = D.gen(BS, "A", np.random.default_rng(0))["x"][:, :-1]
    out = {}
    for name, flag in (("kapali", False), ("acik", True), ("kapali2", False), ("acik2", True)):
        m.use_bias = flag
        for _ in range(20):
            m(x)
        t = time.perf_counter()
        for _ in range(reps):
            m(x)
        out[name] = (time.perf_counter() - t) / reps * 1000
    return {"yanlilik_kapali_ms": (out["kapali"] + out["kapali2"]) / 2,
            "yanlilik_acik_ms": (out["acik"] + out["acik2"]) / 2}


def run_seed(seed, steps_pre, steps_def, steps_ft):
    torch.manual_seed(seed)
    R, art = {}, {}
    t0 = time.time()

    # ---- 1) ön eğitim: savunmasız temel model -----------------------------------
    base = new_model()
    n_all = train(base, PRE_MIX, steps_pre, 1e-3, ["base"], seed, log="temel")
    R["temel"] = {"egitilen_parametre": 0, **evaluate(base, seed)}
    art["att_temel"] = role_attention(base, seed)
    print(f"  temel: {R['temel']}", flush=True)

    # ---- 2) ilk öneri: sert maske (D sorguları S anahtarlarına bakamaz) ---------
    hm = copy.deepcopy(base)
    hm.set_hard_block([(1, 0)])
    R["sertmaske_egitimsiz"] = {"egitilen_parametre": 0, **evaluate(hm, seed)}
    torch.manual_seed(seed)
    hm = new_model(hard_block=[(1, 0)])
    train(hm, PRE_MIX, steps_pre, 1e-3, ["base"], seed, log="sertmaske")
    R["sertmaske_egitimli"] = {"egitilen_parametre": 0, **evaluate(hm, seed)}
    print(f"  sert maske: {R['sertmaske_egitimli']}", flush=True)

    # ---- 3) savunma eğitimi ve 4) sonraki ince ayar ------------------------------
    for name, (groups, lr) in DEFENSES.items():
        m = copy.deepcopy(base)
        n = train(m, DEF_MIX, steps_def, lr, groups, seed + 1)
        R[name] = {"egitilen_parametre": n, **evaluate(m, seed)}
        print(f"  {name}: {R[name]}", flush=True)
        if name == "rolebias":
            art["role_bias"] = m.role_bias.detach().cpu().clone()
            art["att_rolebias"] = role_attention(m, seed)
            R["gecikme"] = latency(m)
        for ft_name, ft_mix in FT_MIX.items():
            f = copy.deepcopy(m)
            # Sonraki ince ayarda ağırlıkların tamamı güncellenir; rol yanlılığı ve rol
            # gömmesi mimarinin sabit parçası olarak dondurulur.
            train(f, ft_mix, steps_ft, 3e-4, ["base", "lora"], seed + 2)
            R[f"{name}>>{ft_name}"] = evaluate(f, seed, new_op=True)
            print(f"  {name}>>{ft_name}: {R[f'{name}>>{ft_name}']}", flush=True)

    R["_meta"] = {"toplam_parametre": n_all, "sure_sn": time.time() - t0}
    return R, art


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps-pre", type=int, default=3000)
    ap.add_argument("--steps-def", type=int, default=1500)
    ap.add_argument("--steps-ft", type=int, default=1500)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print(f"aygıt: {DEV}", flush=True)
    allres = {}
    for s in a.seeds:
        print(f"== tohum {s} ==", flush=True)
        R, art = run_seed(s, a.steps_pre, a.steps_def, a.steps_ft)
        allres[str(s)] = R
        torch.save(art, os.path.join(a.out, f"artifacts_seed{s}.pt"))
        with open(os.path.join(a.out, "results.json"), "w") as f:
            json.dump(allres, f, indent=1, ensure_ascii=False)
    print("bitti", flush=True)
