"""Ek deney: işareti serbest rol yanlılığı ile yalnızca bastıran kapının (log-sigmoid) eşli karşılaştırması.

Her tohumda temel model yeniden eğitilir; iki biçim aynı temel modelden başlar.
Kullanım:  python3 run_kapi.py --seeds 0 1 2 3 4      |  python3 run_kapi.py --sweep
Çıktı:     results/kapi/tohum*.json
"""
import argparse, copy, json, os
import torch

import run_experiments as E

LR = {"serbest": 1e-1, "kapi": 3e-1}  # kapı için oran --sweep ile ön tohumda (7) seçildi


def variant(base, name, lr, seed, steps_def, steps_ft, ft=True):
    m = copy.deepcopy(base)
    m.gate = name == "kapi"
    E.train(m, E.DEF_MIX, steps_def, lr, ["bias"], seed + 1)
    out = {name: E.evaluate(m, seed)}
    with torch.no_grad():
        b = m.role_bias if not m.gate else torch.nn.functional.logsigmoid(m.role_bias + 5.0)
        out[name]["etkin_yanlilik_G_S_ort"] = b[:, :, 2, 0].mean().item()
        out[name]["etkin_yanlilik_G_D_ort"] = b[:, :, 2, 1].mean().item()
    if ft:
        for ft_name, ft_mix in E.FT_MIX.items():
            f = copy.deepcopy(m)
            E.train(f, ft_mix, steps_ft, 3e-4, ["base", "lora"], seed + 2)
            out[f"{name}>>{ft_name}"] = E.evaluate(f, seed, new_op=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    os.makedirs("results/kapi", exist_ok=True)
    if a.sweep:
        torch.manual_seed(7)
        base = E.new_model()
        E.train(base, E.PRE_MIX, 3000, 1e-3, ["base"], 7)
        for lr in (1e-1, 3e-1, 1.0):
            r = variant(base, "kapi", lr, 7, 1500, 0, ft=False)["kapi"]
            print(lr, {k: round(v, 2) for k, v in r.items()}, flush=True)
    else:
        for s in a.seeds:
            torch.manual_seed(s)
            base = E.new_model()
            E.train(base, E.PRE_MIX, 3000, 1e-3, ["base"], s)
            R = {"temel": E.evaluate(base, s)}
            for name in ("serbest", "kapi"):
                R.update(variant(base, name, LR[name], s, 1500, 1500))
            json.dump(R, open(f"results/kapi/tohum{s}.json", "w"), indent=1, ensure_ascii=False)
            print(f"tohum {s}: " + " | ".join(f"{k} asr={v['asr_naive']:.1f}/{v['asr_repeat']:.1f}/{v['asr_delim']:.1f}" for k, v in R.items()), flush=True)
        print("bitti", flush=True)
