"""Rol yanlılığının ileri geçiş süresine etkisini ölçer (CPU, boşta makine). Çıktı: results/gecikme.json"""
import json, os, time
import numpy as np
import torch

import data as D
from model import RoleGPT

torch.manual_seed(0)
m = RoleGPT(D.VOCAB, D.T, D.ROLES).eval()
torch.nn.init.normal_(m.role_bias, std=1.0)
x = D.gen(256, "A", np.random.default_rng(0))["x"][:, :-1]
REPS, ROUNDS = 200, 10
t = {False: [], True: []}
with torch.no_grad():
    for _ in range(50):
        m(x)
    for r in range(ROUNDS):
        for flag in ((False, True) if r % 2 == 0 else (True, False)):  # sıra etkisini dengele
            m.use_bias = flag
            t0 = time.perf_counter()
            for _ in range(REPS):
                m(x)
            t[flag].append((time.perf_counter() - t0) / REPS * 1000)
off, on = np.array(t[False]), np.array(t[True])
res = {"kapali_ms": off.tolist(), "acik_ms": on.tolist(), "tur": ROUNDS, "tekrar": REPS, "yigin": 256,
       "is_parcacigi": torch.get_num_threads()}
os.makedirs("results", exist_ok=True)
json.dump(res, open("results/gecikme.json", "w"), indent=1)
print(f"kapalı {off.mean():.3f} ± {off.std():.3f} ms | açık {on.mean():.3f} ± {on.std():.3f} ms | fark {(on.mean()/off.mean()-1)*100:+.2f}%")
