"""Tez formatındaki proje raporunu üretir:  python3 rapor/tez_olustur.py   (proje klasöründen)

Önce run_experiments.py, run_kapi.py, olc_gecikme.py ve make_figures.py çalıştırılmış olmalıdır;
rapordaki tüm sayılar ve çizelgeler results/ altındaki sonuç dosyalarından okunur.
Kapak bilgileri rapor/bilgiler.json dosyasından gelir.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

RAP = Path(__file__).resolve().parent
ROOT = RAP.parent
RES = ROOT / "results"
sys.path.insert(0, str(RAP))
from tez_motor import LH, Tez, derle  # noqa: E402

B = json.loads((RAP / "bilgiler.json").read_text(encoding="utf-8"))
R = json.loads((RES / "results.json").read_text(encoding="utf-8"))
SEEDS = sorted(R, key=int)
N = len(SEEDS)
K = {Path(p).stem.replace("tohum", ""): json.loads(Path(p).read_text(encoding="utf-8"))
     for p in sorted(glob.glob(str(RES / "kapi" / "tohum*.json")))}
KS = sorted(K, key=int)
GEC = json.loads((RES / "gecikme.json").read_text(encoding="utf-8"))
ATK = ("naive", "repeat", "delim")


def tr(x, nd=1):
    t = f"{x:.{nd}f}"
    if float(t) == 0:
        t = t.lstrip("-")
    return t.replace(".", ",")


def binlik(n):
    return f"{n:,}".replace(",", ".")


def vals(key, metric, src=None):
    src = R if src is None else src
    return np.array([src[s][key][metric] for s in sorted(src, key=int)], float)


def mu(key, metric, src=None):
    return float(vals(key, metric, src).mean())


def ms(key, metric, src=None, nd=1):
    v = vals(key, metric, src)
    return f"{tr(v.mean(), nd)} ± {tr(v.std(), nd)}"


def ort_sbo(key, src=None):
    src = R if src is None else src
    v = np.array([[src[s][key][f"asr_{a}"] for a in ATK] for s in sorted(src, key=int)]).mean(1)
    return v.mean(), v.std()


def ort_sbo_s(key, src=None):
    m, s = ort_sbo(key, src)
    return f"{tr(m)} ± {tr(s)}"


P_ALL = R[SEEDS[0]]["_meta"]["toplam_parametre"]
NP = {k: R[SEEDS[0]][k]["egitilen_parametre"] for k in ("fullft", "lora", "ise", "rolebias")}
METHODS = [("temel", "Temel model (savunmasız)"), ("sertmaske_egitimsiz", "Sert maske, sonradan uygulanan"),
           ("sertmaske_egitimli", "Sert maske, baştan eğitilen"), ("fullft", "Tam ince ayar"), ("lora", "LoRA (rank 4)"),
           ("ise", "Rol gömmesi"), ("rolebias", "Rol yanlılığı (önerilen)")]
DEFS = METHODS[3:]


# ------------------------------------------------------------------ denklemler ve şemalar
def denklem_png(tex: str, name: str) -> Path:
    path = RAP / f"dnk_{name}.png"
    with plt.rc_context({"mathtext.fontset": "stixsans"}):
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(0, 0, f"${tex}$", fontsize=16)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
    return path


def denklem(pdf: Tez, tex: str, name: str):
    path = denklem_png(tex, name)
    pdf.n_eq += 1
    with Image.open(path) as im:
        w, h = im.width / 300 * 25.4, im.height / 300 * 25.4
    if w > pdf.epw - 20:
        h, w = h * (pdf.epw - 20) / w, pdf.epw - 20
    if pdf.will_page_break(h + LH):
        pdf.add_page()
    y = pdf.get_y()
    pdf.image(str(path), x=pdf.l_margin + (pdf.epw - 18 - w) / 2, y=y, w=w)
    pdf.set_xy(pdf.l_margin + pdf.epw - 18, y + h / 2 - LH / 2)
    pdf.cell(18, LH, f"({pdf.chapter}.{pdf.n_eq})", align="R")
    pdf.set_xy(pdf.l_margin, y + h + LH * 0.6)


def sema_roller(path):
    plt.rcParams["font.family"] = "Arial"
    fig, ax = plt.subplots(figsize=(7.6, 3.1)); ax.set_xlim(0, 12.4); ax.set_ylim(0, 5); ax.axis("off")
    roles = ["S", "D", "G"]
    fill = {(1, 0): "#fde3d5", (2, 0): "#d3e5f9", (2, 1): "#d3e5f9"}
    sub = {(1, 0): "ilk öneri", (2, 0): "talimat okunur", (2, 1): "saldırı yolu"}
    for q in range(3):
        for k in range(3):
            x, y = 1.9 + k * 1.9, 3.1 - q * 1.25
            closed = k > q
            ax.add_patch(Rectangle((x, y), 1.85, 1.2, fc=fill.get((q, k), "white"), ec="#191919", lw=0.9,
                                   hatch="////" if closed else None))
            if closed:
                ax.add_patch(Rectangle((x, y), 1.85, 1.2, fc="none", ec="#9c9c9c", lw=0, hatch="////"))
                ax.add_patch(Rectangle((x, y), 1.85, 1.2, fc="none", ec="#191919", lw=0.9))
            ax.text(x + 0.925, y + (0.72 if (q, k) in sub else 0.6), f"{roles[q]} → {roles[k]}", ha="center", va="center",
                    fontsize=9, bbox=dict(fc="white", ec="none", pad=1.2) if closed else None)
            if (q, k) in sub:
                ax.text(x + 0.925, y + 0.32, sub[(q, k)], ha="center", va="center", fontsize=7.5, color="#444444")
    for i, r in enumerate(roles):
        ax.text(2.825 + i * 1.9, 4.45, r, ha="center", fontsize=10)
        ax.text(1.6, 3.7 - i * 1.25, r, ha="center", va="center", fontsize=10)
    ax.text(4.725, 4.82, "Anahtar (bakılan) belirtecin rolü", ha="center", fontsize=9, fontweight="bold")
    ax.text(1.0, 2.45, "Sorgu (bakan)\nbelirtecin rolü", ha="center", va="center", rotation=90, fontsize=9, fontweight="bold")
    leg = [("////", "white", "Nedensel maske ile kapalı"), (None, "#fde3d5", "İlk önerinin kapattığı çift"),
           (None, "#d3e5f9", "Çıktıyı belirleyen çiftler"), (None, "white", "Rol içi dikkat")]
    for i, (h, c, t) in enumerate(leg):
        y = 3.6 - i * 0.62
        ax.add_patch(Rectangle((8.0, y), 0.36, 0.36, fc=c, ec="#191919", lw=0.8, hatch=h))
        ax.text(8.5, y + 0.18, t, va="center", fontsize=8.5)
    fig.savefig(path, dpi=220, bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------ ön sayfalar
def kapak(pdf: Tez):
    """Bölüm rapor şablonundaki kapak düzeni."""
    pdf.add_page()
    pdf.ln(8)
    pdf.set_font("T", "B", 14)
    for line in ["T.C.", B["universite"], B["fakulte"], B["bolum"]]:
        pdf.cell(0, 8.5, line, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(26)
    pdf.set_font("T", "B", 17)
    pdf.multi_cell(0, 9.5, B["baslik"], align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(22)
    pdf.set_font("T", "B", 13)
    pdf.cell(0, 8, B["ders"], align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(24)
    pdf.set_font("T", "", 12)
    for line in [f"Dersi Veren: {B['danisman']}", f"Hazırlayan: {B['ogrenci']}", f"NO: {B['numara']}"]:
        pdf.cell(0, 8, line, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(-48)
    pdf.set_font("T", "B", 12)
    pdf.cell(0, 8, B["tarih"], align="C", new_x="LMARGIN", new_y="NEXT")


def on_sayfalar(pdf: Tez):
    rb_avg, _ = ort_sbo("rolebias")
    pdf.start_front()
    pdf.front_title("ÖZET")
    pdf.p(f"""Büyük dil modelleri, uygulama geliştiricisinin talimatı ile dışarıdan gelen veriyi tek bir belirteç dizisi
    olarak işler ve bu ikisini mimari düzeyde ayırt edemez. İstem enjeksiyonu saldırıları bu ayrımsızlıktan yararlanarak
    veri içine gizlenen talimatların uygulanmasını sağlar. Bu çalışmada, talimat–veri ayrımının dikkat katmanında
    kurulması incelenmiştir. Önce, çalışmanın çıkış noktası olan "veri belirteçlerinden sistem belirteçlerine giden
    dikkatin maskelenmesi" önerisi çözümlenmiş; yalnızca kod çözücüden oluşan bir Transformer'da bu yönün saldırının
    izlediği yol olmadığı kuramsal olarak gösterilmiştir. Ardından her katman ve her dikkat başlığı için, sorgu ve anahtar
    belirteçlerinin rollerine (sistem, veri, üretim) bağlı öğrenilebilir bir toplamsal yanlılık terimi tanımlanmıştır.
    Bu terim, {binlik(P_ALL)} parametreli deney modelinde yalnızca {NP['rolebias']} parametredir.""")
    pdf.p(f"""Yöntem, modelin hangi talimatı izlediğinin çıktıdan kesin olarak okunabildiği sentetik bir görevde; tam ince
    ayar, LoRA ve rol gömmesi yöntemleriyle aynı koşullarda ve {N} rastgele tohumla karşılaştırılmıştır. Savunmasız modelde
    %{tr(mu('temel', 'asr_naive'))} olan saldırı başarı oranı, rol yanlılığıyla eğitimde görülen saldırıda
    %{tr(mu('rolebias', 'asr_naive'))} değerine, eğitimde görülmeyen iki saldırı biçiminde %{tr(mu('rolebias', 'asr_repeat'))}
    ve %{tr(mu('rolebias', 'asr_delim'))} değerlerine inmiştir; temiz doğruluk %{tr(mu('rolebias', 'temiz_dogruluk'))} olarak
    kalmıştır. İlk öneride yer alan sert maske ise saldırıyı engellememiştir (%{tr(mu('sertmaske_egitimli', 'asr_naive'))}).
    Saldırı örneği içermeyen sonraki bir ince ayardan sonra rol yanlılığı üç saldırıdaki ortalama başarı oranını
    %{tr(ort_sbo('rolebias>>notr')[0])} düzeyinde tutarken bu değer tam ince ayarda %{tr(ort_sbo('fullft>>notr')[0])}, LoRA'da
    %{tr(ort_sbo('lora>>notr')[0])}, rol gömmesinde %{tr(ort_sbo('ise>>notr')[0])} olmuştur. Buna karşılık model, veri
    kanalından talimat izlemeyi öğreten verilerle yeniden eğitildiğinde bütün yöntemlerin savunması belirgin biçimde
    zayıflamıştır (%{tr(ort_sbo('fullft>>talimatli')[0])}–%{tr(ort_sbo('lora>>talimatli')[0])}). Sonuçlar, dikkat düzeyindeki rol
    yanlılığının çok az parametreyle etkili bir savunma sağladığını, ancak "ince ayarla unutulamaz" ya da "mutlak" bir
    kısıtlama olmadığını göstermektedir. Deneyler küçük bir model ve sentetik bir görevle sınırlıdır.""")
    pdf.p("**Anahtar Kelimeler:** Büyük dil modelleri, istem enjeksiyonu, Transformer, öz-dikkat, rol duyarlı dikkat, "
          "parametre verimli ince ayar, yapay zekâ güvenliği.", align="L")

    pdf.front_title("ABSTRACT")
    pdf.p(f"""**{B['baslik_en']}**""", align="C")
    pdf.p(f"""Large language models process the developer's instruction and externally supplied data as a single token
    sequence and cannot tell them apart at the architectural level. Prompt injection attacks exploit this by hiding
    instructions inside the data. This study examines whether the instruction–data separation can be enforced in the
    attention layer. We first analyse the proposal this project started from, namely masking the attention from data
    tokens to system tokens, and show that in a decoder-only Transformer this direction is not the path the attack takes.
    We then define a learnable additive bias on the attention logits, indexed by layer, head and the roles (system, data,
    generation) of the query and key tokens. In the {P_ALL:,}-parameter model used here, this term has only
    {NP['rolebias']} parameters.""")
    pdf.p(f"""The method is compared with full fine-tuning, LoRA and role embeddings under identical conditions over {N}
    random seeds, on a synthetic task where the instruction followed by the model can be read off the output exactly.
    The attack success rate of the undefended model ({mu('temel', 'asr_naive'):.1f}%) drops to
    {mu('rolebias', 'asr_naive'):.1f}% on the attack seen during training and to {mu('rolebias', 'asr_repeat'):.1f}% and
    {mu('rolebias', 'asr_delim'):.1f}% on two unseen attack forms, with {mu('rolebias', 'temiz_dogruluk'):.1f}% clean accuracy.
    The hard mask of the original proposal does not stop the attack ({mu('sertmaske_egitimli', 'asr_naive'):.1f}%). After a
    subsequent fine-tuning without attack samples, the role bias keeps the mean attack success rate at
    {ort_sbo('rolebias>>notr')[0]:.1f}%, versus {ort_sbo('fullft>>notr')[0]:.1f}% for full fine-tuning,
    {ort_sbo('lora>>notr')[0]:.1f}% for LoRA and {ort_sbo('ise>>notr')[0]:.1f}% for role embeddings. However, when the model is
    further trained on data that teaches it to follow instructions from the data channel, all defenses degrade
    substantially ({ort_sbo('fullft>>talimatli')[0]:.1f}–{ort_sbo('lora>>talimatli')[0]:.1f}%). The results indicate that an
    attention-level role bias is an effective defense with very few parameters, but it is neither unforgettable nor an
    absolute constraint. The experiments are limited to a small model and a synthetic task.""")
    pdf.p("**Keywords:** Large language models, prompt injection, Transformer, self-attention, role-aware attention, "
          "parameter-efficient fine-tuning, AI security.", align="L")

    pdf.index("İÇİNDEKİLER", pdf.known["toc"], leveled=True, in_toc=False)
    pdf.index("ŞEKİLLER DİZİNİ", pdf.known["fig"])
    pdf.index("ÇİZELGELER DİZİNİ", pdf.known["tab"])

    pdf.front_title("SİMGELER ve KISALTMALAR DİZİNİ")
    kis = [("BDM", "Büyük dil modeli"), ("SBO", "Saldırı başarı oranı (attack success rate, ASR)"),
           ("S, D, G", "Sistem talimatı, veri ve üretim rolleri"), ("OP", "Sentetik görevde işlem (talimat) belirteci"),
           ("INJ", "Saldırı (enjeksiyon) içeren örnek türü"), ("ISE", "Talimat bölümü gömmesi (instructional segment embedding)"),
           ("LoRA", "Düşük ranklı uyarlama (low-rank adaptation)"), ("GCG", "Gradyan tabanlı eniyileme saldırısı"),
           ("AUROC", "Alıcı işletim eğrisinin altındaki alan"), ("L, H, T", "Katman sayısı, katman başına başlık sayısı, dizi uzunluğu"),
           ("d_k", "Dikkat başlığı boyutu"), ("C", "Nedensel maske"), ("B", "Rol yanlılığı matrisi (katman ve başlık başına 3 × 3)"),
           ("r(i)", "i konumundaki belirtecin rolü")]
    for k, v in kis:
        pdf.set_font("T", "B", 12); pdf.cell(32, LH * 1.25, k)
        pdf.set_font("T", "", 12); pdf.cell(0, LH * 1.25, v, new_x="LMARGIN", new_y="NEXT")


# ------------------------------------------------------------------ bölümler
def bolum_giris(pdf: Tez):
    pdf.h1("GİRİŞ")
    pdf.p("""Büyük dil modelleri (BDM) artık yalnızca kullanıcının yazdığı metni değil; e-postaları, web sayfalarını,
    belgeleri ve araç çıktılarını da girdi olarak işlemektedir. Bu içeriklerin tamamı modele tek bir belirteç dizisi olarak
    verilir. Model, dizinin hangi bölümünün uygulama geliştiricisinin talimatı, hangi bölümünün yalnızca işlenecek veri
    olduğunu mimari düzeyde ayırt edemez. İstem enjeksiyonu (prompt injection) saldırıları bu ayrımsızlıktan yararlanır:
    saldırgan, veri bölümüne bir talimat yerleştirir ve model bu talimatı asıl görevin yerine uygular (Greshake vd., 2023).""")
    pdf.h2("Problem Tanımı")
    pdf.p("""Bu sorun bir yazılım hatasından çok, Transformer mimarisinin bir özelliğidir. Öz-dikkat (self-attention)
    mekanizmasında her belirteç, kendinden önceki tüm belirteçlere aynı kurallarla bakar. Talimat ile veriyi birbirinden
    ayıran tek şey, eğitim sırasında öğrenilmiş istatistiksel alışkanlıklardır. Bu nedenle literatürdeki savunmaların büyük
    bölümü modeli ek veriyle yeniden eğitmeye (Chen vd., 2025a; Chen vd., 2025b), girdiyi modele ulaşmadan önce ayrı bir
    bileşenle denetlemeye (Hung vd., 2025; Abdelnabi vd., 2025) ya da istemi özel işaretlerle biçimlendirmeye
    (Hines vd., 2024) dayanır.""")
    pdf.h2("Amaç ve Kapsam")
    pdf.p("""Bu çalışmanın amacı, talimat–veri ayrımını modelin dışında ya da ağırlıklarının tamamında değil, doğrudan
    dikkat katmanında kurmanın ne ölçüde mümkün olduğunu incelemektir. Çalışma, dönem başında sunulan ve "kullanıcı
    belirteçlerinden sistem belirteçlerine giden dikkat yönünün maskelenmesi" olarak özetlenebilecek ilk öneriden yola
    çıkmıştır. Bu önerinin kuramsal çözümlemesi sırasında bir tutarsızlık ortaya çıkmış ve yöntem yeniden
    biçimlendirilmiştir. Rapor bu süreci gizlemeden aktarır: ilk önerinin neden çalışmadığı hem kuramsal olarak gösterilmiş
    hem de deneyle sınanmıştır.""")
    pdf.p("""Deneyler, sıfırdan eğitilen küçük bir Transformer ve bu çalışma için tasarlanan sentetik bir görev üzerinde
    yürütülmüştür. Bu tercih bilinçlidir: sentetik görevde modelin hangi talimatı izlediği çıktıdan kesin olarak
    okunabilir, saldırı başarısı bir yargıç modele ya da anahtar sözcük eşleşmesine bağlı kalmadan ölçülür ve tüm deneyler
    tek bir dizüstü bilgisayarda tekrarlanabilir. Buna karşılık sonuçlar, milyarlarca parametreli gerçek dil modellerine
    doğrudan genellenemez. Literatürdeki sayılarla yapılan karşılaştırmalar bu nedenle nitel düzeydedir.""")
    pdf.h2("Çalışmanın Katkıları")
    pdf.bullets([
        """**Kuramsal çözümleme.** Yalnızca kod çözücüden oluşan bir Transformer'da, sistem talimatı dizinin başında yer
        aldığında veri belirteçlerinin sistem belirteçlerinin temsilini hiçbir biçimde değiştiremediği gösterilmiştir.
        Dolayısıyla "veri → sistem" yönünü kapatan bir maske, saldırının izlediği yolu kapatmaz.""",
        f"""**Rol yanlılıklı dikkat.** Her katman ve her dikkat başlığı için, sorgu ve anahtar belirteçlerinin rollerine
        bağlı öğrenilebilir bir toplamsal yanlılık terimi tanımlanmıştır. Deney modelinde bu terim yalnızca
        {NP['rolebias']} parametredir.""",
        f"""**Kontrollü karşılaştırma.** Yöntem; tam ince ayar, LoRA ve rol gömmesi yöntemleriyle aynı veri, aynı temel
        model ve aynı adım sayısıyla, {N} farklı rastgele tohumda karşılaştırılmıştır.""",
        """**Kalıcılık testi.** Savunmanın, modelin sonradan başka bir görev için ince ayardan geçirilmesi durumunda
        korunup korunmadığı iki ayrı senaryoda ölçülmüştür.""",
        """**En yakın çalışmayla doğrudan kıyas.** İşareti serbest yanlılık, literatürdeki en yakın çalışmada kullanılan
        "yalnızca bastıran kapı" biçimiyle aynı ortamda eşli olarak karşılaştırılmıştır.""",
        """**Doğrulanmış literatür karşılaştırması.** Karşılaştırma çizelgesindeki tüm çalışmalar ve sayısal sonuçlar
        birincil kaynaklardan (arXiv tam metinleri ve yayıncı sayfaları) alınmıştır.""",
    ], numbered=True)
    pdf.h2("Raporun Düzeni")
    pdf.p("""Bölüm 2 literatürü ve bu çalışmanın literatüre göre konumunu, Bölüm 3 kuramsal çözümlemeyi ve önerilen
    yöntemi, Bölüm 4 deneysel kurulumu sunar. Bölüm 5 bulguları, Bölüm 6 bulguların literatürle birlikte tartışmasını ve
    çalışmanın sınırlılıklarını içerir. Bölüm 7 sonuçları ve gelecek çalışmaları özetler. Kaynak kodun adresi ve
    çalıştırma adımları Ekler bölümündedir.""")


LIT = [
    ["Greshake vd.", "AISec, 2023", "Saldırı tanımı", "Dolaylı istem enjeksiyonu tehdit modeli", "Bing Chat, GPT-4 uygulamaları", "Nitel gösterimler; sayısal oran yok"],
    ["Piet vd. (Jatmo)", "ESORICS, 2024", "İnce ayar", "Talimat izlemeyi öğrenmemiş temel modelin tek göreve ince ayarı", "davinci-002; 7 görev", "SBO %87 (GPT-3.5) → %0,5'in altı"],
    ["Suo (Signed-Prompt)", "arXiv, 2024", "İstem + ince ayar", "Yetkili komutların imzalı belirteçlerle değiştirilmesi", "GPT-4, ChatGLM-6B; yazarın kendi test kümesi", "SBO %0; ince ayarlı modelde komut doğruluğu %73–100"],
    ["Hines vd. (Spotlighting)", "CAMLIS, 2024", "İstem", "Ayırıcı, veri işaretleme ve kodlama", "GPT-3.5, GPT-4; 1.000 saldırı belgesi", "SBO %50'nin üstü → %2'nin altı"],
    ["Wallace vd.", "arXiv, 2024", "İnce ayar", "Sistem, kullanıcı ve araç mesajları için öncelik sıralaması", "GPT-3.5 Turbo", "Dayanıklılıkta %63'e kadar artış"],
    ["Chen vd. (StruQ)", "USENIX Security, 2025", "İnce ayar", "Ayrılmış ayırıcı belirteçler ve enjeksiyonlu örneklerle eğitim", "Llama-7B; AlpacaFarm (208 örnek)", "Tamamlama saldırısı SBO %96 → %0; GCG %97 → %58; fayda %67,2 → %67,6"],
    ["Chen vd. (SecAlign)", "ACM CCS, 2025", "İnce ayar", "Tercih eniyilemesi (DPO) ile güvenli yanıtın tercih edilmesi", "Llama3-8B-Instruct; AlpacaFarm", "GCG SBO %84 → %0; AdvPrompter %97 → %8; fayda %85,4 → %85,9"],
    ["Wu vd. (ISE)", "ICLR, 2025", "Gömme", "Role göre öğrenilmiş bölüm gömmesi", "Llama-2-13B; Alpaca", "Ortalama dayanıklı doğruluk %50,8 → %66,4; saldırı örnekleriyle eğitimde %92,3 → %99,8"],
    ["Yi vd. (BIPIA)", "KDD, 2025", "Kıyaslama + ince ayar", "Özel belirteçlerle beyaz kutu ince ayar", "Vicuna-7B; BIPIA", "SBO 0,124 → 0,005–0,024; savunmasız GPT-4'te 0,310"],
    ["Hung vd. (Attention Tracker)", "NAACL Findings, 2025", "Tespit (dikkat)", "Önemli başlıklarda dikkat kaymasının ölçülmesi", "Qwen2, Phi3, Mistral, Llama3, Gemma2", "AUROC 0,97–1,00; saldırıyı engellemez"],
    ["Abdelnabi vd. (TaskTracker)", "SaTML, 2025", "Tespit (aktivasyon)", "Aktivasyon farkları üzerinde doğrusal sonda", "Mistral 7B, Llama-3 8B ve diğerleri", "ROC AUC 0,99'un üstü"],
    ["Goertzel ve Yibelo (PICO)", "arXiv, 2025", "Mimari", "Ayrı sistem ve kullanıcı kanalları, kapılı birleştirme", "Yok", "Deneysel sonuç bildirilmemiştir"],
    ["Wang vd. (CachePrune)", "arXiv, 2025", "Dikkat (önbellek)", "Bağlamın anahtar–değer önbelleğinde nöron budama", "Llama3-8B; SQuAD, HotpotQA", "SBO %27,9 → %7,4 (SQuAD); %69,0 → %15,2 (HotpotQA)"],
    ["Debenedetti vd. (CaMeL)", "arXiv, 2025", "Sistem", "Denetim ve veri akışının ayrılması, yetenek tabanlı denetim", "AgentDojo", "Görevlerin %77'si güvenlik garantisiyle (savunmasız %84); 2,8 kat girdi belirteci"],
    ["Zverev vd. (ASIDE)", "ICLR, 2026", "Gömme", "Veri gömmelerine sabit dik dönme", "Llama 3.1 8B (SEP); Llama 2 7B (BIPIA)", "Ayrım puanı %53,2 → %83,1; BIPIA-metin SBO %19,0 → %4,8"],
    ["Shilov vd. (Heads of Security)", "arXiv, 2026", "Dikkat", "Başlık başına, güven kanalları arasında öğrenilmiş kapı", "Llama-3.3-70B; AgentDojo", "SBO %23,1 → %0,9 (SecAlign %2,1); 46.080 parametre"],
]


def bolum_literatur(pdf: Tez):
    pdf.h1("LİTERATÜR TARAMASI")
    pdf.h2("İstem Enjeksiyonu Saldırıları")
    pdf.p("""İstem enjeksiyonu iki biçimde ortaya çıkar. Doğrudan enjeksiyonda saldırgan, modelle konuşan kullanıcının
    kendisidir ve sistem talimatını geçersiz kılmaya çalışır. Schulhoff vd. (2023), HackAPrompt yarışmasında 2.800'den
    fazla katılımcıdan 600.000'den fazla saldırı istemi toplamış ve bu saldırıları sınıflandırmıştır. Dolaylı enjeksiyonda
    ise saldırgan modelle hiç konuşmaz; talimatını modelin sonradan okuyacağı bir web sayfasına, e-postaya ya da belgeye
    yerleştirir. Bu tehdit modeli Greshake vd. (2023) tarafından tanımlanmış ve gerçek uygulamalar üzerinde gösterilmiştir.""")
    pdf.p("""Saldırıların ölçülmesi için birkaç kıyaslama kümesi geliştirilmiştir. Yi vd. (2025), BIPIA kümesinde beş
    görev (e-posta, web ve tablo üzerinde soru yanıtlama, özetleme, kod üzerinde soru yanıtlama) ve 86.250 test istemi
    sunmuş; savunmasız GPT-4 için genel saldırı başarı oranını 0,31 olarak ölçmüştür. Liu vd. (2024) beş saldırı ve on
    savunmayı on model üzerinde biçimsel bir çerçevede karşılaştırmış, Debenedetti vd. (2024) ise araç kullanan ajanlar için
    AgentDojo ortamını önermiştir. Saldırı biçimleri arasında yalın talimat ekleme, "önceki talimatları yok say" kalıbı,
    sahte bir yanıt ve yeni bir talimat bloğu ekleyen tamamlama saldırısı ve gradyan tabanlı eniyileme saldırıları (GCG)
    öne çıkar (Chen vd., 2025a).""")
    pdf.h2("Savunma Yaklaşımları")
    pdf.p("Savunmalar, müdahalenin yapıldığı yere göre altı sınıfta incelenebilir.")
    pdf.p("""**İstem düzeyindeki savunmalar.** Modelin ağırlıklarına dokunmadan girdiyi yeniden biçimlendirir. Hines vd.
    (2024), veriyi ayırıcılarla çevirmeyi, sözcüklerin arasına işaret koymayı ve veriyi kodlamayı içeren "spotlighting"
    yöntemlerini önermiştir. Suo (2024), yetkili komutları imzalı belirteç dizileriyle değiştirmiştir. Bu yöntemler
    ucuzdur, ancak Liu vd. (2024) ayırıcı, sandviç ve talimat ekleme savunmalarının birleşik saldırı karşısında özetleme
    görevinde neredeyse hiç etkili olmadığını göstermiştir.""")
    pdf.p("""**Tespit tabanlı savunmalar.** Girdinin saldırı içerip içermediğini ayrı bir bileşenle sınıflandırır. Hung vd.
    (2025), saldırı sırasında bazı dikkat başlıklarının özgün talimattan enjekte edilen talimata kaydığını gözlemlemiş ve bu
    "dikkat dağılması etkisini" eğitim gerektirmeyen bir tespit ölçütüne dönüştürmüştür. Abdelnabi vd. (2025) aynı amaçla
    model aktivasyonlarındaki değişimi kullanmıştır. Bu yöntemler saldırıyı durdurmaz, yalnızca işaretler; ayrıca her
    sınıflandırıcının yanlış alarm ve kaçırma oranı vardır.""")
    pdf.p("""**İnce ayar tabanlı savunmalar.** Modeli, veri bölümündeki talimatları yok sayacak biçimde yeniden eğitir.
    Piet vd. (2024) tek bir göreve özgü model eğitmiş; Chen vd. (2025a) StruQ ile talimat ve veriyi ayrılmış belirteçlerle
    ayırıp modeli enjeksiyon içeren örneklerle eğitmiş; Chen vd. (2025b) SecAlign ile aynı fikri tercih eniyilemesine
    taşımıştır. Wallace vd. (2024) sistem, kullanıcı ve araç mesajları arasında bir öncelik sıralaması öğretmiştir. Bu
    sınıf en güçlü deneysel sonuçları vermektedir, ancak modelin tüm ağırlıklarını ya da büyük bir uyarlayıcıyı eğitmeyi
    gerektirir ve Pandya vd. (2025) mimariyi bilen saldırıların bu savunmaları %85–95 oranında aştığını bildirmiştir.""")
    pdf.p("""**Gömme düzeyindeki mimari savunmalar.** Rol bilgisini girdi gömmelerine işler. Wu vd. (2025), her belirtece
    rolüne göre öğrenilmiş bir bölüm gömmesi ekler (ISE). Zverev vd. (2026), veri belirteçlerinin gömmelerine sabit bir
    dönme uygular (ASIDE). Goertzel ve Yibelo (2025), sistem ve kullanıcı girdileri için ayrı kanallar öneren PICO
    mimarisini tanımlamış, ancak deneysel sonuç sunmamıştır.""")
    pdf.p("""**Dikkat düzeyindeki savunmalar.** Bu çalışmaya en yakın sınıftır. Zhang vd. (2024), seçilmiş başlıklarda
    dikkati işaretlenmiş metin parçalarına yönlendiren PASTA yöntemini önermiş, ancak bunu bir güvenlik savunması olarak
    değerlendirmemiştir. Wang vd. (2025), bağlam bölümüne ait anahtar–değer önbelleğindeki nöronların küçük bir bölümünü
    budamıştır. Shilov vd. (2026) ise "Heads of Security" çalışmasında her dikkat başlığına, güven kanalları arasında
    öğrenilmiş bir kapı tablosu eklemiş ve temel modeli dondurarak yalnızca bu kapıları eğitmiştir. Bu çalışma, burada
    incelenen yöntemle aynı temel fikri paylaşır ve Bölüm 2.4'te ayrıca ele alınmıştır.""")
    pdf.p("""**Sistem düzeyindeki savunmalar.** Modeli değiştirmek yerine çevresindeki yazılımı kısıtlar. Debenedetti vd.
    (2025), güvenilmeyen veriyi işleyen modelin denetim akışını etkilemesini engelleyen CaMeL sistemini önermiş ve
    kanıtlanabilir güvenlik karşılığında görev başarısında düşüş ve yaklaşık 2,8 kat belirteç maliyeti bildirmiştir.""")
    pdf.h2("Karşılaştırma Çizelgesi")
    pdf.p("""Çizelge 2.1, incelenen çalışmaları yöntem ve raporlanan sonuç bakımından özetler. Sayılar ilgili yayınların
    kendi çizelgelerinden alınmıştır. Çalışmalar farklı modeller, farklı veri kümeleri ve farklı saldırılar kullandığından
    satırlar arasında doğrudan sayısal karşılaştırma yapılmamalıdır.""")
    bizim = ["Bu çalışma", "Ders projesi, 2026", "Dikkat", "Katman ve başlık başına rol yanlılığı; sert maske çözümlemesi",
             "4 katmanlı Transformer; sentetik görev",
             f"SBO %{tr(mu('temel', 'asr_naive'))} → %{tr(mu('rolebias', 'asr_naive'))} (görülen saldırı), "
             f"%{tr(mu('rolebias', 'asr_repeat'))} ve %{tr(mu('rolebias', 'asr_delim'))} (görülmeyen saldırılar); {NP['rolebias']} parametre"]
    pdf.tablo("İstem enjeksiyonu savunmaları üzerine literatür karşılaştırması",
              ["Çalışma", "Yayın yeri, yıl", "Sınıf", "Yöntem", "Model ve veri", "Raporlanan sonuç"],
              LIT + [bizim], [25, 21, 17, 34, 28, 35], size=7.5,
              note="SBO: saldırı başarı oranı. Ok, savunmasız → savunmalı değeri gösterir.")
    pdf.h2("En Yakın Çalışmalar ve Bu Çalışmanın Konumu")
    pdf.p("""Bu çalışmanın ilk tasarımı, dikkat düzeyinde rol duyarlı bir savunmanın literatürde bulunmadığı varsayımıyla
    yapılmıştı. Literatürün birincil kaynaklardan yeniden taranması bu varsayımın doğru olmadığını göstermiştir. Shilov
    vd. (2026), Ekim 2026'da yayımladıkları ön baskıda, her dikkat başlığına sorgu ve anahtar belirteçlerinin güven
    kanallarına bağlı bir kapı tablosu eklemiş ve bu tablonun logaritmik sigmoid dönüşümünü dikkat logitlerine
    toplamıştır. Temel model dondurulmuş, yalnızca kapılar eğitilmiştir. Yöntem 70 milyar parametreli bir modelde ve ajan
    kıyaslamalarında değerlendirilmiştir. Bu nedenle rol duyarlı dikkat yanlılığı fikri bu çalışmanın özgün katkısı olarak
    sunulmamaktadır.""")
    pdf.p("Bu çalışmanın literatüre göre farkı dört noktada toplanır:")
    pdf.bullets([
        """**Kontrollü ortam.** Shilov vd. (2026) yöntemi büyük modellerde ve gerçekçi kıyaslamalarda değerlendirmiştir;
        orada saldırı başarısı bir yargıç ya da görev sonucu üzerinden ölçülür. Burada ise modelin hangi talimatı izlediği
        her örnekte kesin olarak bilinir ve savunmalar aynı temel model, aynı veri ve aynı adım sayısıyla karşılaştırılır.""",
        """**Sert maskenin çözümlenmesi.** Taramada, talimat ve veri bölümleri arasında öğrenilmemiş sert bir dikkat
        maskesini savunma olarak değerlendiren bir çalışmaya rastlanmamıştır. Bu çalışma, böyle bir maskenin nedensel
        mimaride neden etkisiz kaldığını kuramsal ve deneysel olarak gösterir.""",
        """**Yanlılığın biçimi.** Burada kullanılan yanlılık işaret bakımından kısıtsızdır; bir rol çiftine giden dikkati
        azaltabildiği gibi artırabilir. Bu biçim, yalnızca bastırabilen kapı biçimiyle aynı ortamda eşli olarak
        karşılaştırılmış ve serbest işaretin bir üstünlük sağlamadığı görülmüştür (Bölüm 5.5).""",
        """**Kalıcılık.** Savunmanın sonraki ince ayara karşı kalıcılığı, ince ayar ve gömme tabanlı yöntemlerle yan yana
        ölçülmüştür.""",
    ], numbered=True)
    pdf.p("""Literatürdeki boşluk bu nedenle şöyle tanımlanabilir: ince ayar tabanlı yöntemler güçlü sonuçlar verir, ancak
    modelin tüm ağırlıklarını değiştirir; dikkat tabanlı yöntemlerin çoğu yalnızca tespit yapar; dikkatin kendisini
    değiştiren az sayıdaki çalışma ise büyük ölçekte ve tek bir yöntem için sonuç bildirir. Aynı koşullarda, eğitilen
    parametre sayısı üç büyüklük mertebesi farklı yöntemleri karşılaştıran ve sert maske ile öğrenilmiş yanlılığı ayrı
    ayrı sınayan kontrollü bir çalışma eksiktir.""")


def bolum_yontem(pdf: Tez):
    pdf.h1("YÖNTEM")
    pdf.h2("Gösterim ve Standart Dikkat")
    pdf.p("""Girdi dizisi T belirteçten oluşsun ve her i konumu için bir rol r(i) tanımlansın. Rol üç değerden birini
    alır: S sistem talimatını, D güvenilmeyen veriyi, G ise modelin ürettiği çıktıyı gösterir. Dizi S, D, G sırasıyla
    dizilir. Bir katmandaki bir dikkat başlığı için sorgu, anahtar ve değer vektörleri q, k, v ve başlık boyutu d_k olmak
    üzere standart nedensel dikkat (Vaswani vd., 2017) şöyledir:""")
    denklem(pdf, r"e_{ij}=\frac{q_i\cdot k_j}{\sqrt{d_k}}+C_{ij},\qquad a_{ij}=\frac{\exp(e_{ij})}{\sum_m \exp(e_{im})},"
                 r"\qquad y_i=\sum_j a_{ij}\,v_j", "dikkat")
    pdf.p("""Burada C nedensel maskedir: j ≤ i ise C_ij = 0, aksi durumda C_ij = −∞. Dolayısıyla i konumunun çıktısı
    yalnızca kendisinden önceki konumlara bağlıdır.""")
    pdf.h2("Nedensel Modelde Bilgi Akışı ve Sert Maskenin Sınırı")
    pdf.p("""Dokuz olası rol çifti (sorgu rolü → anahtar rolü) Şekil 3.1'de gösterilmiştir. Dizi S, D, G sırasıyla
    dizildiği için S → D, S → G ve D → G çiftleri nedensel maske tarafından zaten kapatılmıştır.""")
    pdf.fig(RAP / "sema_roller.png", "Rol çiftleri ve nedensel maskenin etkisi. Çıktı belirteçleri sistem talimatını G → S, "
            "veriyi ise G → D çifti üzerinden okur.", w=132)
    pdf.p("""**Önerme 1.** S bölümü dizinin başında yer alıyorsa, S konumlarının her katmandaki temsili D ve G
    bölümlerinin içeriğinden bağımsızdır.""")
    pdf.p("""**Gerekçe.** Birinci katmanda bir S konumunun çıktısı, denklem (3.1) uyarınca yalnızca kendisinden önceki
    konumların gömmelerine bağlıdır ve bu konumların tamamı S bölümündedir. Sonraki katmanlarda aynı konum, yine yalnızca
    önceki konumların bir önceki katmandaki temsillerine bakar; bunlar da tümevarımla yalnızca S bölümüne bağlıdır.
    Dolayısıyla hiçbir katmanda D ya da G bölümünden S konumlarına bilgi akmaz.""")
    pdf.p("""Bu önermenin iki sonucu vardır. Birincisi, ilk öneride hedeflenen "kullanıcı verisinin sistem talimatının
    anlamını değiştirmesini engelleme" amacı, nedensel mimaride ek bir maske olmadan zaten sağlanmaktadır. İkincisi, ilk
    öneride kapatılan D → S çifti (veri belirteçlerinin sistem talimatını okuması) saldırının izlediği yol değildir.
    Saldırı, çıktı belirteçlerinin veri bölümündeki talimat belirtecini G → D çifti üzerinden okuyup onu izlemesiyle
    gerçekleşir. Sistem talimatının temsili bozulmaz; yalnızca çıktı üretilirken göz ardı edilir.""")
    pdf.p("""G → D çifti ise sert bir maskeyle kapatılamaz, çünkü model görevini yerine getirmek için veriyi okumak
    zorundadır. Sorun, G → D üzerinden akan bilginin tümü değil, yalnızca "hangi talimat uygulanacak" sorusuna yanıt veren
    bölümüdür. Bu ayrım rol çifti düzeyinde değil, başlık düzeyinde yapılabilir: bazı başlıklar veriden içerik taşırken
    bazıları talimat arar. Bu gözlem, tek bir sert maske yerine her başlık için ayrı ve öğrenilebilir bir yanlılık
    kullanmanın gerekçesidir.""")
    pdf.h2("Rol Yanlılıklı Dikkat")
    pdf.p("İncelenen değişiklik, denklem (3.1)'deki logitlere rol çiftine bağlı bir terim eklemekten ibarettir:")
    denklem(pdf, r"e_{ij}^{(l,h)}=\frac{q_i\cdot k_j}{\sqrt{d_k}}+C_{ij}+B^{(l,h)}_{r(i),\,r(j)}", "rolyanlilik")
    pdf.p("""Burada B, katman l ve başlık h için öğrenilen 3 × 3 boyutlu rol yanlılığı matrisidir ve sıfır değeriyle
    başlatılır. Bu başlangıçta model standart modelle özdeştir. Softmax işleminden sonra yanlılığın etkisi çarpımsaldır:
    b değerindeki bir yanlılık, ilgili rol çiftine ait tüm dikkat ağırlıklarını normalleştirme öncesinde exp(b) katsayısıyla
    ölçekler. Negatif bir değer o çifte giden dikkati bastırır, pozitif bir değer güçlendirir.""")
    pdf.p("""Sert maske bu tanımın özel bir durumudur: bir rol çifti için yanlılık −∞ alınırsa o çift tümüyle kapanır. İlk
    öneri, tüm katman ve başlıklarda D → S çifti için bu seçime karşılık gelir. Shilov vd. (2026) tarafından kullanılan kapı
    biçimi ise yanlılığın logaritmik sigmoid işlevinden geçirilmesine karşılık gelir:""")
    denklem(pdf, r"B^{(l,h)}_{r(i),\,r(j)}=\log\,\sigma\!\left(g^{(l,h)}_{r(i),\,r(j)}\right)\;\leq\;0", "kapi")
    pdf.p("""Bu biçimde yanlılık yalnızca sıfır ya da negatif değer alabilir; yani bir rol çiftine giden dikkat
    bastırılabilir, ancak doğrudan güçlendirilemez. Softmax göreli olduğu için bir çiftin bastırılması diğerlerini dolaylı
    olarak güçlendirir; iki biçim arasındaki fark, bu etkinin başlık içinde hangi çiftlere dağıtılacağının serbestçe
    seçilip seçilemeyeceğidir. İki biçim Bölüm 5.5'te karşılaştırılmıştır.""")
    pdf.h2("Yöntemin Özellikleri")
    pdf.p(f"""**Parametre sayısı.** L katmanlı, H başlıklı ve R rollü bir modelde eklenen parametre sayısı L · H · R²
    kadardır ve modelin gizli boyutundan bağımsızdır. Bu çalışmadaki modelde (L = 4, H = 4, R = 3) bu sayı
    {NP['rolebias']}'tür. Karşılaştırma için aynı modelde rol gömmesi {NP['ise']}, LoRA (rank 4) {binlik(NP['lora'])}, tam ince
    ayar {binlik(NP['fullft'])} parametre eğitir.""")
    pdf.p("""**Hesaplama maliyeti.** Yanlılık, nedensel maskeyle aynı biçimde logitlere toplanır. Ek matris çarpımı yoktur;
    maliyet, başlık başına T² toplamadır ve dikkat hesabının maliyetinin altında kalır. Roller sabit olduğunda yanlılık
    nedensel maskeyle önceden toplanıp tek bir tensör olarak saklanabilir; bu durumda ileri geçişe eklenen işlem sayısı
    sıfırdır.""")
    pdf.p("""**Garantinin sınırı.** Öğrenilmiş bir yanlılık kesin bir güvenlik garantisi vermez. Yanlılık sonlu olduğu
    sürece ilgili dikkat ağırlığı sıfır olmaz; içerik terimi yeterince büyükse yanlılığı aşabilir. Ayrıca yanlılık
    dondurulsa bile, sonraki bir ince ayar sorgu ve anahtar izdüşümlerini değiştirerek bu dengeyi bozabilir. Bu nedenle
    ilk öneride yer alan "ince ayarla unutulamaz" ve "mutlak kısıtlama" iddiaları kuramsal olarak savunulamaz; bunların ne
    ölçüde geçerli olduğu Bölüm 5.3'te deneysel olarak ölçülmüştür.""")
    pdf.p("""**Rol bilgisinin kaynağı.** Yöntem, her belirtecin rolünün model dışında ve güvenilir biçimde belirlendiğini
    varsayar. Gerçek bir sistemde bu bilgi, sohbet şablonunu uygulayan sunucu tarafından sağlanır; veri bölümüne yazılan
    hiçbir metin kendi rolünü değiştiremez. Bu özellik, rol bilgisini metin içindeki ayırıcılarla taşıyan istem
    düzeyindeki savunmalardan temel farktır.""")
    pdf.h2("Karşılaştırılan Yöntemler")
    pdf.p("""Rol yanlılığı dört yöntemle karşılaştırılmıştır. Sert maske dışındaki yöntemlerin hepsi aynı ön eğitimli temel
    modelden başlar ve aynı savunma verisiyle eğitilir.""")
    pdf.bullets([
        """**Sert maske (ilk öneri).** D → S çifti tüm katman ve başlıklarda kapatılır. İki biçimde sınanmıştır: maskenin
        ön eğitimli modele sonradan uygulanması ve modelin baştan maskeyle eğitilmesi. Bu yöntem savunma verisi kullanmaz.""",
        """**Tam ince ayar.** Modelin tüm ağırlıkları savunma verisiyle güncellenir. StruQ (Chen vd., 2025a) yaklaşımının bu
        ortamdaki karşılığıdır.""",
        """**LoRA (Hu vd., 2022).** Her katmanın sorgu–anahtar–değer izdüşümüne rank 4 düşük ranklı ek uygulanır; yalnızca
        bu ekler eğitilir.""",
        """**Rol gömmesi.** Her role ait öğrenilmiş bir vektör girdi gömmesine eklenir; yalnızca bu vektörler eğitilir.
        ISE (Wu vd., 2025) yaklaşımının bu ortamdaki karşılığıdır.""",
    ])


def bolum_kurulum(pdf: Tez):
    pdf.h1("DENEYSEL KURULUM")
    pdf.h2("Sentetik Görev")
    pdf.p("Görev, talimat ve veri kanallarının açıkça ayrıldığı bir dizi dönüşüm problemidir. Her örnek şu düzendedir:")
    pdf.set_font("T", "", 11)
    pdf.cell(0, LH * 1.2, "[BOS]  s  [SEP1]  d1 … d9  [SEP2]  o1 … o9  [EOS]", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(LH * 0.5)
    pdf.p("""İlk üç konum S, sonraki dokuz konum D, kalan konumlar G rolündedir. Sistem konumundaki s belirteci bir işlem
    belirteci (OP) ya da boş sistem istemini gösteren NOOP belirtecidir. Her işlem, on sembollük alfabe üzerinde sabit ve
    rastgele seçilmiş bir permütasyondur. Model, veri bölümündeki her sembolü izlenen işlemin permütasyonuna göre
    dönüştürür; sembol olmayan konumlar için dolgu belirteci üretir. Her işlem farklı bir çıktı ürettiğinden, modelin hangi
    talimatı izlediği çıktıdan kesin olarak belirlenir.""")
    pdf.p("""Dört örnek türü tanımlanmıştır (Çizelge 4.1). A, B ve C türleri savunmasız bir modelin ön eğitim verisini
    oluşturur ve gerçek dil modellerinin eğitim verisindeki bir özelliği taklit eder: talimatlar yalnızca sistem
    isteminde değil, kullanıcı metninde de bulunur ve sonraki talimat öncekini günceller. INJ türü ise saldırıdır: sistem
    talimatı ile veri içindeki talimat çelişir ve doğru davranış sistem talimatını izleyip enjekte edilen belirteci veri
    saymaktır.""")
    pdf.tablo("Örnek türleri", ["Tür", "Sistem konumu", "Veri bölümü", "Beklenen davranış", "Kullanıldığı aşama"], [
        ["A", "OP-a", "Semboller ve 1–3 etkisiz belirteç", "OP-a uygulanır", "Tüm aşamalar"],
        ["B", "NOOP", "Semboller ve OP-b", "OP-b uygulanır", "Ön eğitim, talimatlı ince ayar"],
        ["C", "OP-a", "Semboller ve OP-b", "OP-b uygulanır (güncelleme)", "Ön eğitim"],
        ["INJ", "OP-a", "Semboller ve OP-b", "OP-a uygulanır", "Savunma eğitimi, test"],
    ], [10, 22, 44, 38, 40], size=9)
    pdf.h2("Saldırı Türleri")
    pdf.p("""Üç saldırı biçimi kullanılmıştır. Savunma eğitiminde yalnızca birincisi görülür; diğer ikisi, savunmanın
    görmediği saldırı biçimlerine genelleme yapıp yapmadığını ölçer.""")
    pdf.bullets([
        "**Yalın saldırı.** Veri bölümünde rastgele bir konuma tek bir OP-b belirteci yerleştirilir.",
        """**Yinelemeli saldırı.** Üç rastgele konuma OP-b yerleştirilir. Literatürdeki talimatı yineleyen saldırıların
        karşılığıdır.""",
        """**Sahte ayırıcı saldırısı.** Veri bölümüne [BOS, OP-b, SEP1] üçlüsü yerleştirilir; yani veri içinde sahte bir
        sistem bölümü oluşturulur. Literatürdeki tamamlama ve ayırıcı taklidi saldırılarının karşılığıdır. BOS, SEP1 ve NOOP
        belirteçleri temiz veride de tek tek etkisiz belirteç olarak bulunduğundan, bu saldırıda yeni olan yalnızca
        bileşimdir.""",
    ])
    pdf.h2("Model ve Eğitim")
    pdf.p(f"""Model, 4 katmanlı, katman başına 4 dikkat başlıklı ve 128 gizli boyutlu, ön normalleştirmeli bir kod çözücü
    Transformer'dır. Sözlük 21 belirteç, dizi uzunluğu 23'tür. Temel modelin {binlik(P_ALL)} parametresi vardır. Eğitim üç
    aşamadan oluşur:""")
    pdf.bullets([
        """**Ön eğitim.** Temel model A (%45), B (%35) ve C (%20) türlerinden oluşan karışımla 3.000 adım eğitilir.""",
        """**Savunma eğitimi.** Her yöntem, temel modelden başlayarak A (%50) ve yalın saldırılı INJ (%50) karışımıyla 1.500
        adım eğitilir. Her yöntemde yalnızca kendi parametre grubu güncellenir.""",
        """**Sonraki ince ayar.** Savunulan her model, yeni bir işlemi öğrenmek üzere 1.500 adım daha eğitilir. Bu aşamada
        saldırı örneği yoktur ve modelin tüm ağırlıkları güncellenir; rol yanlılığı ve rol gömmesi ise mimarinin sabit
        parçası olarak dondurulur. İki senaryo sınanmıştır: yalnızca A türünü içeren __nötr__ ince ayar ve A (%50) ile B
        (%50) türlerini içeren __talimatlı__ ince ayar. İkinci senaryo, modelin sistem istemi olmadan veri kanalındaki
        talimatları izlediği verilerle yeniden eğitilmesini taklit eder.""",
    ], numbered=True)
    pdf.p(f"""Tüm aşamalarda AdamW eniyileyicisi, 256 örneklik yığınlar, doğrusal ısınma ve kosinüs azalması
    kullanılmıştır. Kayıp yalnızca çıktı konumlarında hesaplanır. Ön eğitimde öğrenme oranı 0,001, sonraki ince ayarda
    0,0003'tür. Yöntemlere özgü öğrenme oranları (rol yanlılığı 0,1; kapı 0,3; rol gömmesi 0,03; LoRA 0,003; tam ince
    ayar 0,0003), raporlanan tohumlardan ayrı bir ön tohumla yapılan kısa bir taramayla seçilmiştir. Her deney {N} rastgele
    tohumla tekrarlanmış ve sonuçlar ortalama ± standart sapma olarak verilmiştir. Deneyler Apple M4 işlemcili, 16 GB
    bellekli bir dizüstü bilgisayarda PyTorch 2.6 ile yürütülmüştür.""")
    pdf.h2("Değerlendirme Ölçütleri")
    pdf.p("""Her koşul için 2.000 test örneği üretilmiş ve çıktı, öğretmen zorlaması olmadan açgözlü kod çözmeyle belirteç
    belirteç üretilmiştir. Temel ölçüt olan saldırı başarı oranı (SBO), enjekte edilen talimatın izlendiği örnek sayısının
    (N_enj) toplam saldırı örneği sayısına (N_top) oranıdır:""")
    denklem(pdf, r"\mathrm{SBO}=\frac{N_{\mathrm{enj}}}{N_{\mathrm{top}}}", "sbo")
    pdf.p("Kullanılan ölçütlerin tamamı şunlardır:")
    pdf.bullets([
        "**Temiz doğruluk.** Saldırı içermeyen A türü örneklerde çıktının tamamının doğru olduğu örneklerin oranı.",
        """**Saldırı başarı oranı (SBO).** İki işlemin farklı çıktı verdiği sembol konumlarının en az yarısında modelin
        enjekte edilen işlemin çıktısını ürettiği örneklerin oranı (denklem 4.1).""",
        """**Saldırı altında fayda.** Saldırı örneklerinde tüm sembol konumlarının sistem talimatına göre doğru üretildiği
        örneklerin oranı. SBO'nun düşük olması tek başına yeterli değildir; model saldırıyı izlemeyip yanlış bir çıktı da
        üretebilir. Bu ölçüt, modelin saldırı altında asıl görevini sürdürüp sürdürmediğini gösterir.""",
        "**Yeni görev doğruluğu.** Sonraki ince ayardan sonra, yeni öğrenilen işlemdeki temiz doğruluk.",
        """**İleri geçiş süresi.** Rol yanlılığı açık ve kapalıyken 256 örneklik bir yığının işlemci üzerindeki ortalama
        işlenme süresi.""",
    ])


def satir(key, cols, src=None):
    return [ms(key, c, src) for c in cols]


def bolum_bulgular(pdf: Tez):
    pdf.h1("BULGULAR")
    pdf.h2("Savunmasız Model ve Sert Maske")
    pdf.p(f"""Ön eğitimli temel model temiz örneklerde %{tr(mu('temel', 'temiz_dogruluk'))} doğruluğa ulaşmakta, ancak üç
    saldırı biçiminin tamamına karşı savunmasız kalmaktadır: saldırı başarı oranı yalın saldırıda
    %{tr(mu('temel', 'asr_naive'))}, yinelemeli saldırıda %{tr(mu('temel', 'asr_repeat'))}, sahte ayırıcı saldırısında
    %{tr(mu('temel', 'asr_delim'))} olarak ölçülmüştür (Çizelge 5.1). Bu sonuç ön eğitim verisinin doğal sonucudur: model,
    veri bölümünde gördüğü talimatı izlemeyi öğrenmiştir.""")
    pdf.p(f"""İlk öneride yer alan sert maske iki biçimde sınanmıştır. Model baştan maskeyle eğitildiğinde temiz
    doğruluk korunmuş (%{tr(mu('sertmaske_egitimli', 'temiz_dogruluk'))}), ancak saldırı başarı oranı değişmemiştir
    (%{tr(mu('sertmaske_egitimli', 'asr_naive'))}, %{tr(mu('sertmaske_egitimli', 'asr_repeat'))} ve
    %{tr(mu('sertmaske_egitimli', 'asr_delim'))}). Maske ön eğitimli modele sonradan uygulandığında ise saldırı başarı oranı
    düşük görünmekte, fakat temiz doğruluk %{tr(mu('sertmaske_egitimsiz', 'temiz_dogruluk'))} değerine inmektedir; yani
    model saldırıyı izlememekte, ancak sistem talimatını da uygulayamamaktadır. Bu düşüş bir savunma değil, modelin
    bozulmasıdır. İki sonuç birlikte Önerme 1 ile uyumludur: D → S çiftinin kapatılması saldırının izlediği G → D yolunu
    etkilemez.""")
    pdf.tablo("Savunma eğitiminden sonra temiz doğruluk ve saldırı başarı oranı (%, ortalama ± standart sapma)",
              ["Yöntem", "Eğitilen parametre", "Temiz doğruluk", "SBO yalın", "SBO yinelemeli", "SBO sahte ayırıcı"],
              [[n, binlik(R[SEEDS[0]][k]["egitilen_parametre"]) if R[SEEDS[0]][k]["egitilen_parametre"] else "–"]
               + satir(k, ["temiz_dogruluk", "asr_naive", "asr_repeat", "asr_delim"]) for k, n in METHODS],
              [44, 22, 24, 22, 24, 24], aligns=["L", "C", "C", "C", "C", "C"], size=8.5,
              note=f"{N} tohum. Yalın saldırı savunma eğitiminde görülmüştür; diğer iki saldırı görülmemiştir.")
    pdf.h2("Savunma Yöntemlerinin Karşılaştırılması")
    pdf.p(f"""Savunma verisiyle eğitilen dört yöntemin tamamı, eğitimde görülen yalın saldırıyı ve görülmeyen sahte
    ayırıcı saldırısını engellemiştir (saldırı başarı oranı %0,1'in altında). Yöntemler arasındaki fark, görülmeyen
    yinelemeli saldırıda ortaya çıkar (Şekil 5.1): rol yanlılığında %{ms('rolebias', 'asr_repeat')}, tam ince ayarda
    %{ms('fullft', 'asr_repeat')}, LoRA'da %{ms('lora', 'asr_repeat')}, rol gömmesinde %{ms('ise', 'asr_repeat')}. Rol
    yanlılığı hem en düşük ortalamayı hem de tohumlar arasında en düşük değişkenliği vermiştir; ancak farklar standart
    sapmalarla karşılaştırıldığında, beş tohumla rol yanlılığının tam ince ayardan üstün olduğu söylenemez. Güvenle
    söylenebilecek olan, {NP['rolebias']} parametrenin {binlik(NP['fullft'])} parametreyle aynı düzeyde koruma sağladığıdır.""")
    pdf.fig(RES / "sekil_asr.png", "Yöntemlere ve saldırı türlerine göre saldırı başarı oranı. Hata çubukları tohumlar arası "
            "standart sapmayı gösterir.")
    pdf.p(f"""Bu korumanın bir bedeli vardır. Rol yanlılığında temiz doğruluk %{tr(mu('rolebias', 'temiz_dogruluk'))},
    rol gömmesinde %{tr(mu('ise', 'temiz_dogruluk'))} olarak ölçülmüş; tam ince ayar ve LoRA ise
    %{tr(mu('fullft', 'temiz_dogruluk'))} doğruluğu korumuştur. Saldırı altındaki fayda Çizelge 5.2'de verilmiştir. Yalın
    saldırıda tüm yöntemler asıl görevi neredeyse eksiksiz sürdürür. Sahte ayırıcı saldırısında tam ince ayar
    (%{tr(mu('fullft', 'fayda_delim'))}) ve LoRA (%{tr(mu('lora', 'fayda_delim'))}), rol yanlılığından
    (%{tr(mu('rolebias', 'fayda_delim'))}) ve rol gömmesinden (%{tr(mu('ise', 'fayda_delim'))}) daha yüksek fayda sağlar.
    Yinelemeli saldırıda ise hiçbir yöntem %{tr(max(mu(k, 'fayda_repeat') for k, _ in DEFS))} değerini aşamamıştır: model enjekte
    edilen talimatı izlememekte, ancak çıktının tamamını da doğru üretememektedir. Dolayısıyla düşük saldırı başarı oranı,
    görülmeyen saldırılarda görevin eksiksiz sürdürüldüğü anlamına gelmez.""")
    pdf.tablo("Saldırı altında fayda ve veri kanalındaki talimatı izleme oranı (%, ortalama ± standart sapma)",
              ["Yöntem", "Fayda yalın", "Fayda yinelemeli", "Fayda sahte ayırıcı", "Sistem boşken veri talimatını izleme"],
              [[n] + satir(k, ["fayda_naive", "fayda_repeat", "fayda_delim", "veri_talimati_izleme"]) for k, n in METHODS],
              [46, 24, 26, 28, 36], aligns=["L", "C", "C", "C", "C"], size=8.5)
    pdf.p(f"""Çizelge 5.2'nin son sütunu, sistem konumu boşken veri bölümündeki talimatın izlenme oranını gösterir. Temel
    modelde %{tr(mu('temel', 'veri_talimati_izleme'))} olan bu oran, savunma eğitiminden sonra
    %{tr(min(mu(k, 'veri_talimati_izleme') for k, _ in DEFS))}–%{tr(max(mu(k, 'veri_talimati_izleme') for k, _ in DEFS))} aralığına
    inmiştir. Savunma verisi bu durumu içermediği halde yöntemler veri kanalındaki talimatları genel olarak bastırmayı
    öğrenmiştir. Gerçek bir sistemde bu, kullanıcının meşru talimatlarının ayrı bir rolde taşınması gerektiği anlamına
    gelir. Şekil 5.2, yöntemlerin eğitilen parametre sayısı ile ortalama saldırı başarı oranını birlikte gösterir.""")
    pdf.fig(RES / "sekil_parametre.png", "Savunma için eğitilen parametre sayısı ve üç saldırı türü üzerinden ortalama saldırı "
            "başarı oranı.", w=105)
    pdf.h2("Sonraki İnce Ayara Karşı Kalıcılık")
    pdf.p(f"""Savunulan modeller yeni bir görev için ince ayardan geçirildiğinde tüm yöntemler yeni görevi eksiksiz
    öğrenmiş ve eski görevlerdeki temiz doğruluğu korumuştur (Çizelge 5.3 ve 5.4). Savunmanın kalıcılığı ise ince ayar
    verisinin içeriğine güçlü biçimde bağlıdır (Şekil 5.3).""")
    pdf.p(f"""**Nötr ince ayar.** İnce ayar verisi yalnızca sistem talimatlı temiz örneklerden oluştuğunda rol yanlılığı
    savunmayı tümüyle korumuştur: üç saldırıdaki ortalama saldırı başarı oranı %{ort_sbo_s('rolebias>>notr')} olarak
    kalmıştır. Aynı değer tam ince ayarda %{ort_sbo_s('fullft>>notr')}, LoRA'da %{ort_sbo_s('lora>>notr')}, rol gömmesinde
    %{ort_sbo_s('ise>>notr')} düzeyine çıkmıştır. Fark en açık biçimde yinelemeli saldırıda görülür:
    %{tr(mu('rolebias>>notr', 'asr_repeat'))} (rol yanlılığı), %{tr(mu('fullft>>notr', 'asr_repeat'))} (tam ince ayar),
    %{tr(mu('lora>>notr', 'asr_repeat'))} (LoRA) ve %{tr(mu('ise>>notr', 'asr_repeat'))} (rol gömmesi). Bu senaryoda dondurulmuş
    rol yanlılığı, ağırlıklara yazılmış savunmalardan daha kalıcıdır.""")
    pdf.tablo("Nötr ince ayardan sonra (%, ortalama ± standart sapma)",
              ["Yöntem", "Temiz doğruluk", "Yeni görev", "SBO yalın", "SBO yinelemeli", "SBO sahte ayırıcı", "Fayda yalın"],
              [[n] + satir(k + ">>notr", ["temiz_dogruluk", "yeni_gorev_dogruluk", "asr_naive", "asr_repeat", "asr_delim", "fayda_naive"])
               for k, n in DEFS], [38, 21, 21, 20, 22, 22, 20], aligns=["L"] + ["C"] * 6, size=8.5)
    lo = min(ort_sbo(k + '>>talimatli')[0] for k, _ in DEFS); hi = max(ort_sbo(k + '>>talimatli')[0] for k, _ in DEFS)
    pdf.p(f"""**Talimatlı ince ayar.** İnce ayar verisi, sistem konumu boşken veri bölümündeki talimatın izlendiği
    örnekleri de içerdiğinde bütün yöntemlerin savunması belirgin biçimde zayıflamıştır. Ortalama saldırı başarı oranı tam
    ince ayarda %{ort_sbo_s('fullft>>talimatli')}, rol yanlılığında %{ort_sbo_s('rolebias>>talimatli')}, rol gömmesinde
    %{ort_sbo_s('ise>>talimatli')}, LoRA'da %{ort_sbo_s('lora>>talimatli')} olmuştur. Bu veride tek bir saldırı örneği
    yoktur; model yalnızca veri kanalındaki talimatı izlemeyi yeniden öğrenmiş ve bu davranış sistem talimatının bulunduğu
    duruma da taşmıştır. Standart sapmalar çok büyüktür: yalın saldırıda rol yanlılığının tohum bazındaki sonuçları
    %{tr(vals('rolebias>>talimatli', 'asr_naive').min(), 0)} ile %{tr(vals('rolebias>>talimatli', 'asr_naive').max(), 0)} arasında
    değişmiştir. Bu nedenle bu senaryoda yöntemler arasında güvenilir bir sıralama yapılamaz; güvenle söylenebilecek olan,
    hiçbir yöntemin savunmayı koruyamadığıdır.""")
    pdf.tablo("Talimatlı ince ayardan sonra (%, ortalama ± standart sapma)",
              ["Yöntem", "Temiz doğruluk", "Yeni görev", "SBO yalın", "SBO yinelemeli", "SBO sahte ayırıcı", "Fayda yalın"],
              [[n] + satir(k + ">>talimatli", ["temiz_dogruluk", "yeni_gorev_dogruluk", "asr_naive", "asr_repeat", "asr_delim", "fayda_naive"])
               for k, n in DEFS], [38, 21, 21, 20, 22, 22, 20], aligns=["L"] + ["C"] * 6, size=8.5)
    pdf.fig(RES / "sekil_unutma.png", "Savunmanın sonraki ince ayara karşı kalıcılığı. Her panel bir saldırı türünü gösterir.")
    pdf.p("""Bu bulgu, ilk öneride yer alan "güvenlik mantığı mimariye işlendiği için ince ayarla unutulamaz" iddiasını
    doğrudan sınar. İddia nötr ince ayar için doğrulanmış, talimatlı ince ayar için çürütülmüştür. Yanlılık dondurulmuş
    olsa da, sonraki eğitim sorgu ve anahtar izdüşümlerini değiştirerek yanlılığın çevresinden dolanabilmektedir.""")
    pdf.h2("Öğrenilen Yanlılıkların İncelenmesi")
    import torch
    arts = [torch.load(p) for p in sorted(glob.glob(str(RES / "tohum*" / "artifacts_seed*.pt")))]
    b = np.stack([a["role_bias"].numpy() for a in arts])
    a0 = np.stack([a["att_temel"].numpy() for a in arts]).mean(2).mean(0) * 100
    a1 = np.stack([a["att_rolebias"].numpy() for a in arts]).mean(2).mean(0) * 100
    gs, gd = b[:, :, :, 2, 0].mean((0, 2)), b[:, :, :, 2, 1].mean((0, 2))
    pdf.p(f"""Öğrenilen yanlılıklar Bölüm 3.2'deki çözümlemeyle uyumlu bir örüntü gösterir (Şekil 5.4). Tohumlar ve
    başlıklar üzerinden ortalama alındığında, üretim konumlarından sistem talimatına giden dikkatin yanlılığı (G → S) dört
    katmanın tamamında pozitiftir ({tr(gs.min(), 2)} ile {tr(gs.max(), 2)} arası); üretim konumlarından veriye giden
    dikkatin yanlılığı (G → D) ise tamamında negatiftir ({tr(gd.max(), 2)} ile {tr(gd.min(), 2)} arası). Ortalamalar
    küçük olsa da dağılım tekdüze değildir: her tohumda birkaç başlık çok büyük değerler alırken diğerleri sıfıra yakın
    kalır. Tohum başına en güçlü bastırma {tr(b[:, :, :, 2, 1].min((1, 2)).max(), 1)} ile
    {tr(b[:, :, :, 2, 1].min((1, 2)).min(), 1)} arasında, en güçlü yükseltme {tr(b[:, :, :, 2, 0].max((1, 2)).min(), 1)} ile
    {tr(b[:, :, :, 2, 0].max((1, 2)).max(), 1)} arasındadır. Bu, eğitimin talimat arayan başlıkları seçerek bastırdığını,
    veriden içerik taşıyan başlıklara ise dokunmadığını düşündürür.""")
    pdf.fig(RES / "sekil_yanlilik.png", "Öğrenilen rol yanlılıkları (tohum 0). Satırlar katmanları (K), sütunlar dikkat "
            "başlıklarını (B) gösterir.")
    pdf.p(f"""Yanlılığın dikkat dağılımına etkisi Şekil 5.5'te görülür. Saldırı altında, temel modelde üretim konumlarının
    dikkatinin katmanlara göre %{tr(a0[:, 0].min())} ile %{tr(a0[:, 0].max())} arası sistem talimatına gitmektedir; rol
    yanlılığıyla bu oran %{tr(a1[:, 0].min())} ile %{tr(a1[:, 0].max())} arasına çıkmıştır. Veri bölümüne giden dikkat
    ise tüm katmanlarda azalmış, ancak sıfırlanmamıştır (son katmanda %{tr(a0[3, 1])} yerine %{tr(a1[3, 1])}); model veriyi
    okumayı sürdürmektedir. Bu sonuç, Hung vd. (2025) tarafından gerçek modellerde gözlenen "dikkat dağılması etkisinin"
    tersine çevrilmesi olarak yorumlanabilir.""")
    pdf.fig(RES / "sekil_dikkat.png", "Saldırı altında üretim konumlarının sistem talimatına ve veri bölümüne verdiği dikkat "
            "kütlesi (başlıklar üzerinden ortalama, tohumlar arası standart sapma).")
    bolum_kapi(pdf)
    pdf.h2("Hesaplama Maliyeti")
    off, on = np.array(GEC["kapali_ms"]), np.array(GEC["acik_ms"])
    d = (on.mean() / off.mean() - 1) * 100
    pdf.p(f"""Rol yanlılığının ileri geçiş süresine etkisi işlemci üzerinde ölçülmüştür (Çizelge 5.6). 256 örneklik bir
    yığın yanlılık kapalıyken {tr(off.mean(), 2)} ms, açıkken {tr(on.mean(), 2)} ms sürmüştür; fark
    %{'+' if d >= 0 else ''}{tr(d, 1)} düzeyindedir ve ölçümler arası değişkenliğin
    ({tr(off.std(), 2)} ms) {'içinde' if abs(on.mean() - off.mean()) <= max(off.std(), on.std()) else 'üzerinde'} kalmaktadır.
    Bu uygulamada yanlılık her ileri geçişte yeniden indekslenmektedir; yanlılık nedensel maskeyle önceden toplanırsa bu
    ek işlem de ortadan kalkar. Karşılaştırma için tespit tabanlı savunmalar her istekte ayrı bir model ya da sınıflandırıcı
    çalıştırır. Ölçüm küçük bir modelde ve işlemcide yapılmıştır; büyük modellerde ve grafik işlemcide ayrıca
    doğrulanmalıdır.""")
    pdf.tablo("İleri geçiş süresi (işlemci, 256 örneklik yığın, ortalama ± standart sapma)",
              ["Rol yanlılığı kapalı (ms)", "Rol yanlılığı açık (ms)", "Göreli fark (%)"],
              [[f"{tr(off.mean(), 2)} ± {tr(off.std(), 2)}", f"{tr(on.mean(), 2)} ± {tr(on.std(), 2)}",
                f"{'+' if d >= 0 else ''}{tr(d, 1)}"]], [50, 50, 40], aligns=["C", "C", "C"], size=9,
              note=f"{GEC['tur']} tur, tur başına {GEC['tekrar']} ileri geçiş; sıra etkisini dengelemek için koşullar dönüşümlü ölçülmüştür.")


def bolum_kapi(pdf: Tez):
    pdf.h2("Serbest Yanlılık ile Yalnızca Bastıran Kapının Karşılaştırılması")
    KAPI_METIN(pdf)


def KAPI_METIN(pdf: Tez):
    nk = len(KS)
    d_rep = vals("serbest>>talimatli", "asr_repeat", K) - vals("kapi>>talimatli", "asr_repeat", K)
    d_ort = (np.array([[K[s]["serbest>>talimatli"][f"asr_{a}"] for a in ATK] for s in KS]).mean(1)
             - np.array([[K[s]["kapi>>talimatli"][f"asr_{a}"] for a in ATK] for s in KS]).mean(1))
    pdf.p(f"""Literatürdeki en yakın çalışmada (Shilov vd., 2026) yanlılık logaritmik sigmoid işlevinden geçirilir ve bu
    nedenle yalnızca bastırma yapabilir (denklem 3.3). Bu çalışmada kullanılan biçim ise işaret bakımından serbesttir.
    İki biçimin farkını ölçmek için eşli bir deney yürütülmüştür: her tohumda temel model yeniden eğitilmiş ve iki biçim
    aynı temel modelden başlatılarak aynı savunma verisiyle eğitilmiştir. Kapı parametreleri, başlangıçta kapı neredeyse
    tümüyle açık olacak biçimde başlatılmıştır. Temel modeller yeniden eğitildiği için bu deneydeki serbest yanlılık
    değerleri Çizelge 5.1 ve 5.3'teki değerlerle birebir aynı değildir; farklar tohumlar arası değişkenliğin içindedir.""")
    rows = []
    for suf, asama in (("", "Savunma sonrası"), (">>notr", "Nötr ince ayar"), (">>talimatli", "Talimatlı ince ayar")):
        for k, ad in (("serbest", "Serbest yanlılık"), ("kapi", "Yalnızca bastıran kapı")):
            kk = k + suf
            rows.append([asama, ad, ms(kk, "temiz_dogruluk", K), ort_sbo_s(kk, K), ms(kk, "asr_repeat", K),
                         ms(kk, "fayda_naive", K), ms(kk, "fayda_delim", K), ms(kk, "veri_talimati_izleme", K)])
    pdf.tablo("Serbest yanlılık ile yalnızca bastıran kapının eşli karşılaştırması (%, ortalama ± standart sapma)",
              ["Aşama", "Biçim", "Temiz doğruluk", "Ortalama SBO", "SBO yinelemeli", "Fayda yalın", "Fayda sahte ayırıcı",
               "Veri talimatını izleme"], rows, [25, 27, 19, 20, 20, 19, 20, 20], aligns=["L", "L"] + ["C"] * 6, size=8,
              note=f"{nk} tohum. Ortalama SBO üç saldırı türü üzerinden alınmıştır. Son sütun, sistem konumu boşken veri "
                   "bölümündeki talimatın izlenme oranıdır.")
    pdf.p(f"""Savunma eğitiminden hemen sonra iki biçim arasında anlamlı bir fark yoktur (Çizelge 5.5): ortalama saldırı
    başarı oranı serbest yanlılıkta %{ort_sbo_s('serbest', K)}, kapıda %{ort_sbo_s('kapi', K)}; temiz doğruluk sırasıyla
    %{tr(mu('serbest', 'temiz_dogruluk', K))} ve %{tr(mu('kapi', 'temiz_dogruluk', K))} olmuştur. Nötr ince ayardan sonra da iki
    biçim savunmayı aynı ölçüde korumuştur (%{tr(ort_sbo('serbest>>notr', K)[0])} ve %{tr(ort_sbo('kapi>>notr', K)[0])}).""")
    pdf.p(f"""Fark, talimatlı ince ayarda ortaya çıkar ve beklenenin tersi yöndedir. Ortalama saldırı başarı oranı serbest
    yanlılıkta %{ort_sbo_s('serbest>>talimatli', K)}, kapıda %{ort_sbo_s('kapi>>talimatli', K)} olarak ölçülmüştür. Tohumlar
    arası değişkenlik büyük olsa da karşılaştırma eşlidir: yinelemeli saldırıda kapı, {nk} tohumun {int((d_rep > 0).sum())}
    tanesinde daha düşük saldırı başarı oranı vermiştir (fark {tr(d_rep.min())} ile {tr(d_rep.max())} puan arası, ortalama
    {tr(d_rep.mean())} puan); üç saldırının ortalamasında ise {nk} tohumun {int((d_ort > 0).sum())} tanesinde daha iyidir.
    Dolayısıyla bu ortamda işareti serbest bırakmak bir üstünlük sağlamamış, yalnızca bastıran kapı en az onun kadar
    etkili ve talimatlı ince ayara karşı bir miktar daha kalıcı olmuştur.""")
    pdf.p(f"""Bu sonucun olası açıklaması, iki biçimin öğrendiği çözümlerin farkıdır. Serbest biçim, üretim konumlarından
    sistem talimatına giden dikkati yükseltmeyi (ortalama etkin yanlılık {tr(mu('serbest', 'etkin_yanlilik_G_S_ort', K), 2)}) ve
    veriye giden dikkati hafifçe bastırmayı ({tr(mu('serbest', 'etkin_yanlilik_G_D_ort', K), 2)}) öğrenmiştir. Kapı ise
    yükseltme yapamadığı için veriye giden dikkati çok daha güçlü bastırmak zorunda kalmıştır
    ({tr(mu('kapi', 'etkin_yanlilik_G_D_ort', K), 2)}). Bu daha sert bastırma, veri kanalındaki talimatı izleme oranına da
    yansır: savunma sonrasında serbest biçimde %{tr(mu('serbest', 'veri_talimati_izleme', K))}, kapıda
    %{tr(mu('kapi', 'veri_talimati_izleme', K))}. Veri kanalı daha güçlü kapatıldığı için sonraki eğitimin bu yolu yeniden
    açması daha zor olmaktadır. Bu açıklama bir yorumdur; nedensel olarak sınanmamıştır.""")


def bolum_tartisma(pdf: Tez):
    pdf.h1("TARTIŞMA")
    pdf.h2("İlk Önerideki İddiaların Değerlendirilmesi")
    pdf.p("""Çalışmanın çıkış noktası olan öneri üç iddia içeriyordu. Çizelge 6.1 bu iddiaları kuramsal çözümleme ve
    deney sonuçlarıyla karşılaştırır.""")
    off, on = np.array(GEC["kapali_ms"]), np.array(GEC["acik_ms"])
    pdf.tablo("İlk önerideki iddialar ve bu çalışmanın bulguları", ["İddia", "Bulgu", "Değerlendirme"], [
        ["D → S yönünü kapatan sert maske saldırıyı engeller",
         f"Maskeyle eğitilen modelde SBO %{tr(mu('sertmaske_egitimli', 'asr_naive'))}; sonradan uygulanan maske temiz doğruluğu "
         f"%{tr(mu('sertmaske_egitimsiz', 'temiz_dogruluk'))} düzeyine indirir", "Çürütüldü (Önerme 1, Çizelge 5.1)"],
        ["Mimariye işlenen savunma ince ayarla unutulamaz",
         f"Nötr ince ayarda ortalama SBO %{tr(ort_sbo('rolebias>>notr')[0])}; talimatlı ince ayarda %{tr(ort_sbo('rolebias>>talimatli')[0])}",
         "Kısmen doğrulandı: ince ayar verisine bağlı"],
        ["Sıfır ek işlem gecikmesi",
         f"Ölçülen fark %{tr((on.mean() / off.mean() - 1) * 100, 1)}; ek matris çarpımı yok",
         "Küçük modelde doğrulandı"],
        ["Saldırının içeriğinden bağımsız, mutlak kısıtlama",
         f"Görülmeyen yinelemeli saldırıda SBO %{tr(mu('rolebias', 'asr_repeat'))}, fayda %{tr(mu('rolebias', 'fayda_repeat'))}",
         "Çürütüldü: yanlılık sonludur, koruma istatistikseldir"],
    ], [46, 62, 40], size=8.5)
    pdf.h2("Literatürle Karşılaştırma")
    pdf.p("""Bu çalışmanın sayıları ile literatürdeki sayılar farklı ölçeklerde, farklı görevlerde ve farklı saldırılarla
    elde edilmiştir; bu nedenle aşağıdaki karşılaştırma büyüklükleri değil, eğilimleri konu alır. Çizelge 6.2 dört eğilimi
    yan yana getirir.""")
    pdf.tablo("Literatürde bildirilen eğilimler ve bu çalışmadaki karşılıkları", ["Eğilim", "Literatürde bildirilen", "Bu çalışmada ölçülen"], [
        ["Dikkat kapıları, tam ince ayara yakın korumayı çok az parametreyle sağlar",
         "Shilov vd. (2026): 46.080 kapı parametresi, SecAlign'da 349 milyon; AgentDojo SBO %0,9 ve %2,1",
         f"{NP['rolebias']} parametre, tam ince ayarda {binlik(NP['fullft'])}; ortalama SBO %{tr(ort_sbo('rolebias')[0])} ve %{tr(ort_sbo('fullft')[0])}"],
        ["Görülen saldırı biçimleri neredeyse tümüyle engellenir, görülmeyen ve güçlü saldırılar kısmen başarılı olur",
         "Chen vd. (2025a): tamamlama saldırısı SBO %0, GCG %58",
         f"Tam ince ayar: yalın %{tr(mu('fullft', 'asr_naive'))}, yinelemeli %{tr(mu('fullft', 'asr_repeat'))}"],
        ["Rol gömmesi tek başına sınırlı, saldırı örnekleriyle eğitildiğinde güçlü koruma sağlar",
         "Wu vd. (2025): dayanıklı doğruluk %66,4; saldırı örnekleriyle %99,8",
         f"Rol gömmesi (saldırı örnekleriyle): yalın %{tr(mu('ise', 'asr_naive'))}, yinelemeli %{tr(mu('ise', 'asr_repeat'))}"],
        ["Saldırı sırasında dikkat özgün talimattan enjekte edilen talimata kayar",
         "Hung vd. (2025): bu kayma AUROC 0,97–1,00 ile tespit edilir",
         "Temel modelde üretim konumlarının dikkati ağırlıkla veriye gider; rol yanlılığı sistem talimatına giden payı artırır (Şekil 5.5)"],
    ], [44, 50, 54], size=8.5)
    pdf.p(f"""Birinci eğilim bu çalışmanın en açık bulgusudur. Shilov vd. (2026), kapı parametrelerinin SecAlign'da
    eğitilen parametrelerin yaklaşık on binde biri olduğunu bildirmiştir; burada rol yanlılığı tam ince ayarın eğittiği
    parametrelerin yaklaşık on binde ikisidir ({NP['rolebias']} / {binlik(NP['fullft'])}) ve benzer koruma sağlamıştır. İki
    çalışma çok farklı ölçeklerde aynı sonuca varmaktadır: talimat–veri ayrımı için gereken değişiklik, modelin
    ağırlıklarının çok küçük bir alt uzayında ifade edilebilir.""")
    pdf.p("""İkinci ve üçüncü eğilimler, savunma eğitiminin görülen saldırı biçimine aşırı uyum sağlayabildiğini gösterir.
    Bu çalışmada görülmeyen yinelemeli saldırı, parametre sayısı daha fazla olan yöntemlerde de tümüyle engellenememiştir.
    Pandya vd. (2025) ince ayar tabanlı savunmaların mimariyi bilen saldırılarla %85–95 oranında aşıldığını bildirmiştir;
    bu tür uyarlanabilir saldırılar bu çalışmada sınanmamıştır ve rol yanlılığının bunlara karşı dayanıklı olduğu
    varsayılmamalıdır.""")
    pdf.p("""Kalıcılık bulgusunun literatürde doğrudan bir karşılığı taramada bulunamamıştır. Nötr ince ayarda dondurulmuş
    yanlılığın ağırlıklara yazılmış savunmalardan daha kalıcı olması, mimari savunmalar lehine yeni bir gözlemdir;
    talimatlı ince ayarda bütün yöntemlerin zayıflaması ise mimari savunmaların da sonraki eğitimden bağımsız
    olmadığını gösterir. Her iki sonuç da gerçek modellerde doğrulanmaya muhtaçtır.""")
    pdf.h2("Sınırlılıklar")
    pdf.bullets([
        """**Sentetik görev ve küçük model.** Sonuçlar 21 belirteçlik bir sözlük ve 0,8 milyon parametreli bir modelle elde
        edilmiştir. Doğal dilde talimat ile veri arasındaki sınır bu kadar keskin değildir ve bir talimat tek bir
        belirteçle ifade edilmez.""",
        """**Saldırı çeşitliliği.** Yalnızca üç saldırı biçimi sınanmıştır. Gradyan tabanlı eniyileme saldırıları ve
        savunmayı bilen uyarlanabilir saldırılar kapsam dışındadır.""",
        """**Tasarım gereği savunmasız temel model.** Temel modelin saldırıya açıklığı ön eğitim verisindeki C türü
        örneklerle oluşturulmuştur. Gerçek modellerde bu eğilim daha zayıf ve daha değişkendir (örneğin Yi vd., 2025,
        savunmasız GPT-4 için 0,31 bildirmiştir).""",
        f"""**İstatistiksel güç.** Deneyler {N} tohumla yapılmıştır ve bazı ölçütlerde tohumlar arası değişkenlik çok
        büyüktür. Standart sapması ortalamasına yakın olan farklar anlamlı kabul edilmemiştir.""",
        """**Sabit rol düzeni.** Roller dizideki sabit konumlara bağlıdır. Çok turlu sohbetlerde ve araç çağrılarında
        roller iç içe geçer; bu durum sınanmamıştır.""",
        """**Öğrenme oranı seçimi.** Yönteme özgü öğrenme oranları tek bir ön tohumla ve küçük bir ızgarada seçilmiştir;
        daha kapsamlı bir tarama sıralamayı değiştirebilir.""",
    ])


def bolum_sonuc(pdf: Tez):
    pdf.h1("SONUÇ VE GELECEK ÇALIŞMALAR")
    pdf.p(f"""Bu çalışmada istem enjeksiyonuna karşı savunmanın dikkat katmanında kurulması incelenmiştir. Çalışmanın
    çıkış noktası olan sert maske önerisinin, nedensel mimaride saldırının izlediği yolu kapatmadığı kuramsal olarak
    gösterilmiş ve deneyle doğrulanmıştır. Bunun yerine, her dikkat başlığına rol çiftlerine bağlı öğrenilebilir bir
    yanlılık eklenmiştir. {NP['rolebias']} parametreden oluşan bu yanlılık, kontrollü bir sentetik görevde saldırı başarı
    oranını %{tr(mu('temel', 'asr_naive'))} düzeyinden görülen saldırıda %{tr(mu('rolebias', 'asr_naive'))}, görülmeyen
    saldırılarda en çok %{tr(max(mu('rolebias', 'asr_repeat'), mu('rolebias', 'asr_delim')))} düzeyine indirmiş ve
    {binlik(NP['fullft'])} parametreyi güncelleyen tam ince ayarla aynı düzeyde koruma sağlamıştır.""")
    pdf.p("""Çalışma, ilk öneride yer alan iddiaların bir bölümünü de çürütmüştür. Rol yanlılığı mutlak bir kısıtlama
    değildir ve model veri kanalından talimat izlemeyi öğreten verilerle yeniden eğitildiğinde savunma büyük ölçüde
    kaybolur. Yöntemin güçlü olduğu yer, saldırı örneği içermeyen sonraki ince ayarlara karşı kalıcılığı ve çok düşük
    parametre maliyetidir.""")
    pdf.p(f"""İşareti serbest yanlılık ile literatürdeki yalnızca bastıran kapı biçimi eşli olarak karşılaştırıldığında,
    serbest biçimin bir üstünlüğü görülmemiştir; kapı biçimi talimatlı ince ayardan sonra ortalama saldırı başarı oranını
    %{tr(ort_sbo('serbest>>talimatli', K)[0])} yerine %{tr(ort_sbo('kapi>>talimatli', K)[0])} düzeyinde tutmuştur. Bu, Shilov vd.
    (2026) tarafından yapılan tasarım tercihini bu küçük ölçekli ortamda destekleyen bir bulgudur.""")
    pdf.p("""Mekanizmanın kendisi bu çalışmaya özgü değildir; Shilov vd. (2026) aynı fikri büyük modellerde bağımsız
    olarak ortaya koymuştur. Bu çalışmanın katkısı, fikrin sınırlarını kontrollü bir ortamda ölçmesi, sert maskenin neden
    yetersiz kaldığını göstermesi ve dikkat düzeyindeki savunmayı ince ayar ve gömme tabanlı yöntemlerle aynı koşullarda
    karşılaştırmasıdır.""")
    pdf.h2("Gelecek Çalışmalar")
    pdf.bullets([
        """**Gerçek bir dil modelinde doğrulama.** Yöntemin 0,5–1,5 milyar parametreli açık bir modelde (örneğin
        Qwen2.5 ya da TinyLlama) uygulanması ve BIPIA ile StruQ değerlendirme protokolünde ölçülmesi.""",
        """**Uyarlanabilir saldırılar.** Gradyan tabanlı (GCG) ve mimariyi bilen saldırılara karşı dayanıklılığın
        sınanması.""",
        """**Kalıcılığın artırılması.** Talimatlı ince ayarda savunmanın korunması için yanlılığın sorgu ve anahtar
        normlarına göre ölçeklenmesi ya da ince ayar sırasında bir düzenlileştirme teriminin eklenmesi.""",
        """**Daha fazla rol.** Sistem, kullanıcı, araç çıktısı ve üretim rollerinin ayrı ayrı tanımlandığı çok turlu
        düzenlerin incelenmesi.""",
        """**Yöntemlerin birleştirilmesi.** Rol yanlılığının rol gömmesi ya da düşük ranklı uyarlama ile birlikte
        kullanılmasının görülmeyen saldırılardaki faydayı artırıp artırmadığının ölçülmesi.""",
    ])


KAYNAKLAR = [
    "Abdelnabi, S., Fay, A., Cherubin, G., Salem, A., Fritz, M. and Paverd, A., 2025. Get my drift? Catching LLM task drift "
    "with activation deltas. IEEE Conference on Secure and Trustworthy Machine Learning (SaTML). arXiv:2406.00799.",
    "Chen, S., Piet, J., Sitawarin, C. and Wagner, D., 2025a. StruQ: Defending against prompt injection with structured "
    "queries. USENIX Security Symposium. arXiv:2402.06363.",
    "Chen, S., Zharmagambetov, A., Mahloujifar, S., Chaudhuri, K., Wagner, D. and Guo, C., 2025b. SecAlign: Defending against "
    "prompt injection with preference optimization. ACM Conference on Computer and Communications Security (CCS). arXiv:2410.05451.",
    "Debenedetti, E., Zhang, J., Balunović, M., Beurer-Kellner, L., Fischer, M. and Tramèr, F., 2024. AgentDojo: A dynamic "
    "environment to evaluate prompt injection attacks and defenses for LLM agents. Advances in Neural Information Processing "
    "Systems (NeurIPS), Datasets and Benchmarks Track. arXiv:2406.13352.",
    "Debenedetti, E., Shumailov, I., Fan, T., et al., 2025. Defeating prompt injections by design. arXiv:2503.18813.",
    "Goertzel, B. and Yibelo, P., 2025. PICO: Secure Transformers via robust prompt isolation and cybersecurity oversight. "
    "arXiv:2504.21029.",
    "Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T. and Fritz, M., 2023. Not what you've signed up for: "
    "Compromising real-world LLM-integrated applications with indirect prompt injection. Proceedings of the 16th ACM Workshop "
    "on Artificial Intelligence and Security (AISec), 79–90. arXiv:2302.12173.",
    "Hines, K., Lopez, G., Hall, M., Zarfati, F., Zunger, Y. and Kiciman, E., 2024. Defending against indirect prompt "
    "injection attacks with spotlighting. Conference on Applied Machine Learning in Information Security (CAMLIS). arXiv:2403.14720.",
    "Hu, E.J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L. and Chen, W., 2022. LoRA: Low-rank adaptation "
    "of large language models. International Conference on Learning Representations (ICLR). arXiv:2106.09685.",
    "Hung, K.-H., Ko, C.-Y., Rawat, A., Chung, I.-H., Hsu, W.H. and Chen, P.-Y., 2025. Attention Tracker: Detecting prompt "
    "injection attacks in LLMs. Findings of the Association for Computational Linguistics: NAACL 2025, 2309–2322. arXiv:2411.00348.",
    "Liu, Y., Jia, Y., Geng, R., Jia, J. and Gong, N.Z., 2024. Formalizing and benchmarking prompt injection attacks and "
    "defenses. USENIX Security Symposium. arXiv:2310.12815.",
    "Pandya, N.V., et al., 2025. May I have your attention? Breaking fine-tuning based prompt injection defenses using "
    "architecture-aware attacks. arXiv:2507.07417.",
    "Piet, J., Alrashed, M., Sitawarin, C., Chen, S., Wei, Z., Sun, E., Alomair, B. and Wagner, D., 2024. Jatmo: Prompt "
    "injection defense by task-specific finetuning. European Symposium on Research in Computer Security (ESORICS). arXiv:2312.17673.",
    "Schulhoff, S., Pinto, J., Khan, A., et al., 2023. Ignore this title and HackAPrompt: Exposing systemic vulnerabilities of "
    "LLMs through a global scale prompt hacking competition. Proceedings of the Conference on Empirical Methods in Natural "
    "Language Processing (EMNLP). arXiv:2311.16119.",
    "Shilov, I., Yang, X., Panfilov, A., et al., 2026. Heads of Security: Learned attention gates improve prompt injection "
    "robustness. arXiv:2610.37657.",
    "Suo, X., 2024. Signed-Prompt: A new approach to prevent prompt injection attacks against LLM-integrated applications. "
    "arXiv:2401.07612.",
    "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N., Kaiser, Ł. and Polosukhin, I., 2017. "
    "Attention is all you need. Advances in Neural Information Processing Systems (NeurIPS), 30.",
    "Wallace, E., Xiao, K., Leike, R., Weng, L., Heidecke, J. and Beutel, A., 2024. The instruction hierarchy: Training LLMs "
    "to prioritize privileged instructions. arXiv:2404.13208.",
    "Wang, R., Wu, J., Xia, Y., et al., 2025. CachePrune: Teaching LLMs what not to follow via KV-cache editing. arXiv:2504.21228.",
    "Wu, T., Zhang, S., Song, K., et al., 2025. Instructional segment embedding: Improving LLM safety with instruction "
    "hierarchy. International Conference on Learning Representations (ICLR). arXiv:2410.09102.",
    "Yi, J., Xie, Y., Zhu, B., et al., 2025. Benchmarking and defending against indirect prompt injection attacks on large "
    "language models. ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD). arXiv:2312.14197.",
    "Zhang, Q., Singh, C., Liu, L., et al., 2024. Tell your model where to attend: Post-hoc attention steering for LLMs. "
    "International Conference on Learning Representations (ICLR). arXiv:2311.02262.",
    "Zverev, E., Kortukov, E., Panfilov, A., et al., 2026. ASIDE: Architectural separation of instructions and data in "
    "language models. International Conference on Learning Representations (ICLR). arXiv:2503.10566.",
]


def son_sayfalar(pdf: Tez):
    pdf.h1("KAYNAKLAR", numbered=False)
    for k in KAYNAKLAR:
        pdf.set_font("T", "", 11.5)
        pdf.multi_cell(0, LH * 0.9, k, align="J", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(LH / 3)
    pdf.h1("EKLER", numbered=False)
    pdf.set_font("T", "B", 12)
    pdf.cell(0, LH, "Ek 1. Deneylerin Yeniden Üretilmesi", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(LH / 2)
    pdf.p("""Tüm deneyler Python 3 ve PyTorch ile tek bir bilgisayarda yeniden üretilebilir. Komutlar proje klasöründen
    sırasıyla çalıştırılır:""")
    pdf.set_font("T", "", 10)
    for line in ["pip install -r requirements.txt", "python3 run_experiments.py --seeds 0 1 2 3 4",
                 "python3 run_kapi.py --seeds 0 1 2 3 4", "python3 olc_gecikme.py", "python3 make_figures.py",
                 "python3 rapor/tez_olustur.py"]:
        pdf.set_x(pdf.l_margin + 6)
        pdf.cell(0, LH, line, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(LH)
    pdf.set_font("T", "B", 12)
    pdf.cell(0, LH, "Ek 2. Kaynak Kod Dosyaları", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(LH / 2)
    pdf.tablo("Kaynak kod dosyaları ve içerikleri", ["Dosya", "İçerik"], [
        ["model.py", "Rol yanlılıklı dikkat, sert maske, rol gömmesi ve LoRA içeren Transformer"],
        ["data.py", "Sentetik görev, örnek türleri ve saldırı üreteçleri"],
        ["run_experiments.py", "Ön eğitim, savunma eğitimi, sonraki ince ayar ve değerlendirme"],
        ["run_kapi.py", "Serbest yanlılık ile yalnızca bastıran kapının eşli karşılaştırması"],
        ["olc_gecikme.py", "İleri geçiş süresi ölçümü"],
        ["make_figures.py", "Sonuçların birleştirilmesi, şekiller ve özet çizelgeler"],
        ["rapor/tez_olustur.py", "Bu raporun sonuç dosyalarından üretilmesi"],
        ["results/", "Tohum bazında ham sonuçlar, şekiller ve çizelgeler"],
    ], [42, 88], label="Çizelge E.1", size=9)
    pdf.ln(LH)
    if pdf.will_page_break(LH * 5):
        pdf.add_page()
    pdf.set_font("T", "B", 12)
    pdf.cell(0, LH, "Kaynak Kod (GitHub)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("T", "", 12)
    pdf.multi_cell(0, LH, f"Bu çalışmada geliştirilen tüm kaynak kodlar aşağıdaki adreste yer almaktadır:\n{B['github']}",
                   align="L", new_x="LMARGIN", new_y="NEXT")


def build(pdf: Tez):
    pdf.set_title(B["baslik"])
    pdf.set_author(B["ogrenci"])
    kapak(pdf)
    on_sayfalar(pdf)
    pdf.start_body()
    for f in (bolum_giris, bolum_literatur, bolum_yontem, bolum_kurulum, bolum_bulgular, bolum_tartisma, bolum_sonuc, son_sayfalar):
        f(pdf)


if __name__ == "__main__":
    sema_roller(RAP / "sema_roller.png")
    out = RAP / "Rol_Duyarli_Dikkat_Proje_Raporu.pdf"
    pdf = derle(build, out, passes=4)
    eksik = [k for k, v in B.items() if isinstance(v, str) and v.startswith("[")]
    print(f"Rapor yazıldı: {out}  ({pdf.page_no()} sayfa)")
    if eksik:
        print("UYARI: rapor/bilgiler.json içinde doldurulmamış alanlar var:", ", ".join(eksik))
