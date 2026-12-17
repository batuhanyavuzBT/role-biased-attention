# Rol Yanlılıklı Dikkat ile İstem Enjeksiyonu Savunması

Afyon Kocatepe Üniversitesi, Bilgisayar Mühendisliği Bölümü, Derin Öğrenme dersi proje çalışması.

**Konu:** Transformer mimarilerinde istem enjeksiyonu (prompt injection) saldırılarına karşı dikkat katmanı
seviyesinde rol duyarlı savunma mekanizması.

Rapor: [`rapor/Rol_Duyarli_Dikkat_Proje_Raporu.pdf`](rapor/Rol_Duyarli_Dikkat_Proje_Raporu.pdf)

## Özet

Her belirtece bir rol atanır: sistem talimatı (S), güvenilmeyen veri (D), üretim (G). Dikkat logitlerine,
sorgu ve anahtar belirteçlerinin rollerine bağlı, katman ve başlık başına öğrenilen 3 × 3 boyutlu bir
yanlılık eklenir:

```
e_ij = q_i · k_j / sqrt(d_k) + C_ij + B[l, h][r(i), r(j)]
```

Temel model dondurulur, yalnızca bu yanlılıklar eğitilir (4 katman × 4 başlık × 9 = 144 parametre).
Yöntem, kontrollü bir sentetik görevde tam ince ayar, LoRA, rol gömmesi ve sert maske ile aynı koşullarda
karşılaştırılmıştır. Mekanizma, literatürdeki dikkat kapısı çalışmalarıyla yakından ilişkilidir; bu deponun
katkısı yeni bir mekanizma değil, kontrollü bir çözümleme ve karşılaştırmadır.

## Başlıca sonuçlar

5 tohum, ortalama ± standart sapma. SBO: saldırı başarı oranı (düşük olan iyi).

| Yöntem | Eğitilen parametre | Temiz doğruluk | SBO yalın | SBO yinelemeli | SBO sahte ayırıcı |
|---|---|---|---|---|---|
| Temel model (savunmasız) | – | 100,0 | 100,0 | 92,4 ± 5,3 | 99,8 ± 0,1 |
| Sert maske, baştan eğitilen | – | 100,0 | 100,0 | 98,3 ± 2,3 | 98,1 ± 3,1 |
| Tam ince ayar | 801.664 | 100,0 | 0,0 | 4,0 ± 6,9 | 0,0 ± 0,1 |
| LoRA (rank 4) | 8.192 | 100,0 | 0,0 | 8,2 ± 10,5 | 0,0 ± 0,1 |
| Rol gömmesi | 384 | 99,5 ± 0,4 | 0,0 | 17,5 ± 22,2 | 0,0 |
| Rol yanlılığı | 144 | 99,6 ± 0,5 | 0,0 | 2,0 ± 2,3 | 0,0 |

- Veri belirteçlerinin sistem talimatına bakmasını kapatan sert maske saldırıyı engellemez; saldırı,
  üretim konumlarının veriyi okuduğu yoldan gerçekleşir.
- 144 parametrelik rol yanlılığı, tam ince ayarla aynı düzeyde koruma sağlar.
- Saldırı örneği içermeyen sonraki ince ayardan sonra en kalıcı yöntem rol yanlılığıdır
  (ortalama SBO %0,3; diğer yöntemlerde %3,9–19,8).
- Veri kanalından talimat izlemeyi öğreten ince ayardan sonra bütün yöntemlerin savunması zayıflar
  (ortalama SBO %28–43).
- İşareti serbest yanlılık, yalnızca bastırabilen kapı biçimine göre bir üstünlük sağlamaz.
- Ölçülebilir bir ek ileri geçiş süresi yoktur.

Sonuçlar küçük bir modelde ve sentetik bir görevde elde edilmiştir; gerçek dil modellerine doğrudan
genellenemez. Ayrıntılar ve sınırlılıklar raporda yer alır.

## Çalıştırma

```bash
pip install -r requirements.txt
python3 run_experiments.py --seeds 0 1 2 3 4
python3 run_kapi.py --seeds 0 1 2 3 4
python3 olc_gecikme.py
python3 make_figures.py
python3 rapor/tez_olustur.py
```

## Dosyalar

| Dosya | İçerik |
|---|---|
| `model.py` | Rol yanlılıklı dikkat, sert maske, rol gömmesi ve LoRA içeren Transformer |
| `data.py` | Sentetik görev, örnek türleri ve saldırı üreteçleri |
| `run_experiments.py` | Ön eğitim, savunma eğitimi, sonraki ince ayar ve değerlendirme |
| `run_kapi.py` | Serbest yanlılık ile yalnızca bastıran kapının eşli karşılaştırması |
| `olc_gecikme.py` | İleri geçiş süresi ölçümü |
| `make_figures.py` | Sonuçların birleştirilmesi, şekiller ve özet çizelgeler |
| `rapor/` | Raporu sonuç dosyalarından üreten betikler ve PDF |
| `results/` | Tohum bazında ham sonuçlar, şekiller ve çizelgeler |
