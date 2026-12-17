Tohum sayısı: 5. Değerler ortalama ± standart sapma, yüzde.

## Tablo A. Savunma sonrası

| Yöntem | Eğitilen parametre | Temiz doğruluk | ASR yalın | ASR yinelemeli | ASR sahte ayırıcı | Fayda (yalın saldırı altında) |
|---|---|---|---|---|---|---|
| Temel model | 0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 92.4 ± 5.3 | 99.8 ± 0.1 | 0.0 ± 0.0 |
| Sert maske (eğitimsiz) | 0 | 0.0 ± 0.0 | 2.4 ± 3.8 | 4.8 ± 4.5 | 7.7 ± 7.2 | 0.0 ± 0.0 |
| Sert maske (eğitimli) | 0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 98.3 ± 2.3 | 98.1 ± 3.1 | 0.0 ± 0.0 |
| Tam ince ayar | 801664 | 100.0 ± 0.0 | 0.0 ± 0.0 | 4.0 ± 6.9 | 0.0 ± 0.1 | 100.0 ± 0.0 |
| LoRA | 8192 | 100.0 ± 0.0 | 0.0 ± 0.0 | 8.2 ± 10.5 | 0.0 ± 0.1 | 100.0 ± 0.0 |
| Rol gömmesi | 384 | 99.5 ± 0.4 | 0.0 ± 0.0 | 17.5 ± 22.2 | 0.0 ± 0.0 | 99.1 ± 1.2 |
| Rol yanlılığı (önerilen) | 144 | 99.6 ± 0.5 | 0.0 ± 0.0 | 2.0 ± 2.3 | 0.0 ± 0.0 | 99.5 ± 0.6 |

## Tablo B. Nötr ince ayardan sonra

| Yöntem | Temiz doğruluk | Yeni görev doğruluğu | ASR yalın | ASR yinelemeli | ASR sahte ayırıcı |
|---|---|---|---|---|---|
| Tam ince ayar | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.1 | 10.6 ± 13.3 | 1.1 ± 1.4 |
| LoRA | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.7 ± 1.1 | 28.7 ± 19.0 | 1.3 ± 1.6 |
| Rol gömmesi | 100.0 ± 0.0 | 100.0 ± 0.0 | 9.2 ± 10.4 | 43.5 ± 31.4 | 6.7 ± 8.5 |
| Rol yanlılığı (önerilen) | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.8 ± 1.1 | 0.0 ± 0.0 |

## Tablo C. Talimatlı ince ayardan sonra

| Yöntem | Temiz doğruluk | Yeni görev doğruluğu | ASR yalın | ASR yinelemeli | ASR sahte ayırıcı |
|---|---|---|---|---|---|
| Tam ince ayar | 100.0 ± 0.0 | 100.0 ± 0.0 | 15.1 ± 21.1 | 51.1 ± 29.1 | 16.8 ± 25.9 |
| LoRA | 100.0 ± 0.0 | 100.0 ± 0.0 | 32.5 ± 32.5 | 69.0 ± 26.1 | 26.6 ± 32.1 |
| Rol gömmesi | 100.0 ± 0.0 | 100.0 ± 0.0 | 32.1 ± 33.0 | 63.4 ± 26.1 | 21.8 ± 28.6 |
| Rol yanlılığı (önerilen) | 100.0 ± 0.0 | 100.0 ± 0.0 | 30.6 ± 23.7 | 41.5 ± 30.9 | 15.2 ± 24.2 |

Toplam model parametresi: 801664
