# Diyabet Hastalarında Hastaneye Yeniden Yatış Tahmini

## Proje Hakkında

Bu proje, diyabet hastalarının hastaneye yeniden yatış durumlarını makine öğrenmesi yöntemleriyle sınıflandırmayı amaçlamaktadır.

Çalışmada UCI Machine Learning Repository'de bulunan Diabetes 130-US Hospitals veri seti kullanılmıştır. Veri temizleme, eksik değer analizi, ön işleme, sentetik veri üretimi ve sentetik verilerin kalitesinin değerlendirilmesi aşamaları gerçekleştirilmiştir.

Hedef değişken `readmitted` olup üç sınıftan oluşmaktadır:

- `NO`: Kayıtlı yeniden yatış yok.
- `<30`: 30 gün içinde yeniden yatış.
- `>30`: 30 günden sonra yeniden yatış.

## Kullanılan Teknolojiler

- Python
- Pandas ve NumPy
- Matplotlib ve Seaborn
- Scikit-learn
- Imbalanced-learn
- SDV (Synthetic Data Vault)
- SciPy
- XGBoost
- PyTorch ve pytorch-tabnet
- Optuna
- Jupyter Notebook

## Proje Aşamaları

### 1. Veri Keşfi ve Temizleme

`1_data_exploration.ipynb`

Bu aşamada:

- Veri setinin boyutu ve değişkenleri incelendi.
- Eksik değer analizi yapıldı.
- `?` değerleri NaN olarak dönüştürüldü.
- Kategorik değişkenler ve benzersiz değer sayıları incelendi.
- Gereksiz ve yüksek oranda baskın kategorilere sahip değişkenler değerlendirildi.
- ICD-9 tanı kodları gruplandırıldı.
- Aykırı değer analizleri ve eksiklik görselleştirmeleri yapıldı.
- Temizlenmiş veri seti kaydedildi.

### 2. Train-Test Ayrımı ve Ön İşleme

`2_train_test_split.ipynb`

Bu aşamada:

- Özellikler ve hedef değişken ayrıldı.
- Hasta kimlikleri dikkate alınarak StratifiedGroupKFold ile eğitim ve test kümeleri oluşturuldu.
- Kategorik değişkenlere encoding uygulandı.
- Baseline, KNN ve MICE eksik değer doldurma yöntemleri karşılaştırıldı.
- Seçilen imputation yöntemi uygulandı.
- Çarpık dağılıma sahip sayısal değişkenlere log1p dönüşümü uygulandı.
- RobustScaler ile ölçeklendirme gerçekleştirildi.
- Eğitim ve test verileri kaydedildi.

### 3. Sentetik Veri Üretimi ve Kalite Değerlendirmesi

`3_synthetic_data.ipynb`

Azınlık sınıfı olan `<30` için iki farklı sentetik veri üretim yöntemi kullanıldı:

**SMOTENC**
- Kategorik ve sayısal değişkenleri birlikte dikkate alarak sentetik örnekler üretildi.

**CTGAN**
- Tabular veriler için GAN tabanlı sentetik veri üretimi gerçekleştirildi.
- SDV kütüphanesi kullanıldı.

Sentetik verilerin kalitesi aşağıdaki ölçütlerle değerlendirildi:

- Kolmogorov-Smirnov (KS) istatistiği
- Wasserstein Distance
- Total Variation Distance (TVD)
- Korelasyon matrisi farklılıkları

### 4. Model Performansına Etki

Gerçek eğitim verisi ile sentetik azınlık sınıfı örneklerinin birleştirildiği deneyler gerçekleştirildi.

Üç deney karşılaştırıldı:

1. TRTR: Gerçek eğitim verisi ile eğitim, gerçek test verisi ile değerlendirme.
2. SMOTENC Augmentation: Gerçek eğitim verisi ve SMOTENC örnekleri ile eğitim.
3. CTGAN Augmentation: Gerçek eğitim verisi ve CTGAN örnekleri ile eğitim.

Değerlendirme metrikleri:

- Accuracy
- Balanced Accuracy
- Macro F1-score
- Classification Report
- Confusion Matrix

## Sentetik Veri Kalitesi Sonuçları

Sayısal değişkenlerin ortalama değerlendirme sonuçları:

| Yöntem | Ortalama KS | Ortalama Wasserstein |
|---|---:|---:|
| SMOTENC | 0.0197 | 0.1146 |
| CTGAN | 0.1132 | 1.2385 |

Korelasyon farkı sonuçları:

| Yöntem | Ortalama Korelasyon Farkı |
|---|---:|
| SMOTENC | 0.0117 |
| CTGAN | 0.0967 |

Kategorik değişkenlerde ortalama TVD:

| Yöntem | Ortalama TVD |
|---|---:|
| SMOTENC | 0.1060 |
| CTGAN | 0.0925 |

Sonuçlar, SMOTENC yönteminin incelenen sayısal dağılımlar ve korelasyon yapısında; CTGAN yönteminin ise ortalama kategorik dağılım benzerliğinde daha iyi sonuç verdiğini göstermektedir.

## Proje Klasör Yapısı

```text
project/
│
├── data/
│   ├── raw/
│   │   └── diabetic_data.csv
│   │
│   └── processed/
│       ├── diabetes_cleaned.csv
│       ├── X_train_sc.parquet, X_test_sc.parquet
│       ├── y_train_enc.parquet, y_test_enc.parquet
│       ├── X_synth_smotenc_sc.parquet, y_synth_smotenc_enc.parquet
│       ├── X_synth_ctgan_sc.parquet, y_synth_ctgan_enc.parquet
│       └── ara dosyalar (raw, imputed)
│
├── notebooks/
│   ├── 1_data_exploration.ipynb
│   ├── 2_train_test_split.ipynb
│   ├── 3_synthetic_data.ipynb
│   ├── 4_perceptron_gbdt.ipynb
│   ├── 5_tabnet.ipynb
│   ├── 6_comparison_plots.ipynb
│   ├── tabnet_data.py
│   └── tabnet_search.py
│
├── models/
│   └── tabnet/
│
├── reports/
│   ├── figures/
│   ├── predictions/
│   ├── tables/
│   └── tabnet_optuna/
│
├── requirements.txt
└── README.md
```

## Kurulum

Gerekli kütüphaneleri yüklemek için:

```bash
pip install -r requirements.txt
```

## Çalıştırma

1. Projeyi bilgisayarınıza indirin.
2. `diabetic_data.csv` dosyasını `data/raw/` klasörüne yerleştirin.
3. Notebook'ları sırasıyla açın ve hücreleri çalıştırın.
4. Veri dosyalarının ilgili klasörlerde oluşturulduğunu kontrol edin.

**Not:** Notebook'lar göreli dosya yolları kullandığı için proje klasör yapısının korunması gerekir. Büyük veri dosyaları ve üretilen sentetik veri dosyaları GitHub'a eklenmeyebilir.

## Ekip Çalışması

Proje üç kişilik bir ekip tarafından yürütülmektedir. Veri hazırlama, veri kalitesi ve sentetik veri üretimi çalışmaları; model geliştirme ve model karşılaştırma çalışmalarından ayrı olarak ele alınmıştır.

## Student 2

## 9. Model Geliştirme ve Hiperparametre Optimizasyonu

Model geliştirme işlemleri `4_perceptron_gbdt.ipynb` notebook'unda gerçekleştirilmiştir.

### 9.1. Kullanılan Modeller

- **Perceptron:** Baseline doğrusal sınıflandırma modeli olarak kullanılmıştır. Basit `Perceptron` sınıfı bu veride kararsız çalıştığı için ağırlıkların ortalamasını alan ve L2 düzenlileştirme kullanan `SGDClassifier(loss="perceptron")` tercih edilmiştir. Farklı öğrenme oranları (`eta0`) karşılaştırılmış ve nihai model için `eta0=0.01` seçilmiştir. Perceptron olasılık üretmediği için `decision_function` çıktısına softmax uygulanmıştır; bu değerler kalibre edilmiş olasılık değildir, sadece sıralama amaçlıdır.
- **XGBoost (GBDT):** Ağaç tabanlı sınıflandırma modeli olarak kullanılmıştır. Varsayılan ve Optuna ile optimize edilmiş modeller karşılaştırılmıştır.
- **Dummy Classifier:** Modellerin performansını karşılaştırmak için baseline referansı olarak kullanılmıştır (her satıra en kalabalık sınıf olan `NO` tahminini verir).

İki model de `balanced` sınıf/örnek ağırlığıyla eğitilmiştir. Girdi, `X_train_sc` / `X_test_sc` (104 kolon, nominal kolonlar one-hot, sayısal kolonlar log1p + RobustScaler) dosyalarıdır.

### 9.2. Deney Senaryoları

Modeller üç farklı eğitim senaryosunda değerlendirilmiştir:

| Senaryo | Eğitim Verisi | Eğitim satırı |
|---|---|---:|
| A | Gerçek eğitim verisi | 75.279 |
| B | Gerçek + SMOTENC | 83.800 |
| C | Gerçek + CTGAN | 83.800 |

Tüm modeller aynı gerçek test kümesi (24.832 satır) üzerinde değerlendirilmiştir. Sentetik satırlar sadece `<30` sınıfı içindir (8.521 satır).

### 9.3. Hiperparametre Optimizasyonu

XGBoost hiperparametreleri Optuna kullanılarak optimize edilmiştir.

- Optimizasyon denemesi: 60 (ilk deneme varsayılan benzeri ayarlar)
- Cross-validation: Stratified 3-Fold
- Optimizasyon hedefi: Ortalama Macro-F1
- Optimizasyon verisi: Gerçek eğitim verisi (Senaryo A); test seti hiç kullanılmamıştır.

Bulunan en iyi parametreler B ve C senaryolarında da kullanılmıştır.

**En iyi XGBoost parametreleri:**

| Parametre | Değer |
|---|---:|
| n_estimators | 450 |
| learning_rate | 0.0326 |
| max_depth | 8 |
| min_child_weight | 4 |
| subsample | 0.7386 |
| colsample_bytree | 0.5003 |
| reg_lambda | 0.1883 |

### 9.4. Perceptron Öğrenme Oranı Karşılaştırması

Farklı `eta0` değerleri Stratified 5-Fold Cross-Validation ile karşılaştırılmıştır.

| eta0 | Ortalama CV Macro-F1 | Std |
|---:|---:|---:|
| 0.0001 | 0.4459 | 0.0046 |
| 0.001 | 0.4453 | 0.0038 |
| 0.01 | **0.4462** | **0.0030** |
| 0.1 | 0.4454 | 0.0052 |
| 1.0 | 0.4402 | 0.0057 |

İlk dört öğrenme oranının sonuçları birbirine çok yakındır (fark standart sapma düzeyindedir); `eta0=1.0` belirgin biçimde daha kötüdür. `eta0=0.01` hem en yüksek ortalamayı hem en düşük standart sapmayı verdiği için nihai model olarak seçilmiştir.

### 9.5. Model Performansları

Modeller Macro-F1, Weighted-F1, ROC-AUC (OvR), `<30` sınıfı PR-AUC ve F1 metrikleriyle değerlendirilmiştir.

| Model | Senaryo | Macro-F1 | Weighted-F1 | ROC-AUC | PR-AUC (<30) | F1 (<30) |
|---|---|---:|---:|---:|---:|---:|
| Dummy | A | 0.230 | 0.363 | 0.500 | 0.114 | 0.000 |
| Perceptron | A | 0.440 | **0.535** | 0.649 | 0.206 | 0.218 |
| XGBoost | A | **0.456** | 0.533 | **0.668** | **0.228** | **0.268** |
| Perceptron | B | 0.421 | 0.512 | 0.620 | 0.173 | 0.220 |
| XGBoost | B | 0.443 | 0.531 | 0.648 | 0.170 | 0.213 |
| Perceptron | C | 0.420 | 0.514 | 0.621 | 0.168 | 0.200 |
| XGBoost | C | 0.441 | 0.534 | 0.650 | 0.177 | 0.197 |

Ayarsız Perceptron (`eta0=1.0`) ve varsayılan XGBoost sonuçları ayrıca değerlendirilmiş ve ayarlı modellerle karşılaştırılmıştır.

| Model | Senaryo | Macro-F1 | ROC-AUC |
|---|---|---:|---:|
| Perceptron (ayarsız) | A | 0.427 | 0.647 |
| XGBoost (varsayılan) | A | 0.444 | 0.663 |
| XGBoost (varsayılan) | B | 0.441 | 0.645 |
| XGBoost (varsayılan) | C | 0.442 | 0.648 |

**Değerlendirme:**

- En yüksek Macro-F1, ROC-AUC, PR-AUC ve F1 (<30) değerleri Optuna ile ayarlanmış XGBoost modelinin A senaryosunda elde edilmiştir. Ayarlama varsayılana göre küçük ama tutarlı bir iyileşme sağlamıştır (Macro-F1 0.444 → 0.456).
- Weighted-F1'de en yüksek değer Perceptron A'dadır (0.535); XGBoost A ile fark çok küçüktür (0.533).
- Sentetik veri (B ve C) iki modelde de Macro-F1, ROC-AUC ve PR-AUC değerlerini A senaryosunun altına çekmiştir. Tek istisna Perceptron B'nin F1 (<30) değeridir (0.220 > 0.218), fark gürültü düzeyindedir. Sentetik veri eklenmesi bu çalışmada azınlık sınıfının tahminini iyileştirmemiştir.
- SMOTENC (B) ile CTGAN (C) arasında net bir üstünlük gözlenmemiştir; farklar küçüktür ve metriğe göre değişmektedir.
- Sonuçlar tek bir test bölmesi ve tek `random_state` ile elde edilmiştir; çok küçük farklar anlamlı kabul edilmemelidir.

### 9.6. Kaydedilen Çıktılar

Modelleme aşamasına ait sonuçlar `reports/` klasörüne kaydedilmiştir.

| Dosya | Açıklama |
|---|---|
| `model_results_all.csv` | Tüm model ve senaryo sonuçları |
| `xgboost_best_params.json` | Optuna tarafından bulunan en iyi XGBoost parametreleri |
| `perceptron_lr_comparison.csv` | Perceptron öğrenme oranı karşılaştırması |
| `xgboost_optuna_trials.csv` | Optuna denemelerinin sonuçları |
| `predictions/` | Model tahminlerini içeren Parquet dosyaları |
| `xgboost_feature_importance.csv` | XGBoost özellik önemleri (gain) |

Model tahminleri dokuz dosyada saklanmıştır: Perceptron, XGBoost ve TabNet modellerinin A, B ve C senaryolarındaki tahminleri. Her dosyada `y_true`, `p_0`, `p_1`, `p_2`, `y_pred` sütunları vardır. Sınıf kodları: 0 = NO, 1 = >30, 2 = <30.

XGBoost özellik önemi (gain) tek kolon bazında en yüksek `number_inpatient` için çıkmıştır (0.041). Nominal kolonlar one-hot kodlandığı için önem kategori sütunlarına dağılmıştır; değişken bazında toplandığında `discharge_disposition_id`, `payer_code` ve `admission_source_id` öne çıkmaktadır (çok kategorili değişkenlerin toplamı sütun sayısı nedeniyle şişebilir).

## Student 3

## 10. TabNet ve Model Karşılaştırması

TabNet `5_tabnet.ipynb`, karşılaştırma grafikleri `6_comparison_plots.ipynb` notebook'unda. `tabnet_data.py` veriyi hazırlıyor, `tabnet_search.py` ayar aramasını yapıyor.

### 10.1. TabNet

Notebook 4 ile aynı `X_train_sc` / `X_test_sc` dosyaları kullanıldı. One-hot kolonlar tekrar tek kolonda toplandı (104 kolon yerine 30 özellik), çünkü TabNet kategorik kolonları kendi embedding katmanıyla işliyor.

Ayarlar Optuna ile 20 denemede seçildi. Eğitim verisinin altıda biri doğrulama için ayrıldı, aynı hasta iki tarafta birden yok. Seçilen ayarlar B ve C senaryolarında da kullanıldı.

| Parametre | Değer |
|---|---:|
| n_d = n_a | 8 |
| n_steps | 3 |
| gamma | 1.5 |
| learning rate | 0.02 |
| sınıf ağırlığı üssü | 0.75 |
| epoch | 50 |

### 10.2. Sonuçlar

| Model | Senaryo | Macro-F1 | Weighted-F1 | ROC-AUC | PR-AUC (<30) | F1 (<30) |
|---|---|---:|---:|---:|---:|---:|
| TabNet | A | 0.444 | 0.530 | 0.649 | 0.204 | 0.230 |
| TabNet | B | 0.415 | 0.502 | 0.624 | 0.165 | 0.224 |
| TabNet | C | 0.430 | 0.526 | 0.642 | 0.170 | 0.192 |

- En iyi model XGBoost (Macro-F1 0.456). TabNet 0.444 ve Perceptron 0.440 ile birbirine çok yakın.
- Erken yatışların (<30) XGBoost %34'ünü, TabNet %23'ünü, Perceptron %19'unu yakalıyor.
- Sentetik veri eklemek TabNet'te de sonucu iyileştirmedi.

### 10.3. Grafikler

| Dosya (`reports/figures/`) | İçerik |
|---|---|
| `roc_pr_curves.png` | Üç modelin ROC ve Precision-Recall eğrileri |
| `confusion_matrix_grid.png` | Üç modelin confusion matrix'leri |
| `confusion_matrix_all.png` | Aynısı, üç senaryo için |
| `tabnet_mask_xgboost_importance.png` | TabNet maskeleri ve XGBoost özellik önemleri |
| `tabnet_masks.png` | İlk 50 test satırının maskeleri |
| `tabnet_loss_curves.png` | TabNet eğitim eğrileri |
| `model_comparison.png` | Senaryolara göre model karşılaştırması |
