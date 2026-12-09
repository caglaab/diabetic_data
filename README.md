# Diyabet Hastalarında Hastaneye Yeniden Yatış Tahmini

Tabular veri analizi ve sınıflandırma projesi. Bu projede diyabet hastalarının hastaneden taburcu olduktan sonra yeniden hastaneye yatış durumlarının tahmin edilmesi amaçlanmaktadır.

Proje kapsamında veri temizleme, eksik değer analizi ve doldurma (MVI), kategorik değişkenlerin kodlanması, sentetik veri üretimi, veri kalitesi değerlendirmesi ve makine öğrenmesi modellerinin karşılaştırılması gerçekleştirilmektedir.

## Proje Ekibi

| Rol | Sorumluluk | Öğrenci |
|---|---|---|
| Öğrenci 1 | Data Architect & Quality Specialist | Fatma UYAR |
| Öğrenci 2 | Classical & Tree-Based Model Specialist | <Ad Soyad> |
| Öğrenci 3 | TabNet & Comparative Analytics Specialist | <Ad Soyad> |

---

## 1. Veri Seti

**Diabetes 130-US Hospitals (1999–2008)** veri seti, UCI Machine Learning Repository üzerinden alınmıştır (Strack ve ark., 2014).

| Özellik | Değer |
|---|---:|
| Ham veri satır sayısı | 101.766 |
| Ham veri kolon sayısı | 50 |
| Temizlik sonrası satır sayısı | 70.435 |
| İşleme sonrası özellik sayısı | 30 |
| Hedef değişken | `readmitted` |
| Sınıf sayısı | 3 |

### Veri Setinin Temini

Ham ve işlenmiş veri dosyaları, dosya boyutlarını azaltmak amacıyla GitHub deposuna dahil edilmemiştir.

Projeyi çalıştırmak için:

1. Ham veri dosyalarını (`diabetic_data.csv` ve `IDs_mapping.csv`) ilgili veri kaynağından temin edin.
2. Dosyaları `data/raw/` klasörüne yerleştirin.
3. Notebook'ları belirtilen sırayla çalıştırın.
4. İşlenmiş ve sentetik veri dosyaları notebook'lar aracılığıyla yeniden oluşturulabilir.
### Hedef değişken

`readmitted`, hastanın taburcu olduktan sonra yeniden hastaneye yatış durumunu ifade eder.

| Sınıf | Açıklama |
|---|---|
| `NO` | Hastaneye yeniden yatış gerçekleşmedi |
| `>30` | 30 günden sonra yeniden yatış gerçekleşti |
| `<30` | 30 gün içinde yeniden yatış gerçekleşti |

### Proje gereksinimleri

| Gereksinim | Minimum | Proje Sonucu |
|---|---:|---:|
| Veri satırı | 20.000 | 70.435 |
| Özellik sayısı | 20 | 30 |
| Kategorik özellik oranı | %30 | %73 (22/30) |
| Eksik değer oranı | %5 | %8,82 |
| Sınıf sayısı | 3 | 3 |

Hedef değişkenin sınıf dağılımı:

| Sınıf | Örnek Sayısı | Oran |
|---|---:|---:|
| NO | 41.889 | %59,5 |
| >30 | 22.254 | %31,6 |
| <30 | 6.292 | %8,9 |

> **Eksik değer notu:** `max_glu_serum` (%95) ve `A1Cresult` (%82) kolonlarındaki eksiklikler, test yapılmadığını ifade etmektedir. Bu nedenle bu değerler imputation öncesinde `Not tested` kategorisine dönüştürülmüştür. İmputer tarafından fiilen doldurulan eksiklik oranı yaklaşık %3,1'dir.

---

## 2. Proje Klasör Yapısı

```text
.
├── data/
│   ├── raw/
│   │   ├── diabetic_data.csv
│   │   └── IDs_mapping.csv
│   └── processed/
│       └── Temizlenmiş, işlenmiş ve sentetik veriler
│
├── models/
│   ├── preprocess_artifacts.joblib
│   └── sklearn_version.txt
│
├── notebooks/
│   ├── 1_data_exploration.ipynb
│   ├── 2_train_test_split.ipynb
│   ├── 3_sentetik_data.ipynb
│   └── 3b_ctgan_colab.ipynb
|   ├── 4_perceptron_gbdt.ipynb
│
├── reports/
│   ├── figures/
│   └── *.csv
│
├── requirements.txt
└── README.md
```

---

## 3. Veri Keşfi ve Temizleme

Veri keşfi ve temizleme işlemleri `1_data_exploration.ipynb` notebook'unda gerçekleştirilmiştir.

### 3.1. Veri temizleme işlemleri

| İşlem | Uygulama | Amaç |
|---|---|---|
| Eksik değer dönüşümü | `?` → NaN | Eksik değerleri standartlaştırmak |
| Sabit kolonların kaldırılması | `examide`, `citoglipton` | Bilgi taşımayan kolonları çıkarmak |
| Yüksek baskınlıklı kolonların kaldırılması | %95'ten fazla tek kategorili kolonlar | Ayırt edici bilgisi düşük kolonları çıkarmak |
| Geçersiz kayıtların silinmesi | `gender = Unknown/Invalid` | Geçersiz kayıtları temizlemek |
| Ölen hastaların çıkarılması | `discharge_disposition_id` = 11, 19, 20, 21 | Yeniden yatışın mümkün olmadığı kayıtları çıkarmak |
| Tekrarlayan hastaların düzenlenmesi | Hasta başına ilk ziyaretin tutulması | Train-test veri sızıntısını önlemek |
| Tanı kodlarının gruplandırılması | ICD-9 kodlarının klinik kategorilere dönüştürülmesi | Yüksek kardinaliteyi azaltmak |
| Aykırı değer analizi | IQR ve boxplot | Aykırı değerleri incelemek |

Aykırı değerler incelenmiş ancak klinik olarak gerçek değerler olabileceğinden silinmemiştir. Sayım kolonlarındaki çarpıklığı yönetmek için `log1p` ve `RobustScaler` kullanılmıştır.

### 3.2. ICD-9 tanı kodlarının gruplandırılması

`diag_1`, `diag_2` ve `diag_3` kolonlarında 700'den fazla benzersiz tanı kodu bulunmaktadır. Bu yüksek kardinalite, kategorik değişkenlerin kodlanmasını zorlaştırmaktadır.

Bu nedenle ICD-9 kodları belirli klinik kategoriler altında gruplandırılmıştır.

| Grup | ICD-9 Kod Aralığı |
|---|---|
| Diabetes | 250 ≤ kod < 251 |
| Circulatory | 390–459, 785 |
| Respiratory | 460–519, 786 |
| Digestive | 520–579, 787 |
| Injury | 800–999 |
| Musculoskeletal | 710–739 |
| Genitourinary | 580–629, 788 |
| Neoplasms | 140–239 |
| Other | Diğer kodlar, V ve E ile başlayan kodlar |

**Uygulanan işlemler:**

- Tanı kodları ICD-9 aralıklarına göre kategorilere dönüştürülmüştür.
- V ve E ile başlayan kodlar `Other` kategorisine atanmıştır.
- Belirtilen aralıkların dışında kalan kodlar da `Other` olarak sınıflandırılmıştır.
- Eksik tanı kodları NaN olarak korunmuştur.
- Orijinal `diag_1`, `diag_2`, `diag_3` kolonları kaldırılmıştır.

Yeni oluşturulan kolonlar:

- `diag_1_group`
- `diag_2_group`
- `diag_3_group`

Bu işlemle tanı kodlarının yüksek kardinalitesi azaltılmış ve sonraki encoding işlemleri kolaylaştırılmıştır.

**Veri temizleme çıktısı:** `data/processed/diabetes_cleaned.csv` (70.435 × 31).

---

## 4. Veri Ön İşleme

Veri ön işleme işlemleri `2_train_test_split.ipynb` notebook'unda gerçekleştirilmiştir.

Tüm dönüştürücüler yalnızca eğitim verisine fit edilmiş, test verisine sadece transform uygulanmıştır. Böylece veri sızıntısı önlenmeye çalışılmıştır.

### 4.1. Eğitim ve test ayrımı

| Özellik | Değer |
|---|---|
| Yöntem | Stratified Train-Test Split |
| Eğitim oranı | %75 |
| Test oranı | %25 |
| Random State | 15 |
| Eğitim satırı | 52.826 |
| Test satırı | 17.609 |

Stratified yöntem kullanılarak hedef değişkenin sınıf dağılımının eğitim ve test kümelerinde korunması sağlanmıştır.

### 4.2. Kategorik değişkenlerin kodlanması

Kategorik değişkenlerin sayısal hâle getirilmesi için `ColumnTransformer` ve `OrdinalEncoder` kullanılmıştır.

| Değişken Grubu | Kodlama Yöntemi | Açıklama |
|---|---|---|
| `age` | Ordinal Encoding | Yaş aralıkları sıralı kodlanmıştır |
| İlaç kolonları | Ordinal Encoding | No < Down < Steady < Up |
| İkili kolonlar | Binary kodlama | 0 / 1 |
| `max_glu_serum`, `A1Cresult` | Ordinal Encoding | Not tested kategorisi eklenmiştir |
| Nominal kolonlar | Ordinal Encoding | Alfabetik kategorik kodlama |

> **Not:** Nominal kolonlardaki kategoriler arasında gerçek bir sıralama bulunmamaktadır. Ordinal kodlama, bu kolonlara sayısal bir sıralama atamaktadır. Ağaç tabanlı modellerde bu yaklaşım kullanılmıştır. Perceptron için nominal kolonların One-Hot Encoding ile kodlanması gerekmektedir. İki kategorili değişkenlerde ordinal ve one-hot kodlama eşdeğer sonuç verebilir.

### 4.3. Eksik değer doldurma (MVI)

Eksik değer doldurma yöntemlerinin performansını değerlendirmek amacıyla bilinen değerlerin %10'u maskelenmiş ve yöntemlerin bu değerleri tahmin etme doğruluğu ölçülmüştür.

Değerlendirme, eğitim verisinden alınan 10.000 örneklik bir alt küme üzerinde gerçekleştirilmiştir.

| Yöntem | Ortalama Doğruluk |
|---|---:|
| Mode Imputation | 0,408 |
| KNNImputer (k=5) | 0,186 |
| IterativeImputer (MICE) | 0,195 |
| KNNImputer (ölçekli) | 0,183 |
| HistGradientBoosting | **0,426** |

**Değerlendirme:**

KNN ve MICE yöntemleri, ordinal kodlanmış nominal kolonları sayısal değişkenler gibi ele aldığı için düşük performans göstermiştir.

HistGradientBoosting yöntemi özellikle tanı kolonlarında daha başarılı sonuç vermiştir.

| Kolon Grubu | Seçilen Yöntem |
|---|---|
| `diag_1_group`, `diag_2_group`, `diag_3_group` | HistGradientBoosting |
| `race` | Mode |
| `payer_code` | Mode |
| `medical_specialty` | Mode |

**Son MVI çıktıları:**

- `X_train_imputed.parquet`
- `X_test_imputed.parquet`

Doldurma işlemi sonrasında kalan NaN sayısı 0'dır.

### 4.4. Ölçekleme ve çarpıklık yönetimi

Çarpıklık değeri 1'den büyük olan sayısal kolonlara öncelikle `log1p` dönüşümü uygulanmıştır.

| Kolon | Dönüşüm |
|---|---|
| `time_in_hospital` | log1p |
| `num_procedures` | log1p |
| `num_medications` | log1p |
| `number_outpatient` | log1p |
| `number_emergency` | log1p |
| `number_inpatient` | log1p |

Ardından sayısal kolonlara `RobustScaler` uygulanmıştır.

Örneğin `number_emergency` kolonunun çarpıklık değeri 23,8'den 4,3'e düşmüştür.

**Ölçekleme çıktıları:**

- `X_train_scaled.parquet`
- `X_test_scaled.parquet`

### 4.5. Kaydedilen ön işleme nesneleri

Ön işleme sırasında kullanılan nesneler `models/preprocess_artifacts.joblib` dosyasına kaydedilmiştir.

| Nesne | Açıklama |
|---|---|
| `encoder` | Kategorik değişken kodlayıcı |
| `glu_order` | Glikoz sonucu sıralaması |
| `a1c_order` | A1C sonucu sıralaması |
| `hgb_models` | Model tabanlı imputasyon modelleri |
| `mode_imp` | Mode imputasyon nesnesi |
| `log_cols` | Log dönüşümü uygulanan kolonlar |
| `scaler` | RobustScaler |
| `columns` | Kolon isimleri |
| `dtypes` | Veri tipleri |
| `label_map` | Hedef değişken etiket eşlemesi |

Kullanılan scikit-learn sürümü `models/sklearn_version.txt` dosyasında saklanmıştır.

---

## 5. Sentetik Veri Üretimi

Sentetik veri üretimi `3_sentetik_data.ipynb` ve `3b_ctgan_colab.ipynb` notebook'larında gerçekleştirilmiştir.

Hedef değişkendeki azınlık sınıfı olan `<30`, çoğunluk sınıfı olan `>30` ile aynı örnek sayısına ulaşana kadar çoğaltılmıştır.

| Sınıf | Gerçek Eğitim Verisi |
|---|---:|
| NO | 31.447 |
| >30 | 16.657 |
| <30 | 4.722 |

Her iki teknikle de 11.959 sentetik satır üretilmiştir.

### 5.1. Kullanılan teknikler

| Teknik | Kütüphane | Açıklama |
|---|---|---|
| SMOTENC | imbalanced-learn | Sayısal ve kategorik değişkenleri birlikte ele alan SMOTE yöntemi |
| CTGAN | ctgan | Tabular veriler için GAN tabanlı sentetik veri üretimi |

**SMOTENC:**

- Sayısal ve kategorik değişkenleri birlikte işler.
- `k_neighbors=5` kullanılmıştır.
- Sentetik örnekleri komşu örneklerden yararlanarak üretir.

**CTGAN:**

- Google Colab ortamında eğitilmiştir.
- GPU gereksinimi nedeniyle Colab kullanılmıştır.
- Üretilen dosya `synthetic_ctgan_lt30_raw.parquet` olarak projeye aktarılmıştır.

### 5.2. Sentetik veri sonrası kontroller

Sentetik verilerin geçerliliğini değerlendirmek için aşağıdaki işlemler uygulanmıştır:

- Sayısal kolonlar yuvarlanmıştır.
- CTGAN çıktısı gerçek `<30` sınıfının aralığına kırpılmıştır.
- Kategorik kodların eğitim verisinde bulunan değerlerle sınırlı olduğu doğrulanmıştır.
- Birebir aynı olan kayıtlar kontrol edilmiştir.

| Teknik | Birebir Kopya | Üretilen Veri |
|---|---:|---:|
| SMOTENC | 3 | 11.959 |
| CTGAN | 0 | 11.959 |

### 5.3. İstatistiksel veri kalitesi

Sentetik verilerin gerçek `<30` sınıfına ne kadar benzediğini değerlendirmek için çeşitli istatistiksel metrikler kullanılmıştır.

| Metrik | SMOTENC | CTGAN |
|---|---:|---:|
| Sayısal KS (ortalama) | **0,018** | 0,109 |
| Wasserstein / std (ortalama) | **0,046** | 0,234 |
| Kategorik TVD (ortalama) | 0,122 | **0,104** |
| Pearson korelasyon farkı | **0,012** | 0,123 |
| Cramér's V farkı | **0,033** | 0,047 |

Kategorik TVD için gerçek `<30` sınıfının rastgele ikiye bölünmesiyle elde edilen gürültü referansı 0,017'dir.

**Sonuçların değerlendirilmesi:**

- **SMOTENC:** Sayısal dağılımları ve korelasyonları daha iyi korumuştur. Ancak kategorik değişkenlerde daha yüksek dağılım farklılıkları görülmüştür.
- **CTGAN:** Kategorik dağılımlarda bazı kolonlarda daha iyi sonuç vermiştir. Sayısal dağılımlar ve korelasyonlarda SMOTENC'in gerisinde kalmıştır.

### 5.4. Model performansına etkisi (Utility)

Sentetik verinin model performansına katkısını değerlendirmek için HistGradientBoosting modeli kullanılmıştır.

Model `max_iter=200` parametresiyle farklı eğitim senaryolarında eğitilmiş ve aynı gerçek test kümesi üzerinde değerlendirilmiştir.

| Eğitim Senaryosu | Macro-F1 | Macro ROC-AUC | <30 PR-AUC | <30 F1 |
|---|---:|---:|---:|---:|
| Gerçek veri (TRTR) | 0,352 | **0,652** | **0,181** | 0,018 |
| Gerçek + SMOTENC | 0,388 | 0,622 | 0,117 | **0,133** |
| Gerçek + CTGAN | **0,398** | 0,640 | 0,135 | 0,131 |
| Hibrit SMOTENC | 0,381 | 0,601 | 0,100 | 0,092 |
| Hibrit CTGAN | 0,370 | 0,624 | 0,114 | 0,036 |

**Sonuçların değerlendirilmesi:**

Sentetik veri eklenmesiyle Macro-F1 ve `<30` sınıfının F1 skoru artmıştır. Ancak Macro ROC-AUC ve `<30` PR-AUC değerlerinde düşüş görülmüştür.

Bu sonuç, sentetik verinin her değerlendirme metriğinde iyileşme sağlamadığını göstermektedir. Dolayısıyla sentetik verinin model performansını genel olarak iyileştirdiği sonucuna doğrudan varılamaz.

Hibrit senaryolar saf TSTR değildir. Çünkü eğitim verisinde gerçek NO ve `>30` örnekleri de bulunmaktadır.

> **Not:** Sonuçlar tek split ve tek seed ile elde edilmiştir. Küçük performans farkları istatistiksel olarak anlamlı olmayabilir.

### 5.5. Sentetik verilerin ölçeklenmesi

Sentetik veriler imputasyon uygulanmış ancak ölçeklenmemiş veri üzerinden üretilmiştir.

Bu nedenle sentetik verilere, eğitim verisinde öğrenilen `log1p` ve `RobustScaler` dönüşümleri sonradan uygulanmıştır.

Kontrol amacıyla aynı dönüşüm fonksiyonunun `X_train_imputed` verisini `X_train_scaled` ile birebir aynı hâle getirdiği doğrulanmıştır.

---

## 6. Grafikler ve Görselleştirmeler

Veri tarafında oluşturulan grafikler `reports/figures/` klasöründe saklanmaktadır.

| No | Grafik | Dosya | Durum |
|---|---|---|---|
| 1 | Missingness Matrix | `matrix.png` | Yeniden oluşturulacak |
| 2 | Missingness Dendrogram | `dendrogram.png` | Yeniden oluşturulacak |
| 3 | Gerçek ve sentetik sayısal dağılımlar | `plot2_distributions_numeric.png` | Tamamlandı |
| 4 | Kategorik TVD karşılaştırması | `plot2_distributions_categorical_tvd.png` | Tamamlandı |
| 5 | Korelasyon fark matrisi | `plot3_corr_difference.png` | Tamamlandı |

### Gerçek ve sentetik veri dağılımları

![Gerçek ve sentetik sayısal dağılımlar](reports/figures/plot2_distributions_numeric.png)

### Korelasyon fark matrisi

![Korelasyon fark matrisi](reports/figures/plot3_corr_difference.png)

Model aşamasında oluşturulacak grafikler:

- TabNet attention maskeleri ve feature importance
- ROC ve Precision-Recall eğrileri
- Confusion Matrix
- Modellerin karşılaştırmalı performans grafikleri

---

## 7. Ekip İçin Veri Sözleşmesi

Model geliştirme aşamasında tüm ekip üyeleri aşağıdaki işlenmiş veri dosyalarını kullanacaktır.

### 7.1. Veri dosyaları

| Dosya | İçerik |
|---|---|
| `X_train_scaled.parquet` | Ölçeklenmiş gerçek eğitim özellikleri |
| `X_test_scaled.parquet` | Ölçeklenmiş gerçek test özellikleri |
| `y_train_enc.parquet` | Sayısal eğitim etiketleri |
| `y_test_enc.parquet` | Sayısal test etiketleri |
| `X_synth_smotenc_scaled.parquet` | Ölçeklenmiş SMOTENC sentetik özellikleri |
| `y_synth_smotenc.parquet` | SMOTENC sentetik etiketleri |
| `X_synth_ctgan_scaled.parquet` | Ölçeklenmiş CTGAN sentetik özellikleri |
| `y_synth_ctgan.parquet` | CTGAN sentetik etiketleri |

**Hedef değişken eşlemesi:**

| Orijinal Etiket | Sayısal Etiket |
|---|---:|
| NO | 0 |
| >30 | 1 |
| <30 | 2 |

`y_train.parquet` ve `y_test.parquet` dosyaları string etiketleri içerir ve sentetik veri notebook'unda kullanılmaktadır.

### 7.2. Deney senaryoları

| Senaryo | Eğitim Verisi | Test Verisi |
|---|---|---|
| A | Gerçek eğitim verisi | Gerçek test verisi |
| B | Gerçek + SMOTENC | Gerçek test verisi |
| C | Gerçek + CTGAN | Gerçek test verisi |

**Örnek veri birleştirme:**

```python
X_tr = pd.concat([
    X_train_scaled,
    X_synth_smotenc_scaled
])

y_tr = pd.concat([
    y_train_enc["readmitted"],
    y_synth_smotenc["readmitted"]
])
```

### 7.3. Veri kullanım kuralları

- Sentetik veriler yalnızca eğitim aşamasında kullanılacaktır.
- Test verisi gerçek ve değiştirilmemiş olarak kalacaktır.
- Sentetik veri üretiminde yalnızca eğitim verisi kullanılacaktır.
- Sentetik veri üretimi tüm eğitim verisi üzerinden yapıldığından, bu veriyi içeren çapraz doğrulama katmanlarında sızıntı riski bulunmaktadır.
- Hiperparametre optimizasyonu yalnızca gerçek veriyle (Senaryo A) gerçekleştirilecektir.
- Bulunan hiperparametreler B ve C senaryolarında da kullanılacaktır.
- Perceptron için nominal kolonlara One-Hot Encoding uygulanmalıdır.
- TabNet için `cat_idxs` ve `cat_dims` parametreleri kullanılabilir.

**Değerlendirme metrikleri:**

- Macro-F1
- Weighted-F1
- ROC-AUC (OvR)
- `<30` sınıfı için PR-AUC

Accuracy tek başına değerlendirme ölçütü olarak kullanılmayacaktır.

---

## 8. Kurulum ve Çalıştırma

### 8.1. Gereksinimler

Projede kullanılan temel Python kütüphaneleri:

| Kütüphane | Kullanım Amacı |
|---|---|
| Pandas | Veri manipülasyonu ve analizi |
| NumPy | Sayısal işlemler |
| Scikit-learn | Veri ön işleme ve makine öğrenmesi |
| Matplotlib | Grafik oluşturma |
| Seaborn | İstatistiksel görselleştirme |
| SciPy | İstatistiksel analizler |
| imbalanced-learn | SMOTENC |
| Joblib | Model ve nesne kaydetme |

### 8.2. Kütüphanelerin kurulumu

Proje klasöründe terminal açılarak aşağıdaki komut çalıştırılmalıdır:

```bash
pip install -r requirements.txt
```

### 8.3. Projenin çalıştırılması

Notebook'lar aşağıdaki sırayla çalıştırılmalıdır:

| Sıra | Notebook | İşlem |
|---|---|---|
| 1 | `1_data_exploration.ipynb` | Veri keşfi ve temizleme |
| 2 | `2_train_test_split.ipynb` | Split, encoding, MVI ve ölçekleme |
| 3 | `3b_ctgan_colab.ipynb` | CTGAN ile sentetik veri üretimi (Colab) |
| 4 | `3_sentetik_data.ipynb` | SMOTENC, kalite ölçümleri ve utility testleri |

**Başlangıç adımları:**

1. `data/raw/` klasörüne `diabetic_data.csv` ve `IDs_mapping.csv` dosyalarını yerleştirin.
2. İlk notebook'u çalıştırarak temizlenmiş veri setini oluşturun.
3. İkinci notebook ile eğitim-test ayrımını, encoding, MVI ve ölçekleme işlemlerini gerçekleştirin.
4. CTGAN notebook'unu Google Colab üzerinde çalıştırın ve üretilen dosyayı `data/processed/` klasörüne aktarın.
5. Son notebook'u çalıştırarak SMOTENC üretimini, sentetik veri kalite ölçümlerini ve utility deneylerini tamamlayın.

Tekrarlanabilirlik için rastgelelik içeren işlemlerde `random_state=15` kullanılmıştır.

### 8.4. Bilinen sınırlılıklar

- SMOTENC, ölçeklenmemiş ancak imputasyon uygulanmış veri üzerinde çalıştırılmıştır. Geniş aralıklı kolonlar komşuluk hesaplamasında baskın olabilir.
- CTGAN yalnızca 4.722 azınlık sınıfı örneğiyle eğitilmiştir.
- Utility sonuçları tek split ve tek seed üzerinden hesaplanmıştır.
- Mode imputation, özellikle `medical_specialty` kolonunda (%48 eksik) dağılımı daraltabilir.
- İmputer tarafından fiilen doldurulan eksiklik oranı yaklaşık %3,1'dir.

---

###student2

## 9. Model Geliştirme ve Hiperparametre Optimizasyonu

Model geliştirme işlemleri `4_perceptron_gbdt.ipynb` notebook'unda gerçekleştirilmiştir.

### 9.1. Kullanılan Modeller

- **Perceptron:** Baseline doğrusal sınıflandırma modeli olarak kullanılmıştır. Farklı öğrenme oranları (`eta0`) karşılaştırılmış ve nihai model için `eta0=0.01` seçilmiştir.
- **XGBoost (GBDT):** Ağaç tabanlı sınıflandırma modeli olarak kullanılmıştır. Varsayılan ve Optuna ile optimize edilmiş modeller karşılaştırılmıştır.
- **Dummy Classifier:** Modellerin performansını karşılaştırmak için baseline referansı olarak kullanılmıştır.

### 9.2. Deney Senaryoları

Modeller üç farklı eğitim senaryosunda değerlendirilmiştir:

| Senaryo | Eğitim Verisi |
|---|---|
| A | Gerçek eğitim verisi |
| B | Gerçek + SMOTENC |
| C | Gerçek + CTGAN |

Tüm modeller aynı gerçek test kümesi üzerinde değerlendirilmiştir.

### 9.3. Hiperparametre Optimizasyonu

XGBoost hiperparametreleri Optuna kullanılarak optimize edilmiştir.

- Optimizasyon denemesi: 60
- Cross-validation: Stratified 3-Fold
- Optimizasyon hedefi: Ortalama Macro-F1
- Optimizasyon verisi: Gerçek eğitim verisi (Senaryo A)

Bulunan en iyi parametreler B ve C senaryolarında da kullanılmıştır.

**En iyi XGBoost parametreleri:**

| Parametre | Değer |
|---|---:|
| n_estimators | 400 |
| learning_rate | 0.0373 |
| max_depth | 8 |
| min_child_weight | 5 |
| subsample | 0.9153 |
| colsample_bytree | 0.6072 |
| reg_lambda | 0.3527 |

### 9.4. Perceptron Öğrenme Oranı Karşılaştırması

Farklı `eta0` değerleri Stratified Cross-Validation ile karşılaştırılmıştır.

| eta0 | Ortalama CV Macro-F1 | Std |
|---:|---:|---:|
| 0.0001 | 0.4279 | 0.0034 |
| 0.001 | 0.4271 | 0.0043 |
| 0.01 | 0.4279 | 0.0053 |
| 0.1 | 0.4270 | 0.0040 |
| 1.0 | 0.4019 | 0.0076 |

İlk dört öğrenme oranının sonuçları birbirine yakın bulunmuştur. Nihai model için `eta0=0.01` seçilmiştir.

### 9.5. Model Performansları

Modeller Macro-F1, Weighted-F1, ROC-AUC (OvR), `<30` sınıfı PR-AUC ve F1 metrikleriyle değerlendirilmiştir.

| Model | Senaryo | Macro-F1 | Weighted-F1 | ROC-AUC | PR-AUC (<30) | F1 (<30) |
|---|---|---:|---:|---:|---:|---:|
| Perceptron | A | 0.437 | 0.563 | 0.636 | 0.170 | 0.216 |
| XGBoost | A | **0.439** | 0.541 | 0.648 | **0.177** | **0.228** |
| Perceptron | B | 0.387 | 0.518 | 0.587 | 0.118 | 0.157 |
| XGBoost | B | 0.414 | 0.537 | 0.617 | 0.115 | 0.151 |
| Perceptron | C | 0.410 | 0.535 | 0.615 | 0.140 | 0.193 |
| XGBoost | C | 0.431 | **0.554** | 0.641 | 0.139 | 0.164 |

Varsayılan XGBoost sonuçları ayrıca değerlendirilmiş ve optimize edilmiş modelle karşılaştırılmıştır.

| Model | Senaryo | Macro-F1 |
|---|---|---:|
| XGBoost (Default) | A | 0.427 |
| XGBoost (Default) | B | 0.411 |
| XGBoost (Default) | C | 0.431 |

**Değerlendirme:**

- En yüksek Macro-F1 değeri optimize edilmiş XGBoost modelinin A senaryosunda elde edilmiştir (0.439).
- Perceptron A senaryosunda 0.437 Macro-F1 değerine ulaşmıştır.
- Sentetik veri kullanılan B ve C senaryolarında modellerin performansı A senaryosuna göre farklılık göstermiştir.
- Sentetik veri eklenmesinin bütün metriklerde iyileşme sağlamadığı görülmüştür.

### 9.6. Kaydedilen Çıktılar

Modelleme aşamasına ait sonuçlar `reports/` klasörüne kaydedilmiştir.

| Dosya | Açıklama |
|---|---|
| `model_results_all.csv` | Tüm model ve senaryo sonuçları |
| `xgboost_best_params.json` | Optuna tarafından bulunan en iyi XGBoost parametreleri |
| `perceptron_lr_comparison.csv` | Perceptron öğrenme oranı karşılaştırması |
| `xgboost_optuna_trials.csv` | Optuna denemelerinin sonuçları |
| `predictions/` | Model tahminlerini içeren Parquet dosyaları |
| `xgboost_feature_importance.csv` | XGBoost özellik önemleri |

Model tahminleri altı dosyada saklanmıştır: Perceptron ve XGBoost modellerinin A, B ve C senaryolarındaki tahminleri.

## Kaynak

Strack, B. ve ark. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records.* BioMed Research International.