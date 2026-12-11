# Diyabet Hastalarında Hastaneye Yeniden Yatış Tahmini

## Proje Hakkında

Bu proje, diyabet hastalarının hastaneye yeniden yatış durumlarını makine öğrenmesi yöntemleriyle sınıflandırmayı amaçlamaktadır.

Çalışmada UCI Machine Learning Repository'de bulunan Diabetes 130-US Hospitals veri seti kullanılmıştır. Veri temizleme, eksik değer analizi, ön işleme, sentetik veri üretimi ve sentetik verilerin kalitesinin değerlendirilmesi aşamaları gerçekleştirilmiştir.

Hedef değişken `readmitted` olup üç sınıftan oluşmaktadır:

- `NO`: 30 gün içinde yeniden yatış yok.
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
│       ├── X_train_raw.parquet
│       ├── X_test_raw.parquet
│       ├── y_train.parquet
│       ├── y_test.parquet
│       ├── X_train_imputed.parquet
│       ├── X_test_imputed.parquet
│       ├── X_synth_smotenc.parquet
│       └── y_synth_smotenc.parquet
│
├── notebooks/
│   ├── 1_data_exploration.ipynb
│   ├── 2_train_test_split.ipynb
│   └── 3_synthetic_data.ipynb
│
├── reports/
│   └── figures/
│
└── README.md
```

## Kurulum

Gerekli kütüphaneleri yüklemek için:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
pip install imbalanced-learn sdv scipy pyarrow missingno
pip install category-encoders joblib
```

## Çalıştırma

1. Projeyi bilgisayarınıza indirin.
2. `diabetic_data.csv` dosyasını `data/raw/` klasörüne yerleştirin.
3. Notebook'ları sırasıyla açın ve hücreleri çalıştırın.
4. Veri dosyalarının ilgili klasörlerde oluşturulduğunu kontrol edin.

**Not:** Notebook'lar göreli dosya yolları kullandığı için proje klasör yapısının korunması gerekir. Büyük veri dosyaları ve üretilen sentetik veri dosyaları GitHub'a eklenmeyebilir.

## Ekip Çalışması

Proje üç kişilik bir ekip tarafından yürütülmektedir. Veri hazırlama, veri kalitesi ve sentetik veri üretimi çalışmaları; model geliştirme ve model karşılaştırma çalışmalarından ayrı olarak ele alınmıştır.