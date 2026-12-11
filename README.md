# Digital Habit–Academic Impact Analyzer

Öğrencilerin günlük dijital alışkanlıkları ve yaşam tarzı faktörlerine göre **öz-bildirime dayalı akademik aksama** (`Affects_Academic_Performance`) olasılığını tahmin eden denetimli Makine Öğrenmesi projesi.

## Proje Yapısı
- `data/raw/`: Ham veri seti (`CSV`)
- `notebooks/`: Veri inceleme, EDA, ön işleme ve model karşılaştırma notebook dosyaları
- `models/`: Eğitilmiş nihai Random Forest modeli (`academic_impact_rf_model.joblib`)
- `src/app.py`: Etkileşimli Streamlit web arayüzü

## Metodoloji ve Bulgular
- **Veri Seti:** 705 öğrenci kaydı, 13 değişken (eksik/tekrar eden kayıt yok).
- **Veri Sızıntısı Önlemi:** `Student_ID` ve yüksek kardinaliteli `Country` çıkarıldı; ön işleme adımları `Pipeline` ile yalnızca eğitim setine (`%80`) uygulandı.
- **İki Senaryolu Deney:** Kavramsal örtüşmeyi test etmek için modeller hem `Addicted_Score` dahil (Senaryo A) hem de hariç (Senaryo B) eğitildi. Nihai model olarak **Senaryo B — Random Forest** seçildi.
- **Öne Çıkan Faktörler:** Sosyal medya kaynaklı çatışmalar (%45.9), ruh sağlığı skoru (%28.2), uyku süresi (%9.6) ve günlük kullanım süresi (%9.1).

## Kurulum ve Çalıştırma
```bash
pip install -r requirements.txt
streamlit run src/app.py