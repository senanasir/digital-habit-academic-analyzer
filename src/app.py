from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Digital Habit–Academic Impact Analyzer", page_icon="📊")

# Modeli dosya konumuna göre güvenli şekilde yükle
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "academic_impact_rf_model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

st.title("📊 Digital Habit–Academic Impact Analyzer")
st.write("Öğrencilerin dijital alışkanlıklarına göre **öz-bildirime dayalı akademik aksama** olasılığını tahmin eden Makine Öğrenmesi prototipi.")

st.warning(
    "⚠️ **Bilimsel Uyarı:** Bu araç deneysel bir makine öğrenmesi prototipidir. "
    "Tıbbi/psikolojik tanı koymaz, gerçek not ortalamasını (GPA) ölçmez ve nedensellik kanıtlamaz."
)

# Kullanıcı Girdi Formu
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input("Yaş", min_value=15, max_value=35, value=21)
        gender = st.selectbox("Cinsiyet", ["Female", "Male"])
        academic_level = st.selectbox("Eğitim Seviyesi", ["Undergraduate", "High School", "Graduate"])
        relationship = st.selectbox("İlişki Durumu", ["Single", "In Relationship", "Complicated"])
        platform = st.selectbox(
            "En Çok Kullanılan Platform",
            ["Instagram", "TikTok", "Facebook", "WhatsApp", "Twitter", 
             "LinkedIn", "WeChat", "Snapchat", "VKontakte", "LINE", "KakaoTalk", "YouTube"]
        )

    with col2:
        usage_hours = st.slider("Günlük Ortalama Sosyal Medya Kullanımı (Saat)", 0.0, 16.0, 4.5, 0.1)
        sleep_hours = st.slider("Gecelik Ortalama Uyku Süresi (Saat)", 3.0, 12.0, 7.0, 0.1)
        mental_health = st.slider("Ruh Sağlığı Skoru (1: Çok Kötü - 10: Çok İyi)", 1, 10, 6)
        conflicts = st.slider("Sosyal Medya Kaynaklı Çatışma Sayısı (0 - 5)", 0, 5, 2)

    submitted = st.form_submit_button("Akademik Etkiyi Analiz Et")

if submitted:
    input_df = pd.DataFrame([{
        "Age": age,
        "Avg_Daily_Usage_Hours": usage_hours,
        "Sleep_Hours_Per_Night": sleep_hours,
        "Mental_Health_Score": mental_health,
        "Conflicts_Over_Social_Media": conflicts,
        "Gender": gender,
        "Academic_Level": academic_level,
        "Most_Used_Platform": platform,
        "Relationship_Status": relationship
    }])

    prediction = model.predict(input_df)[0]
    prob_yes = model.predict_proba(input_df)[0][1] * 100

    st.subheader("Tahmin Sonucu")
    if prediction == 1:
        st.error(f"**Yüksek Akademik Aksamayla İlişkili Örüntü (Yes)** — Tahmin Olasılığı: **%{prob_yes:.1f}**")
    else:
        st.success(f"**Akademik Aksamayla İlişkili Olmayan Örüntü (No)** — Olumsuz Etki Olasılığı: **%{prob_yes:.1f}**")

    st.info(
        f"**Model Gerekçesi Özeti:** Model kararında en yüksek ağırlığa sahip değişkenler sırasıyla "
        f"sosyal medya çatışmaları (girilen: **{conflicts}/5**), ruh sağlığı skoru (**{mental_health}/10**), "
        f"uyku süresi (**{sleep_hours} saat**) ve günlük kullanım süresidir (**{usage_hours} saat**)."
    )