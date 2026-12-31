import joblib
import pandas as pd
import streamlit as st
from sensors import fields

st.set_page_config(page_title="Bakım kararı", page_icon="⚙️")
st.caption("AI4I   /   KESTİRİMCİ BAKIM")
st.title("Makine arıza kontrolü")
saved = joblib.load("model.joblib")
model = saved["pipe"]
st.write(f"Model · {saved['name']}   |   Sürüm · {saved['run'][:8]}   |   Eşik · {model.threshold:.2f}")
a, b, c = st.columns(3)
kind = a.selectbox("Ürün tipi", ["M", "L", "H"])
air = b.number_input("Hava sıcaklığı (K)", 0.1, value=300., step=.1)
process = c.number_input("İşlem sıcaklığı (K)", 0.1, value=309., step=.1)
rpm = a.number_input("Devir (rpm)", 1, value=1350)
torque = b.number_input("Tork (Nm)", 0., value=64., step=.1)
wear = c.number_input("Takım aşınması (dk)", 0, value=210)
sample = pd.DataFrame([[kind, air, process, rpm, torque, wear]], columns=fields)
label = int(model.predict(sample)[0])
p = model.predict_proba(sample)[0, 1]
(st.warning if label else st.success)(f"Arıza tahmini: {label}  ·  " + ("Bakım incelemesi önerilir" if label else "Eşik altında"))
st.metric("Arıza olasılığı (model skoru)", f"%{100*p:.1f}")
st.caption("Skor kalibre edilmedi. Sentetik veriyle eğitim amaçlıdır. Girdiler değiştikçe tahmin yenilenir.")
