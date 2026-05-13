import streamlit as st
import tempfile
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

st.set_page_config(page_title="Pendel-Analyse AI", page_icon="🎾", layout="wide")

# Modernes Design
st.markdown("""
<style>
    .main-header {font-size: 2.8rem; color: #1E88E5; text-align: center;}
    .stButton>button {background-color: #1E88E5; color: white; height: 3em;}
</style>
""", unsafe_allow_html=True)

# Sidebar - Ausführliche Anleitung
with st.sidebar:
    st.header("📖 So funktioniert's")
    st.markdown("""
    ### Anleitung
    
    1. **Video aufnehmen**  
       Gelben Tennisball als Pendel, statische Kamera, gute Beleuchtung.
    
    2. **Video hochladen**
    
    3. **Pendellänge** eingeben (Aufhängepunkt → Ballmitte)
    
    4. **Analyse starten**
    
    **Zwei KI-Säulen:**
    - **Säule A**: Klassische Computer Vision (Farb-Tracking)
    - **Säule B**: Selbsttrainiertes neuronales Netz (Teachable Machine)
    """)
    
    st.info("Diese App erfüllt die zweisäulige KI-Strategie der Klausurersatzleistung.")

st.title("🎾 Pendel-Analyse AI")
st.subheader("KI-gestützte Auswertung von Pendelbewegungen")

col1, col2 = st.columns([3, 2])

with col1:
    video_file = st.file_uploader("**MP4 Video hochladen**", type=["mp4", "mov"])

with col2:
    length = st.number_input("**Pendellänge (m)**", min_value=0.3, value=1.0, step=0.05)

use_ml = st.checkbox("**🤖 Säule B: Selbsttrainiertes ML-Modell aktivieren**", value=True)

if video_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    tfile.write(video_file.read())
    
    st.video(tfile.name)

    if st.button("🚀 Analyse starten", type="primary", use_container_width=True):
        with st.spinner("Video wird analysiert..."):
            from utils.video_processing import track_pendulum
            from utils.physics import analyze_motion
            from utils.ml_model import classify_states

            # === Säule A: Computer Vision ===
            positions, times = track_pendulum(tfile.name)
            period, frequency, g = analyze_motion(times, positions, length)

            st.success("✅ Analyse abgeschlossen!")

            # Ergebnisse
            c1, c2, c3 = st.columns(3)
            c1.metric("**Periodendauer**", f"{period:.3f} s")
            c2.metric("**Frequenz**", f"{frequency:.3f} Hz")
            c3.metric("**g (berechnet)**", f"{g:.3f} m/s²")

            # Plot
            st.subheader("📈 Positionsverlauf über die Zeit")
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(times, positions, 'b-', linewidth=2.5)
            ax.set_xlabel("Zeit (Sekunden)")
            ax.set_ylabel("Horizontale Position (Pixel)")
            ax.grid(True)
            st.pyplot(fig)

            # === Säule B: ML-Modell ===
            if use_ml:
                st.subheader("🤖 Vergleich: Selbsttrainiertes Modell")
                states = classify_states(tfile.name)
                
                # Einfache Statistik
                if len(states) > 0:
                    unique, counts = np.unique(states, return_counts=True)
                    st.write("**Erkannte Zustände:**", dict(zip(unique, counts)))
