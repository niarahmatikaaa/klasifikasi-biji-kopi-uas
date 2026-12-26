from pathlib import Path
import base64
import io
import shutil
import tempfile

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Kopi Classify",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "D:\Projek_UAS_DeepLearning_Kel12\ModelKlasifikasi_Jenis_Biji_Kopi_MobileNetV2.keras"

def cari_model():
    # Cari file model di folder model/ lalu di folder app.py, apa pun nama filenya
    for folder in (MODEL_DIR, BASE_DIR):
        files = sorted(p for p in folder.glob("*.keras*") if p.is_file())
        if files:
            return files[0]
    return None


MODEL_PATH = cari_model()

# LOKASI FOTO BACKGROUND BERANDA
BACKGROUND_PATH = BASE_DIR / "assets" / "backround.jpeg"

# Membaca foto dan mengubahnya menjadi base64 agar bisa digunakan di CSS
if BACKGROUND_PATH.exists():
    background_image = base64.b64encode(
        BACKGROUND_PATH.read_bytes()
    ).decode("utf-8")

    BACKGROUND_CSS = f'url("data:image/jpeg;base64,{background_image}")'
else:
    BACKGROUND_CSS = "none"


CLASS_NAMES = ["Arabika", "Liberika", "Robusta"]

INFO = {
    "Arabika": {
        "latin": "Coffea arabica",
        "slogan": "Asam segar dan kaya aroma",
        "intro": "Kopi yang paling banyak diproduksi di dunia dan umum dipakai untuk specialty coffee.",
        "fakta": [
            ("Kafein", "0,9–1,5%"),
            ("Ketinggian", "1.000–2.000 mdpl"),
            ("Buah matang", "6–9 bulan"),
            ("Asal", "Ethiopia")
        ],
        "rasa": "Asam segar · Buah · Bunga · Cokelat",
        "daerah": "Gayo · Lintong · Ijen · Kintamani · Toraja",
        "tanaman": "Perdu berdaun kecil, suka suhu sejuk, dan rentan terhadap karat daun.",
        "biji": "Lonjong agak pipih, garis tengahnya berlekuk seperti huruf S.",
        "seduh": "V60 atau pour over dengan sangrai light hingga medium.",
        "ciri": [
            ("Bentuk", "Lonjong pipih"),
            ("Ukuran", "Sedang"),
            ("Garis tengah", "Berkelok S"),
            ("Ujung biji", "Membulat"),
            ("Permukaan", "Halus"),
            ("Warna mentah", "Hijau kebiruan"),
            ("Warna sangrai", "Cokelat merata"),
            ("Aroma sangrai", "Buah & bunga"),
            ("Mirip dengan", "Robusta"),
            ("Pembeda utama", "Biji memanjang dengan garis tengah berkelok"),
        ],
    },

    "Liberika": {
        "latin": "Coffea liberica",
        "slogan": "Unik dengan aroma nangka",
        "intro": "Jenis yang jarang ditemui. Di Indonesia ditanam untuk menggantikan Arabika yang terserang karat daun.",
        "fakta": [
            ("Kafein", "1,1–1,5%"),
            ("Ketinggian", "Dataran rendah"),
            ("Buah matang", "± 12 bulan"),
            ("Asal", "Afrika")
        ],
        "rasa": "Nangka · Kayu · Asap",
        "daerah": "Jambi · Kepulauan Meranti · Kalimantan",
        "tanaman": "Pohonnya tinggi, daun dan buahnya besar, serta bisa tumbuh di lahan gambut.",
        "biji": "Paling besar, sering tidak simetris, salah satu ujungnya agak runcing.",
        "seduh": "Kopi tubruk atau french press dengan sangrai medium.",
        "ciri": [
            ("Bentuk", "Lonjong asimetris"),
            ("Ukuran", "Paling besar"),
            ("Garis tengah", "Agak lurus"),
            ("Ujung biji", "Agak runcing"),
            ("Permukaan", "Agak kasar"),
            ("Warna mentah", "Cokelat muda"),
            ("Warna sangrai", "Kurang merata"),
            ("Aroma sangrai", "Nangka & asap"),
            ("Mirip dengan", "Arabika"),
            ("Pembeda utama", "Biji paling besar dengan ujung runcing"),
        ],
    },

    "Robusta": {
        "latin": "Coffea canephora",
        "slogan": "Pekat, pahit, dan kuat",
        "intro": "Banyak dipakai untuk kopi instan, campuran espresso, dan kopi susu.",
        "fakta": [
            ("Kafein", "1,7–3,5%"),
            ("Ketinggian", "0–900 mdpl"),
            ("Buah matang", "9–11 bulan"),
            ("Asal", "Afrika")
        ],
        "rasa": "Pahit · Pekat · Earthy",
        "daerah": "Lampung · Sumatera Selatan · Bengkulu · Temanggung · Flores",
        "tanaman": "Produktif, mudah dirawat, dan lebih tahan karat daun.",
        "biji": "Lebih kecil dan bulat, garis tengahnya cenderung lurus.",
        "seduh": "Kopi tubruk, Vietnam drip, atau espresso.",
        "ciri": [
            ("Bentuk", "Bulat cembung"),
            ("Ukuran", "Paling kecil"),
            ("Garis tengah", "Lurus"),
            ("Ujung biji", "Membulat"),
            ("Permukaan", "Cukup halus"),
            ("Warna mentah", "Hijau kecokelatan"),
            ("Warna sangrai", "Cokelat"),
            ("Aroma sangrai", "Kacang & tanah"),
            ("Mirip dengan", "Arabika"),
            ("Pembeda utama", "Biji membulat dengan garis tengah lurus"),
        ],
    },
}


# Riwayat training dari notebook (25 epoch awal + 18 epoch fine-tuning)
RIWAYAT = {
    "acc": [
        0.4772, 0.5746, 0.6148, 0.6349, 0.6667, 0.6963, 0.691,
        0.7122, 0.7069, 0.728, 0.7471, 0.7757, 0.746, 0.7725,
        0.7778, 0.7767, 0.782, 0.7841, 0.7767, 0.7799, 0.781,
        0.7841, 0.7915, 0.7926, 0.7767, 0.7894, 0.7894, 0.836,
        0.8212, 0.8529, 0.8402, 0.8381, 0.8423, 0.8614, 0.8698,
        0.8698, 0.8868, 0.8815, 0.8847, 0.8741, 0.9005, 0.8995,
        0.8952
    ],

    "val_acc": [
        0.5149, 0.5594, 0.6188, 0.6436, 0.6386, 0.6931, 0.6782,
        0.6931, 0.6436, 0.703, 0.703, 0.698, 0.7129, 0.6832,
        0.7228, 0.7079, 0.7426, 0.7079, 0.7525, 0.7574, 0.7376,
        0.7475, 0.7376, 0.7525, 0.7475, 0.7178, 0.7822, 0.7277,
        0.7673, 0.7376, 0.7723, 0.7871, 0.8069, 0.8218, 0.7921,
        0.8267, 0.8416, 0.7525, 0.7624, 0.797, 0.802, 0.8317,
        0.8168
    ],

    "loss": [
        1.0993, 0.9281, 0.8482, 0.7968, 0.7393, 0.7151, 0.704,
        0.653, 0.6557, 0.6432, 0.5969, 0.5793, 0.602, 0.5677,
        0.5546, 0.5555, 0.5509, 0.5217, 0.5369, 0.5406, 0.5334,
        0.5263, 0.5041, 0.5128, 0.5356, 0.5278, 0.4924, 0.4454,
        0.4563, 0.3925, 0.4061, 0.4188, 0.3787, 0.3525, 0.3349,
        0.3317, 0.3028, 0.3248, 0.2882, 0.3055, 0.2748, 0.2588,
        0.2564
    ],

    "val_loss": [
        0.9889, 0.8646, 0.8134, 0.7918, 0.78, 0.7178, 0.7087,
        0.6872, 0.7051, 0.662, 0.6661, 0.6568, 0.6383, 0.6965,
        0.6183, 0.654, 0.6298, 0.6373, 0.6014, 0.5973, 0.6086,
        0.6053, 0.6084, 0.6024, 0.5996, 0.6314, 0.5527, 0.6242,
        0.5484, 0.5842, 0.5428, 0.4983, 0.4855, 0.4448, 0.4923,
        0.4297, 0.3965, 0.526, 0.5785, 0.4675, 0.4482, 0.3977,
        0.4238
    ],
}


LOGO = (
    '<svg viewBox="0 0 100 100" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M51 9C30 18 17 39 20 59C23 79 42 91 59 83C80 73 88 48 77 29C70 17 61 12 51 9Z" '
    'stroke="#F4EDDF" stroke-width="7"/>'
    '<path d="M65 17C53 34 44 55 35 79" stroke="#F4EDDF" stroke-width="6" stroke-linecap="round"/></svg>'
)


# ---------- CSS UTAMA ----------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bitter:ital,wght@0,400;0,600;1,400&family=Big+Shoulders+Display:wght@800&display=swap');

.stApp {{
    background: #fff;
    color: #292326;
    font-family: 'Bitter', serif;
}}

#MainMenu, footer, header {{
    visibility: hidden;
}}

.stApp .block-container {{
    max-width: 1200px;
    padding-top: 90px;
    padding-bottom: 0;
}}

.stApp h1, .stApp h2, .stApp h3 {{
    font-family: 'Big Shoulders Display', sans-serif !important;
    color: #74151D;
}}

.stApp [data-testid="stMarkdownContainer"] p,
.stApp label p {{
    color: #393235;
    font-family: 'Bitter', serif;
}}

/* MENU */
.stApp .st-key-nav {{
    position: fixed;
    top: 0;
    left: 50%;
    transform: translateX(-50%);
    z-index: 999999;
    width: min(1040px, calc(100% - 2rem)) !important;
    background: linear-gradient(100deg, #4E080E, #8F111B 55%, #6F0D15);
    padding: 14px 0 10px;
    border-bottom: 3px solid #D9A5A8;
    box-shadow: 0 8px 24px rgba(60,8,12,.35);
}}

.st-key-nav [data-testid="stMarkdownContainer"] {{
    margin-bottom: 0;
}}

.brand {{
    display: flex;
    gap: 10px;
    align-items: center;
    white-space: nowrap;
}}

.brand b {{
    font: 800 30px 'Big Shoulders Display', sans-serif;
    color: #fff;
}}

.logo-box {{
    width: 40px;
    height: 40px;
    flex: none;
    background: rgba(255,255,255,.14);
    border: 1px solid rgba(244,237,223,.5);
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
}}

.logo-box svg {{
    width: 25px;
    height: 25px;
}}

.stApp .st-key-nav button {{
    background: transparent !important;
    border: 0 !important;
    border-bottom: 3px solid transparent !important;
    border-radius: 0;
    box-shadow: none !important;
}}

.stApp .st-key-nav button p {{
    color: #E9D3D5 !important;
    white-space: nowrap;
    font-size: 14px;
}}

.stApp .st-key-nav button[kind="primary"],
.stApp .st-key-nav button:hover {{
    border-bottom-color: #F4EDDF !important;
}}

.stApp .st-key-nav button[kind="primary"] p,
.stApp .st-key-nav button:hover p {{
    color: #fff !important;
    font-weight: 600;
}}

.stApp .st-key-nav:has(button:hover) button[kind="primary"]:not(:hover) {{
    border-bottom-color: transparent !important;
}}

.stApp .st-key-nav:has(button:hover) button[kind="primary"]:not(:hover) p {{
    color: #E9D3D5 !important;
}}

/* BERANDA */
.stApp .st-key-home {{
    height: calc(100vh - 160px);
    min-height: 380px;
    justify-content: center;
    align-items: center;
    gap: 20px;
    padding: 24px;
    background:
        linear-gradient(rgba(22,8,6,.72), rgba(22,8,6,.48)),
        {BACKGROUND_CSS} center / cover no-repeat;
}}

.hero {{
    text-align: center;
    width: 100%;
}}

.stApp .hero h1 {{
    color: #fff !important;
    font-size: clamp(44px, 12vh, 92px);
    line-height: 1;
    padding: 0;
    text-align: center;
}}

.stApp .hero p {{
    color: #fff !important;
    font-size: 18px;
    line-height: 1.7;
    max-width: 540px;
    margin: 18px auto 0;
    text-align: center;
}}

/* UPLOAD DAN ANALISIS */
.stApp .st-key-analisis button {{
    background: #8F111B !important;
    border: 0;
    min-height: 48px;
}}

.stApp .st-key-analisis button p {{
    color: #fff !important;
}}

[data-testid="stFileUploaderDropzone"] {{
    background: #FAF6F6 !important;
    border: 2px dashed #8F111B;
}}

.stApp [data-testid="stFileUploaderDropzone"] button {{
    background: #8F111B !important;
    border: 0 !important;
}}

.stApp [data-testid="stFileUploaderDropzone"] button,
.stApp [data-testid="stFileUploaderDropzone"] button * {{
    color: #fff !important;
}}

[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small {{
    color: #5B4B4D;
}}

.result {{
    text-align: center;
    margin: 10px 0 24px;
}}

.result strong {{
    display: block;
    font: 800 64px 'Big Shoulders Display', sans-serif;
    color: #8F111B;
}}

.result span {{
    font-size: 28px;
}}

[data-baseweb="tab-highlight"] {{
    background: #8F111B !important;
}}

.foot {{
    margin-top: 40px;
    padding: 16px 0;
    font-size: 14px;
    color: #81777A;
    text-align: center;
}}

/* SPLASH SCREEN */
.splash {{
    position: fixed;
    inset: 0;
    z-index: 10000000;
    background: #8F111B;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    animation: out .6s ease 2.8s forwards;
}}

.splash-logo {{
    width: 130px;
    height: 130px;
    border-radius: 38px;
    background: #6F0D15;
    display: flex;
    align-items: center;
    justify-content: center;
    animation: logoIn .9s cubic-bezier(.2,1.6,.4,1) both;
}}

.splash-logo svg {{
    width: 84px;
    height: 84px;
}}

.splash-name {{
    font: 800 40px 'Big Shoulders Display', sans-serif;
    color: #fff;
    margin-top: 22px;
    animation: rise .8s .5s both;
}}

.splash i {{
    position: absolute;
    top: -40px;
    width: 18px;
    height: 26px;
    border-radius: 50%;
    background: #D9A5A8;
    animation: fall 2.4s ease-in both;
}}

@keyframes out {{
    to {{ opacity: 0; visibility: hidden; }}
}}

@keyframes logoIn {{
    from {{ opacity: 0; transform: scale(.3) rotate(-90deg); }}
}}

@keyframes rise {{
    from {{ opacity: 0; transform: translateY(20px); }}
}}

@keyframes fall {{
    to {{ transform: translateY(110vh) rotate(420deg); }}
}}

@media (max-width:1000px) {{
    .brand b {{ font-size: 20px; }}
    .stApp .st-key-nav button p {{
        font-size: 12px;
        white-space: normal;
    }}
}}

@media (max-width:640px) {{
    .stApp .st-key-nav {{
        position: static;
        transform: none;
        width: 100% !important;
    }}

    .stApp .block-container {{
        padding-top: 10px;
    }}
}}
</style>
""", unsafe_allow_html=True)


# ---------- CSS TAMBAHAN ----------
st.markdown("""
<style>

/* MENU SELEBAR LAYAR */
.stApp .st-key-nav {
    left: 0;
    right: 0;
    transform: none;
    width: auto !important;
    height: 76px;
    justify-content: center;
    padding: 0 max(24px, calc(50% - 560px));
}

.stApp .block-container {
    max-width: 1168px;
    padding-top: 88px;
}

/* Elemen tak terlihat */
.stApp .element-container:has(style),
.stApp .stElementContainer:has(style) {
    display: none;
}

.stApp .element-container:has(.splash),
.stApp .stElementContainer:has(.splash),
.stApp .stLayoutWrapper:has(>.st-key-nav) {
    position: absolute;
}

.stApp h2 {
    padding-top: 0;
}

/* BERANDA */
.stApp .st-key-home {
    position: fixed;
    top: 76px;
    left: 0;
    right: 0;
    bottom: 0;
    width: auto !important;
    height: auto !important;
    min-height: 0;
    z-index: 100;
    gap: 32px;
    overflow: auto;
    justify-content: safe center;
}

.st-key-home>div {
    width: 100% !important;
}

.stApp .hero h1 {
    font-size: clamp(48px, min(10vw, 18vh), 150px);
}

.stApp .hero p {
    font-size: clamp(17px, 1.6vw, 24px);
    max-width: 760px;
}

/* TOMBOL MULAI KLASIFIKASI */
.stApp .st-key-home_cta {
    width: 260px !important;
    margin: 0 auto;
}

.stApp .st-key-home_cta button {
    width: 100% !important;
    min-height: 52px !important;
    padding: 10px 22px !important;
    background: #8F111B !important;
    border: 1px solid #8F111B !important;
    border-radius: 5px !important;
    box-shadow: none !important;
    transition: background 0.2s ease, transform 0.2s ease;
}

.stApp .st-key-home_cta button p {
    color: #F4EDDF !important;
    font-family: 'Bitter', serif !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    letter-spacing: 0.2px;
    white-space: nowrap;
}

.stApp .st-key-home_cta button:hover {
    background: rgba(255,255,255,.94) !important;
    border-color: rgba(255,255,255,.94) !important;
    transform: translateY(-1px);
}

.stApp .st-key-home_cta button:hover p {
    color: #8F111B !important;
}

/* LAYAR HP */
@media (max-width:640px) {
    .stApp .st-key-nav {
        position: static;
        height: auto;
        padding: 8px 0;
    }

    .stApp .block-container {
        padding-top: 12px;
    }

    .stApp .st-key-home {
        position: static;
        min-height: 75vh;
    }
}

</style>
""", unsafe_allow_html=True)


# ---------- CSS HIASAN ----------
st.markdown("""<style>
@keyframes naik{from{opacity:0;transform:translateY(16px)}}
@keyframes ayun{50%{transform:translateY(-14px) rotate(12deg)}}

/* Banner judul halaman */
.banner{position:relative;overflow:hidden;border-radius:18px;padding:26px 32px;margin-bottom:8px;
background:linear-gradient(120deg,#5E0B12,#8F111B 60%,#A8252F);box-shadow:0 14px 30px rgba(116,21,29,.25);animation:naik .5s both}
.stApp .banner h1{color:#fff!important;font-size:46px;line-height:1.1;padding:0;margin:0;position:relative;z-index:1}
.stApp .banner p{color:#F4EDDF!important;margin:6px 0 0;position:relative;z-index:1;max-width:620px}
.banner svg{position:absolute;width:90px;height:108px;opacity:.22;right:40px;top:-18px;transform:rotate(28deg)}
.banner svg+svg{right:150px;top:50px;width:62px;height:74px;transform:rotate(-35deg)}
.banner svg+svg+svg{right:-12px;top:62px;width:76px;height:92px;transform:rotate(-12deg)}

/* Beranda */
.stApp .hero h1{font-size:clamp(46px,min(8vw,13vh),112px);text-shadow:0 6px 24px rgba(0,0,0,.55)}
.stApp .hero p{font-size:clamp(16px,1.3vw,20px);text-shadow:0 2px 10px rgba(0,0,0,.6)}
.stApp .st-key-home{gap:clamp(24px,5vh,48px);padding:24px}
/* Streamlit memberi margin bawah negatif, ini yang membuat elemen saling menempel */
.stApp .st-key-home [data-testid="stMarkdownContainer"]{margin-bottom:0}
.stApp .hero p{margin-top:12px}
.stApp .st-key-home_cta button{box-shadow:0 10px 24px rgba(0,0,0,.4)!important}
.jenis{display:grid;grid-template-columns:repeat(3,minmax(0,260px));gap:16px;justify-content:center}
.jenis div{display:flex;gap:14px;align-items:center;text-align:left;padding:12px 18px;border-radius:14px;
background:rgba(255,255,255,.94);box-shadow:0 12px 26px rgba(0,0,0,.35);animation:naik .6s both;transition:transform .2s}
.jenis div:nth-child(2){animation-delay:.15s}
.jenis div:nth-child(3){animation-delay:.3s}
.jenis div:hover{transform:translateY(-5px)}
.jenis svg{width:36px;height:44px;flex:none}
.jenis b{display:block;font:800 24px 'Big Shoulders Display',sans-serif;color:#8F111B}
.jenis small{color:#5B4B4D}
.stApp .st-key-home_cta{width:200px!important}
.stApp .st-key-home_cta button{min-height:44px!important;padding:6px 16px!important}
.stApp .st-key-home_cta button p{font-size:14px!important}

/* Klasifikasi */
.stApp [data-testid="stFileUploaderDropzone"]{border-radius:16px;padding:28px}
.stApp [data-testid="stImage"] img{border-radius:16px;box-shadow:0 12px 28px rgba(41,35,38,.18)}
.kartu{border:1px solid #EFE3E4;border-radius:16px;padding:22px 24px;background:#fff;
box-shadow:0 10px 28px rgba(116,21,29,.10);animation:naik .5s both;margin-bottom:14px}
.langkah{display:flex;gap:16px;align-items:center;padding:12px 0;border-bottom:1px solid #F0E8E9}
.langkah:last-child{border:0}
.langkah b{width:42px;height:42px;flex:none;border-radius:50%;background:#8F111B;color:#fff;
display:flex;align-items:center;justify-content:center;font:800 22px 'Big Shoulders Display',sans-serif}
.tips{display:flex;flex-wrap:wrap;gap:8px}
.tips span{background:#FAF0F0;color:#74151D;border-radius:30px;padding:7px 14px;font-size:13px}
.hasil{display:flex;gap:20px;align-items:center}
.hasil svg{width:80px;height:96px;flex:none}
.hasil strong{display:block;font:800 56px/1 'Big Shoulders Display',sans-serif;color:#8F111B}
.batang{display:grid;grid-template-columns:80px 1fr 70px;gap:12px;align-items:center;margin:10px 0;font-size:14px}
.batang i{display:block;height:10px;background:#F3EAEB;border-radius:10px;overflow:hidden}
.batang i s{display:block;height:100%;background:linear-gradient(90deg,#8F111B,#C8434F);border-radius:10px}
.batang em{font-style:normal;text-align:right}

/* Ciri-ciri biji */
.judul-ciri{display:block;font:800 28px 'Big Shoulders Display',sans-serif;color:#8F111B;margin-bottom:12px}
.ciri-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.ciri{background:#FAF6F6;border-radius:12px;padding:12px 8px;text-align:center}
.ciri small{display:block;color:#81777A;font-size:12px}
.ciri b{display:block;color:#74151D;font-size:15px;line-height:1.35;margin-top:4px}
.ciri:last-child{grid-column:1/-1;background:#8F111B}
.ciri:last-child small,.ciri:last-child b{color:#fff}
.catatan-ciri{display:block;margin-top:10px;color:#81777A;font-size:12px}
.stApp [data-testid="stImage"] img{height:360px!important;width:100%!important;object-fit:contain;background:#fff}
.stApp [data-testid="stElementContainer"]:has([data-testid="stImage"]),
.stApp [data-testid="stFullScreenFrame"],.stApp [data-testid="stFullScreenFrame"]>div,
.stApp [data-testid="stImage"],.stApp [data-testid="stImageContainer"]{width:100%!important;max-width:100%!important}
@media (max-width:640px){.ciri-grid{grid-template-columns:1fr 1fr}}

/* Jenis Kopi dan Tentang Model */
.stApp .jk-top{background:linear-gradient(120deg,#FAF3EC,#FBF0F1);border-radius:18px;padding:24px 32px;margin:14px 0}
.jk-top svg{filter:drop-shadow(0 10px 10px rgba(60,30,20,.3));animation:ayun 5s ease-in-out infinite}
.stApp .jk-facts,.stApp .tm-facts{border:0;padding:4px 0 12px;gap:14px}
.jk-facts>div,.tm-facts>div{background:#fff;border-radius:14px;border-top:4px solid #8F111B;padding:14px 18px;
box-shadow:0 8px 22px rgba(116,21,29,.10);transition:transform .2s}
.jk-facts>div:hover,.tm-facts>div:hover{transform:translateY(-4px)}
.stApp .jk-row{padding:14px 18px;border:0;border-radius:10px}
.jk-row:nth-child(odd){background:#FAF6F6}
.stApp [data-testid="stHeading"] h3{border-left:5px solid #8F111B;padding:2px 0 2px 12px;margin-top:18px}
.stApp .foot{border-top:1px solid #E9DDDE}

/* Menu tanpa garis, tidak ada celah dengan isi di bawahnya */
.stApp .st-key-nav{border:0!important;height:76px;padding:0 40px}
.stApp .st-key-home{top:75px}
/* Isi halaman selebar menu */
.stApp .block-container{max-width:100%!important;padding-left:40px;padding-right:40px}

@media (max-width:640px){
.banner{padding:20px}.stApp .banner h1{font-size:34px}.banner svg{opacity:.12}
.jenis{grid-template-columns:1fr;padding:0 8px}
.stApp .st-key-nav{height:auto;padding:8px 16px}
.stApp .block-container{padding-left:16px;padding-right:16px}
}
</style>""", unsafe_allow_html=True)


# ---------- CSS KHUSUS HP ----------
st.markdown("""<style>
@media (max-width:640px){
.stApp .st-key-nav{padding:8px 6px!important}
.stApp .st-key-nav [data-testid="stHorizontalBlock"]{flex-direction:row!important;flex-wrap:wrap!important;gap:0!important;row-gap:4px!important}
.stApp .st-key-nav [data-testid="stColumn"]{min-width:0!important;width:auto!important;flex:1 1 20%!important}
.stApp .st-key-nav [data-testid="stColumn"]:first-child{flex:0 0 100%!important;padding-left:8px}
.stApp .st-key-nav button{padding:4px 2px!important;min-height:36px!important}
.stApp .st-key-nav button p{font-size:11.5px!important;white-space:normal!important;overflow:visible!important;line-height:1.25}
.stApp .st-key-nav button *{overflow:visible!important;text-overflow:clip!important;white-space:normal!important}
.brand b{font-size:24px}
.stApp .st-key-home{min-height:0!important;gap:18px!important;padding:24px 12px!important}
.stApp .hero h1{font-size:38px!important}
.stApp .hero p{font-size:15px!important}
.jenis{width:100%;gap:8px}
.jenis div{padding:8px 14px}
}
</style>""", unsafe_allow_html=True)

# ---------- HP: BERANDA PENUH ----------
st.markdown("""<style>
@media (max-width:640px){
.stApp .block-container:has(.st-key-home){padding:0!important}
.stApp .block-container:has(.st-key-home)>div{gap:0!important}
.stApp .st-key-home{width:100%!important;min-height:calc(100vh - 96px)!important;min-height:calc(100dvh - 96px)!important;justify-content:center!important}
}
</style>""", unsafe_allow_html=True)
# ---------- HP: HEADER DIAM DI ATAS ----------
st.markdown("""<style>
@media (max-width:640px){
.stApp .st-key-nav{
    position:fixed!important;
    top:0;
    left:0;
    right:0;
    width:auto!important;
    height:104px!important;
    justify-content:center;
    z-index:999999;
}
/* beri ruang supaya isi tidak ketutup header */
.stApp .block-container{padding-top:116px!important}
.stApp .block-container:has(.st-key-home){padding:104px 0 0!important}
.stApp .st-key-home{
    min-height:calc(100vh - 104px)!important;
    min-height:calc(100dvh - 104px)!important;
}
}
</style>""", unsafe_allow_html=True)

# ---------- FLASH SCREEN ----------
if "splash_done" not in st.session_state:
    st.session_state.splash_done = True

    beans = "".join(
        f'<i style="left:{x}%;animation-delay:{d}s"></i>'
        for x, d in [(8, 0), (22, .5), (36, .2), (63, .7), (77, .1), (91, .4)]
    )

    st.markdown(
        f'<div class="splash">{beans}<div class="splash-logo">{LOGO}</div>'
        '<div class="splash-name">Kopi Classify</div></div>',
        unsafe_allow_html=True
    )


@st.cache_resource
def load_model():
    path = MODEL_PATH
    if path.suffix != ".keras":  # misalnya tersimpan sebagai .keras.zip
        path = Path(tempfile.gettempdir()) / "model_kopi.keras"
        shutil.copyfile(MODEL_PATH, path)
    return tf.keras.models.load_model(path)


def predict_coffee(data):
    # Sama dengan sel prediksi di Colab
    array = tf.io.decode_image(data, channels=3, expand_animations=False)
    array = tf.image.central_crop(array, 0.70)
    array = tf.image.resize(array, (224, 224))

    array = tf.keras.applications.mobilenet_v2.preprocess_input(
        tf.cast(array, tf.float32)
    )

    probs = load_model().predict(
        tf.expand_dims(array, 0),
        verbose=0
    )[0]

    if len(probs) != len(CLASS_NAMES):
        raise ValueError("Output model harus 3 kelas.")

    return [float(p) for p in probs]


def bean(name):
    body = {
        "Arabika": "M16 60a34 52 0 1 0 68 0a34 52 0 1 0-68 0Z",
        "Liberika": "M58 0C98 28 94 92 58 118C20 124 6 92 12 60C18 28 36 10 58 0Z",
        "Robusta": "M10 60a40 44 0 1 0 80 0a40 44 0 1 0-80 0Z"
    }[name]

    line = {
        "Arabika": "M52 10C28 36 72 76 48 112",
        "Liberika": "M56 6C46 40 56 80 50 112",
        "Robusta": "M50 18L50 102"
    }[name]

    return (
        f'<svg viewBox="0 0 100 120"><path d="{body}" fill="#6B4228"/>'
        f'<path d="{line}" fill="none" stroke="#fff" stroke-width="4"/></svg>'
    )


def banner(judul, teks):
    hiasan = bean("Arabika") + bean("Liberika") + bean("Robusta")
    st.markdown(f'<div class="banner">{hiasan}<h1>{judul}</h1><p>{teks}</p></div>', unsafe_allow_html=True)


def go(page):
    st.session_state.page = page


def simpan_foto():
    # Foto disimpan sendiri supaya tidak hilang saat pindah halaman
    f = st.session_state.get("uploader")
    st.session_state.pop("probs", None)
    if f:
        st.session_state.foto = f.getvalue()
    else:
        st.session_state.pop("foto", None)


def hapus_foto():
    st.session_state.pop("foto", None)
    st.session_state.pop("probs", None)


# ---------- MENU ----------
st.session_state.setdefault("page", "Beranda")

MENU = ["Beranda", "Klasifikasi", "Jenis Kopi", "Tentang Model"]

with st.container(key="nav"):
    cols = st.columns(
        [2.6, 1, 1.1, 1.1, 1.3],
        vertical_alignment="center"
    )

    cols[0].markdown(
        f'<div class="brand"><div class="logo-box">{LOGO}</div>'
        '<b>Kopi Classify</b></div>',
        unsafe_allow_html=True
    )

    for col, label in zip(cols[1:], MENU):
        col.button(
            label,
            key=f"nav_{label}",
            on_click=go,
            args=(label,),
            use_container_width=True,
            type="primary" if st.session_state.page == label else "secondary"
        )

page = st.session_state.page


# ---------- BERANDA ----------
if page == "Beranda":

    with st.container(key="home"):

        st.markdown(
            '<div class="hero">'
            '<h1>Biji Kopi Apa Ini?</h1>'
            '<p>Unggah foto biji kopimu dan kenali jenisnya: '
            'Arabika, Liberika, atau Robusta.</p>'
            '</div>',
            unsafe_allow_html=True
        )

        kartu = "".join(
            f'<div>{bean(n)}<span><b>{n}</b><small>{INFO[n]["slogan"]}</small></span></div>'
            for n in CLASS_NAMES
        )
        st.markdown(
            f'<div class="jenis">{kartu}</div>',
            unsafe_allow_html=True
        )

        st.button(
            "Mulai Klasifikasi",
            key="home_cta",
            on_click=go,
            args=("Klasifikasi",)
        )


# ---------- KLASIFIKASI ----------
elif page == "Klasifikasi":

    banner("Klasifikasi biji kopi", "Unggah satu foto, lalu biarkan model menebak jenisnya.")

    left, right = st.columns(2, gap="large")

    with left:

        st.file_uploader(
            "Pilih gambar biji kopi",
            type=["jpg", "jpeg", "png"],
            key="uploader",
            on_change=simpan_foto
        )

        image = None
        foto = st.session_state.get("foto")

        if foto:
            try:
                image = ImageOps.exif_transpose(
                    Image.open(io.BytesIO(foto))
                ).convert("RGB")

                st.image(
                    image,
                    use_container_width=True
                )

                st.button("Hapus foto", on_click=hapus_foto, use_container_width=True)

            except Exception:
                st.error("Gambar tidak bisa dibaca. Coba file lain.")

    with right:

        if image is None:
            langkah = "".join(
                f'<div class="langkah"><b>{n}</b><span>{t}</span></div>'
                for n, t in enumerate(["Unggah foto biji kopi", "Tekan tombol Analisis Gambar",
                                       "Lihat jenis dan tingkat keyakinannya"], 1)
            )
            st.markdown(
                f'<div class="kartu">{langkah}</div>'
                '<div class="tips"><span>Cahaya terang</span><span>Tidak buram</span>'
                '<span>Biji di tengah foto</span><span>Latar polos</span></div>',
                unsafe_allow_html=True
            )

        elif st.button(
            "Analisis Gambar",
            key="analisis",
            use_container_width=True
        ):

            if MODEL_PATH is None:
                st.error(f"File model belum ditemukan. Taruh file .keras di folder: {MODEL_DIR}")

            else:
                try:
                    with st.spinner("Sedang menganalisis..."):
                        st.session_state.probs = predict_coffee(foto)

                except Exception as e:
                    st.error(f"Terjadi kesalahan saat prediksi: {e}")

        if "probs" in st.session_state:

            probs = st.session_state.probs
            best = int(np.argmax(probs))

            nama = CLASS_NAMES[best]
            batang = "".join(
                f'<div class="batang"><b>{n}</b><i><s style="width:{p * 100:.2f}%"></s></i>'
                f'<em>{p * 100:.2f}%</em></div>'
                for n, p in zip(CLASS_NAMES, probs)
            )
            ciri = "".join(
                f'<div class="ciri"><small>{a}</small><b>{b}</b></div>'
                for a, b in INFO[nama]["ciri"]
            )
            st.markdown(
                f'<div class="kartu"><div class="hasil">{bean(nama)}<div><small>Hasil prediksi</small>'
                f'<strong>{nama}</strong><span>Keyakinan {probs[best] * 100:.2f}%</span></div></div>'
                f'{batang}</div>'
                f'<div class="kartu"><span class="judul-ciri">Ciri-ciri biji {nama}</span>'
                f'<div class="ciri-grid">{ciri}</div>'
                '<span class="catatan-ciri">Ciri umum jenis ini, bukan hasil pengukuran dari foto.</span></div>',
                unsafe_allow_html=True
            )

            st.caption(
                "Hasil model bukan jaminan. Gambar selain kopi tetap masuk salah satu kelas."
            )

            with left:
                st.markdown(
                    f'<div class="kartu"><b>Rasa:</b> {INFO[nama]["rasa"]}<br>'
                    f'<b>Saran seduh:</b> {INFO[nama]["seduh"]}</div>',
                    unsafe_allow_html=True
                )

# ---------- JENIS KOPI ----------
elif page == "Jenis Kopi":

    st.markdown("""
    <style>
    .jk-top {
        display: flex;
        gap: 32px;
        align-items: center;
        padding: 20px 0 24px;
    }

    .jk-top svg {
        width: 100px;
        height: 120px;
        flex: none;
    }

    .stApp .jk-top .jk-name {
        font: 800 56px/1 'Big Shoulders Display', sans-serif;
        color: #8F111B;
    }

    .stApp .jk-top p {
        margin: 10px 0 0;
        line-height: 1.7;
    }

    .jk-facts {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 20px;
        padding: 18px 0;
        border-top: 2px solid #8F111B;
        border-bottom: 1px solid #E9DDDE;
    }

    .jk-facts small {
        display: block;
        color: #81777A;
        font-size: 14px;
    }

    .jk-facts b {
        display: block;
        font: 800 28px/1.2 'Big Shoulders Display', sans-serif;
        color: #74151D;
    }

    .jk-row {
        display: grid;
        grid-template-columns: 240px 1fr;
        gap: 24px;
        align-items: baseline;
        padding: 14px 0;
        border-bottom: 1px solid #E9DDDE;
    }

    .jk-row b {
        font: 800 22px 'Big Shoulders Display', sans-serif;
        color: #8F111B;
    }

    .jk-row span {
        line-height: 1.7;
    }

    @media (max-width:640px) {
        .jk-top {
            flex-direction: column;
            gap: 16px;
            text-align: center;
        }

        .jk-facts {
            grid-template-columns: 1fr 1fr;
        }

        .jk-row {
            grid-template-columns: 1fr;
            gap: 4px;
        }
    }
    </style>
    """, unsafe_allow_html=True)

    banner("Mengenal jenis biji kopi", "Ciri, rasa, dan asal tiga jenis kopi yang dikenali aplikasi ini.")

    for tab, name in zip(st.tabs(CLASS_NAMES), CLASS_NAMES):

        k = INFO[name]

        facts = "".join(
            f'<div><small>{a}</small><b>{b}</b></div>'
            for a, b in k["fakta"]
        )

        items = [
            ("Tanaman", k["tanaman"]),
            ("Ciri biji", k["biji"]),
            ("Karakter rasa", k["rasa"]),
            ("Saran seduh", k["seduh"]),
            ("Daerah di Indonesia", k["daerah"])
        ]

        rows = "".join(
            f'<div class="jk-row"><b>{a}</b><span>{b}</span></div>'
            for a, b in items
        )

        with tab:

            st.markdown(
                f'<div class="jk-top">{bean(name)}<div>'
                f'<div class="jk-name">{name}</div>'
                f'<i>{k["latin"]}</i>'
                f'<p><b>{k["slogan"]}.</b> {k["intro"]}</p>'
                f'</div></div>'
                f'<div class="jk-facts">{facts}</div>'
                f'<div>{rows}</div>',
                unsafe_allow_html=True
            )

    st.caption(
        "Angka adalah kisaran umum, dapat berbeda menurut varietas dan lingkungan."
    )


# ---------- TENTANG MODEL ----------
else:

    st.markdown("""
    <style>
    .tm-facts {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 20px;
        padding: 18px 0;
        border-top: 2px solid #8F111B;
        border-bottom: 1px solid #E9DDDE;
    }

    .tm-facts small {
        display: block;
        color: #81777A;
        font-size: 14px;
    }

    .tm-facts b {
        display: block;
        font: 800 32px/1.2 'Big Shoulders Display', sans-serif;
        color: #74151D;
    }

    .tm-flow {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
    }

    .tm-flow div {
        border-top: 3px solid #8F111B;
        background: #FAF6F6;
        padding: 10px 12px;
        font-size: 14px;
        line-height: 1.5;
    }

    .tm-flow b {
        display: block;
        font: 800 22px 'Big Shoulders Display', sans-serif;
        color: #8F111B;
    }

    .tm-scroll {
        overflow-x: auto;
    }

    .stApp .tm-scroll table {
        width: 100%;
        border-collapse: collapse;
        text-align: center;
        margin: 0;
    }

    .stApp .tm-scroll th,
    .stApp .tm-scroll td {
        border: 0;
        border-bottom: 1px solid #E9DDDE;
        padding: 10px;
        text-align: center;
    }

    .stApp .tm-scroll th {
        color: #74151D;
    }

    .stApp .tm-scroll td.ok {
        background: #8F111B;
        color: #fff;
        font-weight: 600;
    }

    @media (max-width:640px) {
        .tm-facts,
        .tm-flow {
            grid-template-columns: 1fr 1fr;
        }
    }
    </style>
    """, unsafe_allow_html=True)

    def tabel(rows):
        head = "".join(
            f"<th>{x}</th>"
            for x in rows[0]
        )

        body = "".join(
            "<tr>" + "".join(row) + "</tr>"
            for row in rows[1:]
        )

        st.markdown(
            f'<div class="tm-scroll"><table><tr>{head}</tr>{body}</table></div>',
            unsafe_allow_html=True
        )

    def sel(*values):
        return [f"<td>{v}</td>" for v in values]

    banner("Tentang model", "Klasifikasi jenis biji kopi menggunakan MobileNetV2 "
           "dengan transfer learning dari bobot ImageNet.")

    facts = [
        ("Akurasi data uji", "92,61%"),
        ("Loss data uji", "0,2423"),
        ("Total gambar", "1.350"),
        ("Jumlah kelas", "3")
    ]

    st.markdown(
        '<div class="tm-facts">'
        + "".join(
            f"<div><small>{a}</small><b>{b}</b></div>"
            for a, b in facts
        )
        + "</div>",
        unsafe_allow_html=True
    )

    st.subheader("Dataset")

    tabel([
        ["Kelas", "Training (70%)", "Validation (15%)", "Testing (15%)", "Total"],
        sel("Arabika", 315, 68, 67, 450),
        sel("Liberika", 315, 67, 68, 450),
        sel("Robusta", 315, 67, 68, 450),
        sel("Jumlah", 945, 202, 203, "1.350")
    ])

    st.subheader("Alur klasifikasi")

    steps = [
        "Foto RGB",
        "Crop tengah 70%",
        "Resize 224×224",
        "preprocess_input (-1 sampai 1)",
        "MobileNetV2",
        "Global Average Pooling",
        "Dropout 0,3",
        "Softmax 3 kelas"
    ]

    st.markdown(
        '<div class="tm-flow">'
        + "".join(
            f"<div><b>{n}</b>{x}</div>"
            for n, x in enumerate(steps, 1)
        )
        + "</div>",
        unsafe_allow_html=True
    )

    st.subheader("Proses training")

    st.write(
        "Augmentasi: flip horizontal, rotasi, dan zoom. "
        "Tahap pertama 25 epoch dengan MobileNetV2 dibekukan "
        "(Adam 0,001). Tahap kedua fine-tuning 30 layer terakhir "
        "(Adam 0,00001), berhenti di epoch ke-18 oleh early stopping."
    )

    epoch = range(1, len(RIWAYAT["acc"]) + 1)

    for col, title, a, b in zip(
        st.columns(2),
        ["Akurasi", "Loss"],
        ["acc", "loss"],
        ["val_acc", "val_loss"]
    ):

        with col:

            st.markdown(f"**{title}**")

            st.line_chart(
                {
                    "Epoch": list(epoch),
                    "Training": RIWAYAT[a],
                    "Validation": RIWAYAT[b]
                },
                x="Epoch",
                y=["Training", "Validation"],
                color=["#8F111B", "#C9A227"]
            )

    st.subheader("Confusion matrix (203 data uji)")

    matrix = [
        [62, 2, 3],
        [1, 63, 4],
        [3, 2, 63]
    ]

    tabel(
        [["Asli \\ Prediksi"] + CLASS_NAMES]
        +
        [
            [f"<td>{CLASS_NAMES[i]}</td>"]
            +
            [
                f'<td class="{"ok" if i == j else ""}">{v}</td>'
                for j, v in enumerate(row)
            ]
            for i, row in enumerate(matrix)
        ]
    )

    st.subheader("Evaluasi per kelas")

    tabel([
        ["Kelas", "Precision", "Recall", "F1-score"],
        sel("Arabika", "93,94%", "92,54%", "93,23%"),
        sel("Liberika", "94,03%", "92,65%", "93,33%"),
        sel("Robusta", "90,00%", "92,65%", "91,30%"),
        sel("Rata-rata", "92,66%", "92,61%", "92,62%")
    ])

    st.subheader("Keterbatasan")

    st.write(
        "Model hanya mengenal tiga kelas, sehingga foto selain biji kopi "
        "tetap dimasukkan ke salah satunya. Karena gambar di-crop di bagian "
        "tengah, letakkan biji kopi di tengah foto."
    )


# ---------- FOOTER ----------
if page != "Beranda":

    st.markdown(
        '<div class="foot">© 2026 Kopi Classify, Project Deep Learning</div>',
        unsafe_allow_html=True
    )
