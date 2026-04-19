# Load dependencies
import os
import re
import pandas as pd
import streamlit as st
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain.output_parsers import StructuredOutputParser, ResponseSchema
from langchain.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

llm_url = os.getenv("LLM_URL")
llm_model = os.getenv("LLM_MODEL")
llm_api_key = os.getenv("LLM_API_KEY")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif !important;
    background-color: #0a0c10;
    color: #e2e8f0;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 3rem 4rem 3rem; max-width: 960px; }

.hero {
    display: flex;
    align-items: center;
    gap: 1.2rem;
    margin-bottom: 1.5rem;
    padding-bottom: 1.5rem;
    border-bottom: 1px solid #1e2530;
}
.hero-icon { font-size: 2.8rem; line-height: 1; }
.hero-text h1 {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    margin: 0;
    background: linear-gradient(135deg, #38bdf8 0%, #818cf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.3px;
}
.hero-text p {
    margin: 0.2rem 0 0 0;
    font-size: 0.72rem;
    font-weight: 300;
    color: #4a5568;
    letter-spacing: 0.16em;
    text-transform: uppercase;
}

.info-banner {
    background: linear-gradient(135deg, #0f172a, #111827);
    border: 1px solid #1e3a5f;
    border-left: 3px solid #38bdf8;
    border-radius: 8px;
    padding: 0.8rem 1.2rem;
    margin-bottom: 1.8rem;
    font-size: 0.78rem;
    font-family: 'IBM Plex Mono', monospace;
    color: #7dd3fc;
}

.input-label {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #4a5568;
    margin-bottom: 0.4rem;
}

.stTextInput > div > div > input {
    background: #0f1520 !important;
    border: 1px solid #1e2a3a !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 1rem !important;
    padding: 0.7rem 1rem !important;
}
.stTextInput > div > div > input:focus {
    border-color: #38bdf8 !important;
    box-shadow: 0 0 0 3px rgba(56,189,248,0.08) !important;
}

.stButton > button {
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.08em !important;
    background: linear-gradient(135deg, #0ea5e9, #6366f1) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.6rem 1.8rem !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

.section-divider {
    height: 1px;
    background: linear-gradient(90deg, #1e2530, transparent);
    margin: 2rem 0;
}

.summary-header {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    margin: 2rem 0 1.2rem 0;
}
.summary-header h2 {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 1.3rem;
    font-weight: 700;
    margin: 0;
    color: #e2e8f0;
}
.summary-pill {
    background: #0f2a1a;
    color: #34d399;
    font-size: 0.65rem;
    font-weight: 600;
    font-family: 'IBM Plex Mono', monospace;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    border: 1px solid #065f46;
}
.translate-pill {
    background: #1a1a2e;
    color: #818cf8;
    font-size: 0.65rem;
    font-weight: 600;
    font-family: 'IBM Plex Mono', monospace;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    border: 1px solid #3730a3;
}

/* ── Accordion card ── */
.acc-card {
    background: #0d1117;
    border: 1px solid #1a2332;
    border-radius: 10px;
    margin-bottom: 0.5rem;
    overflow: hidden;
}
.acc-header {
    width: 100%;
    text-align: left;
    background: #0d1117;
    border: none;
    color: #94a3b8;
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.88rem;
    font-weight: 600;
    padding: 0.9rem 1.2rem;
    cursor: pointer;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.acc-body {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.85rem;
    line-height: 1.9;
    color: #94a3b8;
    white-space: pre-wrap;
    padding: 0.8rem 1.2rem 1rem 1.2rem;
    border-top: 1px solid #1a2332;
    background: #080c12;
}
</style>
""", unsafe_allow_html=True)

# ---- DUMMY DATA ----
DUMMY_DATA = {
    "1020548": {
        "columns": ["hc", "internacion_id", "tipo", "resumen", "ts", "nombre"],
        "rows": [
            ["HC-2024-001", "1020548", "INGRESO",
             "Paciente: María González López, 58 años, DNI 28.456.789. Antecedentes: HTA crónica (2015), DBT tipo 2 insulinodependiente (2019), colecistectomía laparoscópica (2018). Motivo: Dolor precordial opresivo 3 horas, irradiado a brazo izquierdo, sudoración fría y disnea.",
             "2024-03-10 08:30:00", "Dr. Carlos Méndez"],
            ["HC-2024-001", "1020548", "EVOLUCIÓN",
             "Diagnóstico: IAMCEST cara inferior. Secundario: HTA, DBT tipo 2. ECG: elevación ST DII-DIII-aVF. Troponina T: 2.8 ng/mL. Eco: FEVI 45%, hipocinesia pared inferior. Cateterismo: oclusión 90% ACD. Tratamiento: Angioplastia primaria + stent farmacoactivo ACD. Heparina IV. AAS 300mg + Ticagrelor 180mg. IECA + betabloqueante + estatina.",
             "2024-03-10 14:00:00", "Dr. Carlos Méndez"],
            ["HC-2024-001", "1020548", "ALTA",
             "Evolución: Hemodinámicamente estable 24hs post-procedimiento. Sin dolor precordial. ECG: desaparición supradesnivel ST. Complicaciones: Hematoma menor punción femoral. Bradicardia sinusal transitoria. Condición alta: Estable, afebril. TA 130/80, FC 72, SatO2 98%. Recomendaciones: AAS+Ticagrelor 12 meses, control cardiológico 7 días, dieta hiposódica, rehabilitación cardíaca 2 semanas.",
             "2024-03-14 10:00:00", "Dra. Ana Rodríguez"],
        ]
    },
    "1020549": {
        "columns": ["hc", "internacion_id", "tipo", "resumen", "ts", "nombre"],
        "rows": [
            ["HC-2024-002", "1020549", "INGRESO",
             "Paciente: Roberto Fernández Castro, 45 años, DNI 31.123.456. Sin antecedentes ni alergias. Motivo: Fiebre 39.2°C 4 días, tos productiva con expectoración amarillenta, dolor pleurítico derecho.",
             "2024-03-12 09:15:00", "Dra. Laura Pérez"],
            ["HC-2024-002", "1020549", "ALTA",
             "Diagnóstico: Neumonía lobar derecha NAC moderada PSI clase III. Tratamiento: Amoxicilina-clavulánico 1g IV c/8hs 5 días, oxigenoterapia 2L/min 48hs. Evolución: Afebril día 3, Rx mejorada, SatO2 97%. Sin complicaciones. Recomendaciones: Completar antibiótico 7 días, control médico 5 días, vacuna antineumocócica.",
             "2024-03-16 11:30:00", "Dra. Laura Pérez"],
        ]
    },
    "1020550": {
        "columns": ["hc", "internacion_id", "tipo", "resumen", "ts", "nombre"],
        "rows": [
            ["HC-2024-003", "1020550", "INGRESO",
             "Paciente: Jorge Alberto Ramírez, 67 años, DNI 15.789.234. Antecedentes: FA crónica (warfarina), HTA, dislipemia, tabaquismo 40 paquetes/año. Motivo: Hemiparesia derecha brusca 2 horas, afasia motora, desviación comisura labial izquierda.",
             "2024-04-02 07:45:00", "Dr. Miguel Herrera"],
            ["HC-2024-003", "1020550", "EVOLUCIÓN",
             "Diagnóstico: ACV isquémico territorio ACM izquierda. Secundario: FA, HTA, dislipemia. TC cráneo: hipodensidad ACM izquierda sin hemorragia. RMN: infarto córtico-subcortical frontal-parietal. Angio-TC: oclusión M1 izquierda. TEE: trombo orejuela izquierda. INR: 1.4. Tratamiento: Trombectomía mecánica TICI 2b, heparina IV, apixabán 72hs, fisioterapia + fonoaudiología día 2.",
             "2024-04-02 12:00:00", "Dr. Miguel Herrera"],
            ["HC-2024-003", "1020550", "ALTA",
             "Evolución: Mejoría neurológica progresiva. Fuerza MSD 3/5. Afasia en mejoría. Complicaciones: ITU por sonda vesical (ciprofloxacina 7 días), aspiración leve primeras 48hs. Condición alta: Estable neurológicamente, deambula con asistencia, TA 138/82. Recomendaciones: Apixabán 5mg c/12hs indefinido, rehabilitación neurológica, control neurológico 7 días, cese tabáquico, meta TA <130/80.",
             "2024-04-09 09:30:00", "Dr. Miguel Herrera"],
        ]
    },
    "1020551": {
        "columns": ["hc", "internacion_id", "tipo", "resumen", "ts", "nombre"],
        "rows": [
            ["HC-2024-004", "1020551", "INGRESO",
             "Paciente: Valentina Morales Ríos, 24 años, DNI 40.321.876. Antecedentes: Sin patologías previas. Alergia a penicilina (rash). Motivo: Dolor FID 18 horas, inicialmente periumbilical. Náuseas, vómitos x2, fiebre 38.1°C. McBurney positivo.",
             "2024-04-05 22:10:00", "Dra. Sofia Blanco"],
            ["HC-2024-004", "1020551", "EVOLUCIÓN",
             "Diagnóstico: Apendicitis aguda supurada Alvarado 9/10, sin perforación. GB 15.800 neutrófilos 85%, PCR 48. Eco: apéndice 9mm no compresible. TC: apendicitis supurada sin perforación. Tratamiento: Apendicectomía laparoscópica urgencia. Ciprofloxacina 400mg + metronidazol 500mg IV. Ketorolac + metamizol IV.",
             "2024-04-06 03:30:00", "Dra. Sofia Blanco"],
            ["HC-2024-004", "1020551", "ALTA",
             "Evolución: Postoperatorio sin complicaciones. Tolerancia oral completa 12hs. Heridas limpias. Afebril 8hs post-cirugía. Sin complicaciones. Condición alta: Excelente estado general, abdomen blando, alta 36hs post-cirugía. Recomendaciones: Ibuprofeno 400mg c/8hs 5 días, ciprofloxacina 500mg c/12hs oral 5 días, dieta blanda 3 días, retirar puntos 7 días, reposo 2 semanas.",
             "2024-04-07 10:00:00", "Dra. Sofia Blanco"],
        ]
    }
}

SECTION_ICONS = {
    "Datos Generales de Identificación": "👤",
    "Antecedentes Relevantes": "📋",
    "Motivo del Ingreso/Tratamiento": "🚨",
    "Diagnóstico Principal": "🔬",
    "Métodos Diagnósticos y Tratamientos": "💉",
    "Evolución del Paciente": "📈",
    "Complicaciones": "⚠️",
    "Condición al Alta": "✅",
    "Recomendaciones para Cuidados Futuros": "🏠",
}
SECTION_ICONS_EN = {
    "General Identification Data": "👤",
    "Relevant Medical History": "📋",
    "Reason for Admission/Treatment": "🚨",
    "Primary Diagnosis": "🔬",
    "Diagnostic Methods and Treatments": "💉",
    "Patient Progress": "📈",
    "Complications": "⚠️",
    "Condition at Discharge": "✅",
    "Recommendations for Future Care": "🏠",
}
ES_TO_EN_SECTIONS = {
    "Datos Generales de Identificación": "General Identification Data",
    "Antecedentes Relevantes": "Relevant Medical History",
    "Motivo del Ingreso/Tratamiento": "Reason for Admission/Treatment",
    "Diagnóstico Principal": "Primary Diagnosis",
    "Métodos Diagnósticos y Tratamientos": "Diagnostic Methods and Treatments",
    "Evolución del Paciente": "Patient Progress",
    "Complicaciones": "Complications",
    "Condición al Alta": "Condition at Discharge",
    "Recomendaciones para Cuidados Futuros": "Recommendations for Future Care",
}


def fetch_dummy_data(internacion_id):
    key = str(internacion_id)
    if key in DUMMY_DATA:
        data = DUMMY_DATA[key]
        return data["columns"], data["rows"]
    columns = ["hc", "internacion_id", "tipo", "resumen", "ts", "nombre"]
    rows = [[
        f"HC-2024-{key[-3:]}", key, "INGRESO/ALTA",
        "Demo patient. General annual checkup. No pathological findings. Normal parameters. No treatment required.",
        "2024-03-15 10:00:00", "Dr. Demo"
    ]]
    return columns, rows


def get_llm():
    return ChatNVIDIA(base_url=llm_url, model=llm_model, api_key=llm_api_key)


def translate_dataframe(df):
    llm = get_llm()
    # Translate columns
    col_prompt = f"Translate these Spanish medical column names to English. Return ONLY a comma-separated list in the same order:\n{', '.join(df.columns.tolist())}"
    col_resp = llm.invoke(col_prompt)
    new_cols = [c.strip() for c in col_resp.content.strip().split(",")]
    if len(new_cols) != len(df.columns):
        new_cols = df.columns.tolist()
    # Translate each row
    translated_rows = []
    for _, row in df.iterrows():
        row_text = " | ".join(str(v) for v in row.values)
        row_prompt = f"Translate this Spanish medical record to English. Return ONLY the values separated by ' | ' in the same order:\n{row_text}"
        row_resp = llm.invoke(row_prompt)
        vals = [v.strip() for v in row_resp.content.strip().split("|")]
        if len(vals) != len(row):
            vals = list(row.values)
        translated_rows.append(vals)
    return pd.DataFrame(translated_rows, columns=new_cols)


def translate_summary(summary_dict):
    llm = get_llm()
    translated = {}
    for key, value in summary_dict.items():
        content = "\n".join(f"{k}: {v}" for k, v in value.items()) if isinstance(value, dict) else str(value).strip()
        prompt = f"Translate the following Spanish medical text to English. Return ONLY the translated text, no preamble:\n\n{content}"
        resp = llm.invoke(prompt)
        en_key = ES_TO_EN_SECTIONS.get(key, key)
        translated[en_key] = resp.content.strip()
    return translated


# ── HERO ──
st.markdown("""
<div class="hero">
    <div class="hero-icon">🏥</div>
    <div class="hero-text">
        <h1 id="hero-title">Resumen de la Visita</h1>
        <p id="hero-sub">SISTEMA DE RESUMENES CLINICOS · HPE AI FACTORY</p>
    </div>
</div>
""", unsafe_allow_html=True)

# ── TRANSLATE TOGGLE ──
translate_on = st.toggle("🌐 Translate to English", value=False)

# ── BANNER ──
if translate_on:
    st.markdown("""
    <div class="info-banner">
        💡 <strong>Demo Mode</strong> &nbsp;·&nbsp; Available IDs:
        <code>1020548</code> (Heart Attack) &nbsp;|&nbsp;
        <code>1020549</code> (Pneumonia) &nbsp;|&nbsp;
        <code>1020550</code> (Stroke) &nbsp;|&nbsp;
        <code>1020551</code> (Appendicitis)
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="info-banner">
        💡 <strong>Modo Demo</strong> &nbsp;·&nbsp; IDs disponibles:
        <code>1020548</code> (Infarto de Miocardio) &nbsp;|&nbsp;
        <code>1020549</code> (Neumonia) &nbsp;|&nbsp;
        <code>1020550</code> (ACV / Stroke) &nbsp;|&nbsp;
        <code>1020551</code> (Apendicitis)
    </div>
    """, unsafe_allow_html=True)

# ── INPUT ──
st.markdown(f'<div class="input-label">{"Internacion ID" if not translate_on else "Internacion ID"}</div>', unsafe_allow_html=True)
internacion_id = st.text_input("", "1020548", label_visibility="collapsed")

col1, col2 = st.columns([1, 4])
with col1:
    btn_label = "Run Query" if translate_on else "Ejecutar Consulta"
    ejecutar = st.button(btn_label, use_container_width=True)

if ejecutar:
    if not internacion_id:
        st.warning("Please enter an Internacion ID." if translate_on else "Por favor ingrese un Internacion ID.")
    else:
        for key in ["summary", "translated_df", "translated_summary"]:
            if key in st.session_state:
                del st.session_state[key]
        with st.spinner("Fetching records..." if translate_on else "Consultando registros..."):
            column_names, rows = fetch_dummy_data(internacion_id)
            st.session_state["column_names"] = column_names
            st.session_state["rows"] = rows
        msg = f"✅  {len(rows)} {'records found' if translate_on else 'registros encontrados'} for ID: **{internacion_id}**"
        st.success(msg)

# ── TABLE ──
if "rows" in st.session_state:
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    df = pd.DataFrame(st.session_state["rows"], columns=st.session_state["column_names"])

    if translate_on:
        if "translated_df" not in st.session_state:
            with st.spinner("Translating table to English..."):
                st.session_state["translated_df"] = translate_dataframe(df)
        st.dataframe(st.session_state["translated_df"], use_container_width=True)
    else:
        st.dataframe(df, use_container_width=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    col1, col2 = st.columns([1, 4])
    with col1:
        btn2_label = "Create Summary" if translate_on else "Crear Resumen"
        crear = st.button(btn2_label, use_container_width=True)

    if crear:
        column_names = st.session_state["column_names"]
        rows = st.session_state["rows"]
        spinner_msg = "Generating AI summary · Llama 3.1..." if translate_on else "Generando resumen con IA · Llama 3.1..."
        with st.spinner(spinner_msg):
            response_schemas = [
                ResponseSchema(name="Datos Generales de Identificación", description="Nombre completo, edad, numero de identificacion."),
                ResponseSchema(name="Antecedentes Relevantes", description="Informacion medica pasada relevante."),
                ResponseSchema(name="Motivo del Ingreso/Tratamiento", description="Razon principal de ingreso."),
                ResponseSchema(name="Diagnostico Principal", description="Diagnostico principal y secundarios."),
                ResponseSchema(name="Metodos Diagnosticos y Tratamientos", description="Estudios y tratamientos aplicados."),
                ResponseSchema(name="Evolucion del Paciente", description="Como respondio el paciente al tratamiento."),
                ResponseSchema(name="Complicaciones", description="Complicaciones medicas durante la internacion."),
                ResponseSchema(name="Condicion al Alta", description="Estado al momento del egreso."),
                ResponseSchema(name="Recomendaciones para Cuidados Futuros", description="Instrucciones de tratamiento ambulatorio."),
            ]
            output_parser = StructuredOutputParser.from_response_schemas(response_schemas)
            format_instructions = output_parser.get_format_instructions()
            fields = "\n\n".join(
                "\n".join(f"{col}: {val}" for col, val in zip(column_names, row))
                for row in rows
            )
            template = f"""Create a structured output following a patient visit at the hospital using the history below:

{fields}

Instructions:
- All tags must be present and follow this exact format:
{format_instructions.replace('{', '{{').replace('}', '}}')}
"""
            llm = get_llm()
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a medical assistant that extracts structured visit summaries."),
                ("human", template),
            ])
            response = llm.invoke(prompt.format_messages())
            output_dict = output_parser.parse(response.content)
            st.session_state["summary"] = output_dict
            if "translated_summary" in st.session_state:
                del st.session_state["translated_summary"]

# ── SUMMARY ──
if "summary" in st.session_state:
    if translate_on:
        if "translated_summary" not in st.session_state:
            with st.spinner("Translating summary to English..."):
                st.session_state["translated_summary"] = translate_summary(st.session_state["summary"])
        display_summary = st.session_state["translated_summary"]
        icons_map = SECTION_ICONS_EN
        title = "Structured Summary"
        lang_pill = '<span class="translate-pill">Translated · English</span>'
    else:
        display_summary = st.session_state["summary"]
        icons_map = SECTION_ICONS
        title = "Resumen Estructurado"
        lang_pill = ""

    st.markdown(f"""
    <div class="summary-header">
        <h2>📄 {title}</h2>
        <span class="summary-pill">{"AI Generated · Llama 3.1" if translate_on else "IA Generado · Llama 3.1"}</span>
        {lang_pill}
    </div>
    """, unsafe_allow_html=True)

    for i, (section, content) in enumerate(display_summary.items()):
        icon = icons_map.get(section, "📌")
        display = "\n".join(f"{k}: {v}" for k, v in content.items()) if isinstance(content, dict) else str(content).strip()
        with st.expander(f"{icon}  {section}"):
            st.markdown(f'<p style="font-family: IBM Plex Sans, sans-serif; font-size: 0.85rem; line-height: 1.9; color: #94a3b8; white-space: pre-wrap;">{display}</p>', unsafe_allow_html=True)
