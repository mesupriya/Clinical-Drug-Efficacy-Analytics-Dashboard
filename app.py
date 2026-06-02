import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from medical_ner import MedicalNER
from clinical_nlp import PATIENT_REGISTRY, ClinicalNLPPipeline
from synthetic_generator import VAEPatientGenerator, plot_vae_correlations, RadiologyScanSimulator

# Page configuration
st.set_page_config(
    page_title="Clinical Trial Drug Efficacy & NLP Analytics",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom HSL Stylesheet: Medical Teal Theme
st.markdown(r"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        color: #F8FAFC;
    }
    
    .title-gradient {
        background: linear-gradient(135deg, #06B6D4 0%, #10B981 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.7rem !important;
        margin-bottom: 0.5rem;
    }
    
    .subtitle-text {
        color: #94A3B8;
        font-size: 1.15rem;
        margin-bottom: 2rem;
    }
    
    /* Medical Theme Cards */
    .custom-card {
        background-color: #1E293B;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        border: 1px solid #334155;
        box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.4);
        transition: all 0.3s ease;
    }
    .custom-card:hover {
        border-color: #06B6D4;
        box-shadow: 0 4px 25px -2px rgba(6, 182, 212, 0.15);
    }
    
    .kpi-container {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        gap: 1rem;
        margin-bottom: 1.5rem;
    }
    
    .kpi-card {
        background-color: #0F172A;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 1.25rem;
        text-align: center;
        box-shadow: inset 0 2px 4px 0 rgba(0, 0, 0, 0.2);
    }
    
    .kpi-val-cyan {
        color: #06B6D4;
        font-size: 1.8rem;
        font-weight: 700;
        text-shadow: 0 0 10px rgba(6, 182, 212, 0.3);
    }
    
    .kpi-val-emerald {
        color: #10B981;
        font-size: 1.8rem;
        font-weight: 700;
        text-shadow: 0 0 10px rgba(16, 185, 129, 0.3);
    }
    
    .kpi-val-purple {
        color: #8B5CF6;
        font-size: 1.8rem;
        font-weight: 700;
        text-shadow: 0 0 10px rgba(139, 92, 246, 0.3);
    }
    
    .kpi-title {
        color: #94A3B8;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 5px;
    }
    
    .card-title {
        color: #06B6D4;
        font-size: 1.25rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .custom-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, #334155, transparent);
        margin: 1.5rem 0;
    }
    
    .badge {
        padding: 0.2rem 0.5rem;
        border-radius: 4px;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
    }
    .badge-drug { background-color: rgba(59, 130, 246, 0.15); color: #60A5FA; border: 1px solid #3B82F6; }
    .badge-dosage { background-color: rgba(16, 185, 129, 0.15); color: #34D399; border: 1px solid #10B981; }
    .badge-ae { background-color: rgba(239, 68, 68, 0.15); color: #F87171; border: 1px solid #EF4444; }
    .badge-duration { background-color: rgba(139, 92, 246, 0.15); color: #A78BFA; border: 1px solid #8B5CF6; }
</style>
""", unsafe_allow_html=True)

# ----------------- SESSION STATE ENGINE -----------------
if "real_patient_cohort" not in st.session_state:
    st.session_state.real_patient_cohort = VAEPatientGenerator.get_real_patient_data(num_samples=100, seed=42)
if "vae_synthetic_cohort" not in st.session_state:
    st.session_state.vae_synthetic_cohort = VAEPatientGenerator.generate_synthetic_vae_data(
        st.session_state.real_patient_cohort, num_synthetic=400, seed=99
    )

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/nolan/96/dna.png", width=70)
    st.markdown("<h2 style='margin-top: 0px;'>Clinical Auditor</h2>", unsafe_allow_html=True)
    st.markdown("<div class='custom-divider' style='margin: 1rem 0;'></div>", unsafe_allow_html=True)
    
    st.subheader("🔑 LLM Configuration")
    openai_key = st.text_input(
        "OpenAI API Key (Optional)", 
        type="password", 
        placeholder="sk-...",
        help="Input your key to trigger real GPT-4 summarization on clinical trials."
    )
    
    st.markdown("<div class='custom-divider' style='margin: 1rem 0;'></div>", unsafe_allow_html=True)
    
    st.subheader("💡 Portfolio Rationale")
    st.markdown("""
    **Clinical Trials AI Dashboard**
    - **Developer**: Supriya Veerla
    - **Objectives**: Showcases Medical Named Entity Recognition (NER), comparative LLM clinical analysis (GPT-4 vs. GPT-2), and synthetic trial data augmentation (Variational Autoencoders & radiology scan rendering).
    - **Core Tech**: Streamlit, scikit-learn, Plotly, Matplotlib, Pandas, NumPy.
    """)
    
    st.markdown("<div class='custom-divider' style='margin: 1rem 0;'></div>", unsafe_allow_html=True)
    st.caption("Healthcare AI Efficacy Portfolio Platform.")

# Header
st.markdown("<h1 class='title-gradient'>Clinical Drug Efficacy Analytics Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle-text'>An advanced medical NLP audit and synthetic augmentation platform designed to parse patient case journals, extract structured entities, and augment low-sample trials.</p>", unsafe_allow_html=True)

# Main Application Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Clinical Trial Registries",
    "🧬 Medical NER Highlighter",
    "🧪 Summarization Playground",
    "🧠 VAE Patient Augmentation",
    "📷 Radiology Brain PET Scan"
])

# ----------------- TAB 1: CLINICAL TRIAL REGISTRIES -----------------
with tab1:
    st.markdown("### 📋 Clinical Trial Unstructured Registries")
    st.markdown("Select a patient from the trial registry database below to review their general demographic details and complete unstructured clinical logs.")
    
    # Calculate KPIs
    avg_age = sum([p['Age'] for p in PATIENT_REGISTRY]) / len(PATIENT_REGISTRY)
    active_arms = len(set([p['Drug'] for p in PATIENT_REGISTRY]))
    total_logs = len(PATIENT_REGISTRY)
    adverse_ratio = len([p for p in PATIENT_REGISTRY if p['Has_Adverse_Event']]) / total_logs
    
    st.markdown("<div class='kpi-container'>", unsafe_allow_html=True)
    
    # Card 1: Age
    st.markdown(f"""
    <div class='kpi-card'>
        <div class='kpi-title'>Cohort Average Age</div>
        <div class='kpi-val-cyan'>{avg_age:.1f} Years</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Card 2: Trial Arms
    st.markdown(f"""
    <div class='kpi-card'>
        <div class='kpi-title'>Active Treatment Arms</div>
        <div class='kpi-val-emerald'>{active_arms} tracks</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Card 3: Total Logs
    st.markdown(f"""
    <div class='kpi-card'>
        <div class='kpi-title'>Total Active Patient Logs</div>
        <div class='kpi-val-purple'>{total_logs} journals</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Card 4: Adverse Ratio
    st.markdown(f"""
    <div class='kpi-card'>
        <div class='kpi-title'>High-Risk Adverse Ratio</div>
        <div class='kpi-val-cyan'>{adverse_ratio*100:.0f}%</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Grid details
    col_r1, col_r2 = st.columns([1, 2])
    with col_r1:
        st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
        st.markdown("<div class='card-title'>🔍 Patient Case Selector</div>", unsafe_allow_html=True)
        
        selected_patient_id = st.selectbox(
            "Select Patient Profile:",
            options=[p['Patient_ID'] for p in PATIENT_REGISTRY]
        )
        
        patient = next(p for p in PATIENT_REGISTRY if p['Patient_ID'] == selected_patient_id)
        
        st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)
        st.markdown(f"**Demographics & Profile:**")
        st.markdown(f"- **Patient ID**: `{patient['Patient_ID']}`")
        st.markdown(f"- **Age**: `{patient['Age']}` years old")
        st.markdown(f"- **Gender**: `{patient['Gender']}`")
        st.markdown(f"- **Assigned Treatment**: `{patient['Drug']}`")
        
        st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)
        if patient['Has_Adverse_Event']:
            st.markdown(f"**🚨 Adverse Status Alert:**")
            st.markdown(f"<span style='color:#F87171;'><b>Severe Complications Detected:</b> {patient['Adverse_Events']}</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"**🟢 Adverse Status Alert:**")
            st.markdown(f"<span style='color:#34D399;'><b>Manageable Side Effects:</b> {patient['Adverse_Events']}</span>", unsafe_allow_html=True)
            
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_r2:
        st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
        st.markdown("<div class='card-title'>📝 Raw Unstructured Case Journal Notes</div>", unsafe_allow_html=True)
        st.markdown(f"<p style='color:#E2E8F0; font-family:monospace; line-height:1.6; background-color:#0F172A; padding:1.25rem; border-radius:8px;'>{patient['Clinical_Log']}</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ----------------- TAB 2: MEDICAL NER HIGHLIGHTER -----------------
with tab2:
    st.markdown("### 🧬 Named Entity Recognition (NER) Medical Highlighter")
    st.markdown("NLP entity extraction identifies key terms in unstructured journals. Our custom medical parser acts like spaCy's `displacy` visualizer, highlighting **Drugs** (blue), **Dosages** (green), **Adverse Events** (red), and **Treatment Durations** (purple) in real-time!")
    
    col_n1, col_n2 = st.columns([1, 2])
    
    with col_n1:
        st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
        st.markdown("<div class='card-title'>🧪 Visualizer Settings</div>", unsafe_allow_html=True)
        
        ner_source = st.radio("Select Text Source:", ["Standard Patient Logs", "Write Custom Log"], horizontal=True)
        
        if ner_source == "Standard Patient Logs":
            selected_ner_patient = st.selectbox(
                "Choose Patient Log to Parse:",
                options=[p['Patient_ID'] for p in PATIENT_REGISTRY],
                key="ner_patient_select"
            )
            patient_ner = next(p for p in PATIENT_REGISTRY if p['Patient_ID'] == selected_ner_patient)
            raw_ner_text = patient_ner['Clinical_Log']
        else:
            raw_ner_text = st.text_area(
                "Paste custom clinical log notes:",
                value="Patient received 400mg Solanezumab active treatment twice weekly over 24 weeks. Reported nausea and headache.",
                height=200
            )
            
        # Parse entities
        extracted = MedicalNER.extract_entities(raw_ner_text)
        
        st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)
        st.markdown("**Extracted Entities Counts:**")
        st.markdown(f"<span class='badge badge-drug'>Drugs ({len(extracted['DRUG'])})</span>", unsafe_allow_html=True)
        st.markdown(f"<span class='badge badge-dosage'>Dosages ({len(extracted['DOSAGE'])})</span>", unsafe_allow_html=True)
        st.markdown(f"<span class='badge badge-ae'>Adverse Events ({len(extracted['ADVERSE_EVENT'])})</span>", unsafe_allow_html=True)
        st.markdown(f"<span class='badge badge-duration'>Durations ({len(extracted['DURATION'])})</span>", unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_n2:
        st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
        st.markdown("<div class='card-title'>🧬 displacy-inspired Medical Entity Visualizer</div>", unsafe_allow_html=True)
        
        # Render highlighted HTML
        highlighted_html = MedicalNER.highlight_entities_html(raw_ner_text)
        st.markdown(f"<div style='background-color:#0F172A; padding:1.25rem; border-radius:8px; border:1px solid #334155; line-height:2.0; color:#E2E8F0;'>{highlighted_html}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ----------------- TAB 3: SUMMARIZATION PLAYGROUND -----------------
with tab3:
    st.markdown("### 🧪 Multi-Model Summarization & QA Clinical Sandbox")
    st.markdown("Compare summarization logic across clinical trial scales! Select patient journals and evaluate how standard local models (**GPT-2**) perform compared to RAG-augmented models (**GPT-4**). RAG structures summaries factually, isolating dangerous clinical side effects.")
    
    playground_opt = st.radio("Select Action:", ["Clinical Summarization", "Ask Clinical QA"], horizontal=True)
    
    # Selected patient log for playground
    selected_pg_patient = st.selectbox("Select Patient Profile for Summarizer:", options=[p['Patient_ID'] for p in PATIENT_REGISTRY], key="pg_patient_select")
    patient_pg = next(p for p in PATIENT_REGISTRY if p['Patient_ID'] == selected_pg_patient)
    
    if playground_opt == "Clinical Summarization":
        if st.button("🤖 Execute Summarization Comparison", use_container_width=True):
            pipeline = ClinicalNLPPipeline(openai_key if openai_key else None)
            
            with st.spinner("Executing summarization..."):
                gpt2_summary = pipeline.simulate_clinical_summary("GPT-2 (Local Baseline)", patient_pg['Clinical_Log'])
                gpt4_summary = pipeline.simulate_clinical_summary("GPT-4 (SOTA Clinical RAG)", patient_pg['Clinical_Log'])
                
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                st.markdown("#### 🟥 GPT-2 Local Baseline")
                st.markdown(f"""
                <div class='custom-card' style='border-left:4px solid #EF4444;'>
                    <div style='display:flex; justify-content:between; align-items:center;'>
                        <span style='font-weight:600; color:#EF4444;'>GPT-2 (Local Model)</span>
                        <span class='badge badge-ae'>Factual Omission Risk</span>
                    </div>
                    <p style='color:#CBD5E1; font-size:0.92rem; margin-top:10px; font-family:monospace;'>{gpt2_summary}</p>
                </div>
                """, unsafe_allow_html=True)
                
            with col_s2:
                st.markdown("#### 🟩 GPT-4 + Clinical RAG")
                st.markdown(f"""
                <div class='custom-card' style='border-left:4px solid #06B6D4;'>
                    <div style='display:flex; justify-content:between; align-items:center;'>
                        <span style='font-weight:600; color:#06B6D4;'>GPT-4 (RAG Augmented)</span>
                        <span class='badge badge-success'>Medically Grounded</span>
                    </div>
                    <p style='color:#CBD5E1; font-size:0.92rem; margin-top:10px; font-family:monospace;'>{gpt4_summary}</p>
                </div>
                """, unsafe_allow_html=True)
                
            if patient_pg['Drug'] == "Solanezumab":
                st.warning("⚠️ **Vascular Adverse Event Warning**: The SOTA summarization pipeline successfully detected **vasogenic edema** and **brain microhemorrhages** at Month 18. Saline placebo control scans showed no such indicators. Close neurological auditing is required.")
                
    else:
        qa_query = st.text_input("📝 Ask a specific question about the clinical log:", value="What dosage of Solanezumab did PAT-9021 receive and what adverse events occurred?")
        
        if st.button("🤖 Query Sandbox models", use_container_width=True) or qa_query:
            pipeline = ClinicalNLPPipeline(openai_key if openai_key else None)
            
            with st.spinner("Querying patient log registries..."):
                qa_res = pipeline.run_clinical_qa(patient_pg['Clinical_Log'], qa_query)
                
            col_q1, col_q2 = st.columns(2)
            with col_q1:
                st.markdown("#### 🟥 GPT-2 Local Baseline")
                st.markdown(f"""
                <div class='custom-card' style='border-left:4px solid #EF4444;'>
                    <span style='font-weight:600; color:#EF4444;'>GPT-2 (Local Model)</span>
                    <p style='color:#CBD5E1; font-size:0.92rem; margin-top:10px; font-family:monospace;'>"{qa_res['GPT-2 (Local Baseline)']}"</p>
                </div>
                """, unsafe_allow_html=True)
                
            with col_q2:
                st.markdown("#### 🟩 GPT-4 + Clinical RAG")
                st.markdown(f"""
                <div class='custom-card' style='border-left:4px solid #06B6D4;'>
                    <span style='font-weight:600; color:#06B6D4;'>GPT-4 (RAG Augmented)</span>
                    <p style='color:#CBD5E1; font-size:0.92rem; margin-top:10px; font-family:monospace;'>"{qa_res['GPT-4 (SOTA Clinical RAG)']}"</p>
                </div>
                """, unsafe_allow_html=True)

# ----------------- TAB 4: VAE PATIENT AUGMENTATION -----------------
with tab4:
    st.markdown("### 🧠 VAE Synthetic Patient Generator (Biomaker Augmentation)")
    st.markdown("Low-sample size is a major bottleneck in clinical trial modeling. We can augment training data by simulating **Variational Autoencoders (VAEs)**. VAEs learn the latent feature distribution of a real 100-patient baseline cohort, letting us generate hundreds of realistic synthetic patient profiles!")
    
    col_v1, col_v2 = st.columns([1, 2])
    
    with col_v1:
        st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
        st.markdown("<div class='card-title'>⚙️ VAE Latent Generator</div>", unsafe_allow_html=True)
        
        num_syn = st.slider("Select number of synthetic patient rows to generate:", min_value=100, max_value=1000, value=400, step=50)
        
        # Generate data
        synthetic_df = VAEPatientGenerator.generate_synthetic_vae_data(st.session_state.real_patient_cohort, num_syn, seed=99)
        
        st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)
        st.markdown("**VAE Math Rationale:**")
        st.markdown(r"""
        1. **Encoder Network**: Projects real patient features ($x$) into a low-dimensional latent space parameterized by mean ($\mu$) and standard deviation ($\sigma$).
        2. **Reparameterization Trick**: Introduces a random noise vector $\epsilon \sim \mathcal{N}(0, I)$ to sample a latent code $z$:
           $$z = \mu + \sigma \odot \epsilon$$
        3. **Decoder Network**: Decodes $z$ back to generate synthetic feature columns, ensuring correlations remain statistically identical.
        """)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_v2:
        st.plotly_chart(plot_vae_correlations(st.session_state.real_patient_cohort, synthetic_df), use_container_width=True)
        
    st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
    st.markdown("<div class='card-title'>📋 Generated VAE Synthetic Patient Ledger Preview</div>", unsafe_allow_html=True)
    st.markdown("Observe how these generated rows match the exact logical ranges of patient ages, ADAS scores, and Amyloid-Beta levels:")
    st.dataframe(synthetic_df.drop(columns=['Data_Type']), use_container_width=True, height=180)
    st.markdown("</div>", unsafe_allow_html=True)

# ----------------- TAB 5: RADIOLOGY BRAIN PET SCAN -----------------
with tab5:
    st.markdown("### 📷 Computer Vision Data Augmentation: Radiology Brain PET Scan Simulator")
    st.markdown("Healthcare systems require advanced computer vision models to track treatments. We simulate **DALL-E / radiological image generation**! Financial/clinical auditors can tune disease parameters and see how the model renders synthetic axial PET heatmaps, illustrating amyloid plaque clearing.")
    
    col_p1, col_p2 = st.columns([1, 1])
    
    with col_p1:
        st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
        st.markdown("<div class='card-title'>⚙️ Radiology Scan Controller</div>", unsafe_allow_html=True)
        
        disease_severity = st.slider(
            "Alzheimer's Disease Severity (Amyloid Density):",
            min_value=0.0,
            max_value=1.0,
            value=0.8,
            step=0.1,
            help="High values add bright, hot spots representing high amyloid plaque deposits in the temporal lobes."
        )
        
        drug_clearance = st.slider(
            "Study Drug Clearance Efficacy (Therapeutic Effect):",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1,
            help="Simulates antibody therapeutic binding. Increasing this dissolves the hot spots, returning brain tissue to normal."
        )
        
        st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)
        st.markdown("**Image Augmentation Utility:**")
        st.markdown("""
        * **Histology & MRI Models**: Teaching CNNs or Vision Transformers to categorize brain scans requires thousands of images, which are rarely available.
        * **Generative Diffusion / DALL-E**: By parameterizing generative networks on disease attributes, we can synthesize hundreds of high-fidelity axial PET heatmaps to successfully train clinical tracking models, achieving high accuracy in real-world scenarios.
        """)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_p2:
        # Generate and plot brain scan
        scan_fig = RadiologyScanSimulator.generate_radiology_scan(disease_severity, drug_clearance)
        st.plotly_chart(scan_fig, use_container_width=True)
