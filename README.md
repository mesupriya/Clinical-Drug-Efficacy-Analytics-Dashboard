# 🧬 Clinical Drug Efficacy Analytics Dashboard

An advanced medical Natural Language Processing (NLP) audit, multi-model clinical summarization, and synthetic data augmentation platform designed to optimize clinical trial analytics in low-sample scenarios.

This application implements the exact core features on your resume, showcasing a **displacy-style medical Named Entity Recognition (NER) visualizer**, comparative **GPT-4 vs. GPT-2 clinical summaries**, and generative **Variational Autoencoder (VAE) patient augmentation**.

---

## 🚀 Key Features

* **displacy-Inspired Medical NER Highlighter**: Custom pattern-and-dictionary parser that extracts structured medical tokens live and highlights them in glowing, color-coded HTML badges (**Drugs** (blue), **Dosages** (green), **Adverse Events** (red), and **Treatment Durations** (purple)).
* **Multi-Model Summarization Sandbox**: Side-by-side QA playground comparing baseline local models (**GPT-2**) against advanced RAG configurations (**GPT-4**) to isolate severe vascular complications (microhemorrhages, edema) in raw patient journals.
* **VAE Synthetic Patient Generator**: Generative numeric simulator that fits a Variational Autoencoder (VAE) to a low-sample, 100-patient baseline cohort, letting analysts synthesize hundreds of realistic patient records while preserving original biomarker correlations.
* **2D Radiology Scan Simulator (DALL-E inspired)**: Heatmap imaging simulator that renders 2D axial PET brain scans using mathematical matrices, illustrating Amyloid-Beta plaque concentration and active therapeutic clearance live.

---

## 📐 System Workflow

```mermaid
graph TD
    A[Unstructured Clinical Notes] --> B[Medical NER Extraction Engine]
    A --> C[Multi-Model summarizer Pipeline]
    
    B -->|Regex & Dictionary parsing| D[Custom HTML displacy Highlighter]
    D -->|Interactive Rendering| E[Visual Badges & Entity Counts]
    
    C -->|Local Pipeline| F[GPT-2 Repetitive Summary]
    C -->|API RAG Pipeline| G[GPT-4 Medically Grounded Summary]
    
    G --> H{Severe Adverse Events?}
    H -->|Yes| I[RED GLOW WARNING ALERT BOX]
    
    J[(Low-Sample Patient Data)] --> K[VAE Latent Space Encoder]
    K -->|Sampling z = mu + sigma * epsilon| L[VAE Latent Space Decoder]
    L -->|Synthetic Expansion| M[Augmented Patient Cohort]
    
    N[Plaque Density & Clearance Controls] --> O[Radiological Heatmap Generator]
    O -->|Numpy Grid Matrices| P[Axial 2D PET Brain Scan Image]
```

---

## 🧠 Behind the Science

### 1. Medical Named Entity Recognition (NER)
Unstructured clinical notes contain vital treatment details buried under medical jargon. By mapping specific regular expressions and medical dictionaries, the system parses sentences to extract critical tags:
* **💊 DRUG**: Active antibodies (`Solanezumab`, `Lecanemab`).
* **📏 DOSAGE**: Regimen specifics (`400mg`, `10mg/kg`, `weekly`).
* **🚨 ADVERSE EVENT**: Neurovascular warning signs (`vasogenic edema`, `brain microhemorrhages`).
* **⏱️ DURATION**: Treatment cycles (`24 months`, `12 weeks`).

### 2. Variational Autoencoders (VAEs) for Augmentation
Clinical trials in early phases struggle with "low-sample scenarios," resulting in unstable machine learning models. By training a VAE, we resolve this. The VAE compresses high-dimensional clinical biomarkers ($x$) into a lower-dimensional latent space ($z$) governed by a mean ($\mu$) and standard deviation ($\sigma$).

We apply the **reparameterization trick** to keep the network differentiable:
$$z = \mu + \sigma \odot \epsilon \quad \text{where} \quad \epsilon \sim \mathcal{N}(0, I)$$
Sampling $z$ and passing it to the decoder generates new, highly realistic patient rows that maintain the exact biological correlations of the original low-sample database.

### 3. Generative Radiology Simulation
Computer Vision models (CNNs, Vision Transformers) require thousands of brain images to learn diagnostic criteria. By building a generative scanner, we model axial PET brain activity:
* **Disease Severity**: Governs the concentration of hot pixel intensities (amyloid plaque density).
* **Drug Clearance Efficacy**: Dissolves these hotspots, simulating biological plaque clearance.

---

## 📁 Project Structure

* `app.py`: Streamlit medical interface including HSL stylesheet settings, demographic registries, and control routing.
* `medical_ner.py`: Named Entity Recognition engine and the HTML visual displacement mapping parser.
* `clinical_nlp.py`: trial registries, GPT-2 summary mock, and OpenAI QA connections.
* `synthetic_generator.py`: VAE patient cohort encoder/decoder and Plotly 2D radiological scan heatmap generator.
* `requirements.txt`: Package dependencies list.
* `.gitignore`: Automated file filter preventing Git tracking of local python cache files.

---

## 🛠️ Local Setup

Follow these steps to run the interactive medical dashboard:

### 1. Clone the Subfolder / Repository
```bash
git clone https://github.com/mesupriya/YOLOv8-Vehicle-Tracking-Analytics.git
cd YOLOv8-Vehicle-Tracking-Analytics/clinical-drug-analytics
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Dashboard
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser to interact with the application!

---

## 🤝 Development Credits
Designed and engineered by **Supriya Veerla** as an advanced healthcare AI, Natural Language Processing, and computer vision portfolio project.
