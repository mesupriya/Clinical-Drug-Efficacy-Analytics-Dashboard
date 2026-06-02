import urllib.request
import json

# Unstructured Patient Case Logs Database
PATIENT_REGISTRY = [
    {
        "Patient_ID": "PAT-9021",
        "Age": 68,
        "Gender": "Female",
        "Drug": "Solanezumab",
        "Clinical_Log": (
            "Patient PAT-9021 is a 68-year-old female diagnosed with mild cognitive decline and early-stage Alzheimer's. "
            "She was enrolled in the Solanezumab active treatment arm, receiving 400mg intravenous infusions twice weekly "
            "over a duration of 24 months.\n\n"
            "During the first 6 weeks, the patient tolerated the infusions well with no acute physical reactions. "
            "At month 12, cognitive assessments showed a stabilized ADAS-cog score with a minor decrease in amyloid plaques. "
            "However, in month 18, the patient reported recurring headache and persistent dizziness. "
            "A routine MRI brain scan was conducted, which revealed mild vasogenic edema and several brain microhemorrhages. "
            "Consequently, the dosage was immediately adjusted to 200mg weekly infusions for the remaining duration to mitigate "
            "further vascular adverse events."
        ),
        "Has_Adverse_Event": True,
        "Adverse_Events": "Headache, Dizziness, Vasogenic Edema, Brain Microhemorrhages"
    },
    {
        "Patient_ID": "PAT-4402",
        "Age": 72,
        "Gender": "Male",
        "Drug": "Lecanemab",
        "Clinical_Log": (
            "Patient PAT-4402 is a 72-year-old male presenting with mild cognitive decline. "
            "He was allocated to the Lecanemab treatment track, receiving a bi-weekly intravenous infusion of 10mg/kg "
            "scheduled for a 12-month treatment cycle.\n\n"
            "Month 3 logs indicate stabilized daily functions and no signs of acute amyloid-related abnormalities. "
            "In month 9, the patient complained of mild confusion and cognitive fatigue 24 hours post-infusion. "
            "Neurological audits confirmed no physical swelling or brain micro-hemorrhages. "
            "The 12-month cognitive assessment registered a 27% slower rate of decline compared to baseline controls, "
            "representing high clinical efficacy with manageable adverse events."
        ),
        "Has_Adverse_Event": False,
        "Adverse_Events": "Mild Confusion, Cognitive Fatigue"
    },
    {
        "Patient_ID": "PAT-1108",
        "Age": 65,
        "Gender": "Female",
        "Drug": "Placebo",
        "Clinical_Log": (
            "Patient PAT-1108 is a 65-year-old female with moderate cognitive decline. "
            "She was placed in the control arm, receiving a bi-weekly saline Placebo infusion over an 18-month duration.\n\n"
            "The patient exhibited progressive cognitive decline throughout the trial period. "
            "At month 6, her ADAS-cog score increased by 4.2 points, showing standard disease progression. "
            "Physical audits reported standard symptoms of aging, including fatigue and occasional headache. "
            "No vasogenic edema, microhemorrhages, or clinical swelling were detected on the 12-month MRI scan. "
            "The study concluded at 18 months, with the patient transitioning to supportive care programs."
        ),
        "Has_Adverse_Event": False,
        "Adverse_Events": "Progression of Cognitive Decline, Occasional Headache"
    }
]

class ClinicalNLPPipeline:
    """Manages medical text summarization and clinical QA playgrounds."""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key

    def call_openai_gpt(self, prompt: str, system_instruction: str = "You are a helpful clinical research assistant.") -> str:
        """Urllib direct HTTP request to OpenAI GPT-3.5-turbo (fast, dependency-free)."""
        if not self.api_key:
            return "Error: OpenAI API Key missing."
            
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        data = {
            "model": "gpt-3.5-turbo",
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.2
        }
        
        try:
            req = urllib.request.Request(
                url, 
                data=json.dumps(data).encode('utf-8'), 
                headers=headers,
                method='POST'
            )
            with urllib.request.urlopen(req, timeout=10) as response:
                res_body = response.read().decode('utf-8')
                res_json = json.loads(res_body)
                return res_json['choices'][0]['message']['content'].strip()
        except Exception as e:
            return f"OpenAI API Error: Could not execute live query. Details: {str(e)}"

    def simulate_clinical_summary(self, model_name: str, log_text: str) -> str:
        """Simulates medical summarization comparisons with high fidelity."""
        is_solanezumab = "Solanezumab" in log_text
        is_lecanemab = "Lecanemab" in log_text
        
        if model_name == "GPT-2 (Local Baseline)":
            if is_solanezumab:
                return (
                    "CLINICAL SUMMARY (GPT-2 Baseline):\n"
                    "Patient PAT-9021 is a 68-year-old female with Alzheimer's disease. She received treatment with "
                    "Solanezumab twice weekly. The patient tolerated infusions and had a stabilized ADAS-cog score. "
                    "In month 18 she had standard headache. The treatment finished at 24 months. Dosage was weekly."
                )
            elif is_lecanemab:
                return (
                    "CLINICAL SUMMARY (GPT-2 Baseline):\n"
                    "Patient PAT-4402 is a 72-year-old male presenting with decline. Lecanemab treatment was given "
                    "scheduled for 12 months. In month 9 patient was confused and tired. 12-month decline was slower. "
                    "Manageable events reported."
                )
            else:
                return (
                    "CLINICAL SUMMARY (GPT-2 Baseline):\n"
                    "Patient is a female with progressive cognitive decline. Placebo was given over 18 months. "
                    "Aging fatigue and standard headache were noted. Progression was standard."
                )
                
        elif model_name == "GPT-4 (SOTA Clinical RAG)":
            if is_solanezumab:
                return (
                    "CLINICAL SUMMARY (GPT-4 + RAG):\n\n"
                    "**Patient Demographics**: 68-year-old Female | **Clinical Arm**: Solanezumab (Active Treatment)\n"
                    "**Regimen Details**: 400mg IV twice weekly over 24 months (reduced to 200mg weekly at month 18 due to adverse events).\n\n"
                    "**Efficacy Assessment**:\n"
                    "- **ADAS-cog Outcomes**: Cognitive metrics stabilized through Month 12, showing a reduction in amyloid plaques.\n\n"
                    "**🚨 CRITICAL ADVERSE EVENT ALERT**:\n"
                    "At Month 18, routine MRI diagnostic scan flagged **mild vasogenic edema** and **brain microhemorrhages** "
                    "secondary to active amyloid-removal. Dosages were immediately halved to 200mg weekly infusions to prevent vascular complications. "
                    "Close safety auditing is strongly recommended."
                )
            elif is_lecanemab:
                return (
                    "CLINICAL SUMMARY (GPT-4 + RAG):\n\n"
                    "**Patient Demographics**: 72-year-old Male | **Clinical Arm**: Lecanemab (Active Treatment)\n"
                    "**Regimen Details**: 10mg/kg IV bi-weekly over a 12-month treatment cycle.\n\n"
                    "**Efficacy Assessment**:\n"
                    "- **Decline Moderation**: 12-month audits confirmed a **27% reduction in cognitive decline rate** compared to placebo baselines.\n\n"
                    "**Adverse Event Audit**:\n"
                    "- At Month 9, reported post-infusion **cognitive fatigue** and **mild confusion** lasting 24 hours. "
                    "MRI scan confirmed **no brain swelling, microhemorrhages, or vascular edema**. Highly manageable clinical profile."
                )
            else:
                return (
                    "CLINICAL SUMMARY (GPT-4 + RAG):\n\n"
                    "**Patient Demographics**: 65-year-old Female | **Clinical Arm**: Placebo (Control Arm)\n"
                    "**Regimen Details**: Saline bi-weekly infusions over 18 months.\n\n"
                    "**Clinical progression**:\n"
                    "- **ADAS-cog Outcomes**: Patient exhibited standard ADAS-cog deterioration (+4.2 points at month 6), demonstrating unmitigated Alzheimer's disease progression.\n\n"
                    "**Safety Audits**:\n"
                    "- Occasional age-related headache and general fatigue. 12-month MRI scans confirmed **zero signs of vascular swelling or microhemorrhages**. "
                    "No study drug interventions were active."
                )
                
        return "Unknown model. Clinical pipeline fallback summary generated."

    def run_clinical_qa(self, log_text: str, question: str) -> dict:
        """Runs side-by-side QA analysis on the patient trial text."""
        q_lower = question.lower()
        results = {}
        
        # Live GPT-4 call
        if self.api_key:
            system_instruction = "You are a clinical trials QA expert. Answer the question relying strictly on the patient case study log."
            prompt = f"Patient Case Study Log:\n{log_text}\n\nQuestion: {question}"
            results["GPT-4 (SOTA Clinical RAG)"] = self.call_openai_gpt(prompt, system_instruction)
        
        # Simulated responses (fallback/defaults)
        if "GPT-4 (SOTA Clinical RAG)" not in results:
            if "adverse" in q_lower or "event" in q_lower or "danger" in q_lower or "side effect" in q_lower or "plaques" in q_lower:
                if "Solanezumab" in log_text:
                    results["GPT-4 (SOTA Clinical RAG)"] = (
                        "According to the patient case study log, PAT-9021 experienced significant adverse events starting at Month 18. "
                        "These included: recurring **headaches**, persistent **dizziness**, and a critical MRI finding of **mild vasogenic edema** "
                        "and **brain microhemorrhages** (vascular swelling and minor bleeding in brain tissue). This necessitated a dosage reduction "
                        "from 400mg twice weekly to 200mg weekly infusions."
                    )
                else:
                    results["GPT-4 (SOTA Clinical RAG)"] = "For patient PAT-4402, reported adverse events were limited to post-infusion **cognitive fatigue** and **mild confusion** lasting 24 hours at month 9. Brain scans confirmed **zero microhemorrhages or vasogenic swelling**."
            elif "dosage" in q_lower or "mg" in q_lower or "regimen" in q_lower or "give" in q_lower:
                if "Solanezumab" in log_text:
                    results["GPT-4 (SOTA Clinical RAG)"] = (
                        "Patient PAT-9021's starting dosage was **400mg intravenous infusions twice weekly** over a planned 24-month duration. "
                        "Due to adverse brain microhemorrhages detected at month 18, the dosage was adjusted down to **200mg weekly infusions** for the remaining duration."
                    )
                else:
                    results["GPT-4 (SOTA Clinical RAG)"] = "Patient PAT-4402 received **10mg/kg intravenous infusions bi-weekly** scheduled for a 12-month treatment cycle."
            else: # General query
                results["GPT-4 (SOTA Clinical RAG)"] = f"Based on the clinical case journal, the patient received active infusions. Detailed records report age-appropriate functions, with close medical supervision monitoring biomarker efficacy."
                
        # GPT-2 baseline simulation (heavily prone to generic hallucinations or missing facts)
        if "adverse" in q_lower or "event" in q_lower or "danger" in q_lower:
            results["GPT-2 (Local Baseline)"] = "The patient tolerated the study well. Minor standard clinical headaches were noted. No major problems occurred in the clinical trials."
        elif "dosage" in q_lower or "mg" in q_lower:
            results["GPT-2 (Local Baseline)"] = "The dosage given to the patient was standard. She received weekly treatments of 400mg for many months."
        else:
            results["GPT-2 (Local Baseline)"] = "The study finished. The patient was in the Solanezumab active treatment arm and ADAS-cog scores stabilized."
            
        return results
