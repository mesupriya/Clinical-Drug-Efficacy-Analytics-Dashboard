import re

# Structured dictionaries for high-fidelity clinical parsing
DRUG_PATTERNS = [
    r"\bSolanezumab\b", r"\bLecanemab\b", r"\bAducanumab\b", r"\bMetformin\b", 
    r"\bLisinopril\b", r"\bAspirin\b", r"\bPlacebo\b", r"\bDrug-X\b", r"\bAdnan-40\b"
]

DOSAGE_PATTERNS = [
    r"\b\d+\s*mg\b", r"\b\d+\s*ml\b", r"\b\d+\s*mg/day\b", r"\b\d+\s*mcg\b",
    r"\bweekly\s+infusions\b", r"\bintravenous\s+infusion\b", r"\bdaily\s+oral\s+dose\b"
]

ADVERSE_EVENT_PATTERNS = [
    r"\bnausea\b", r"\bdizziness\b", r"\bheadache\b", r"\bmild\s+cognitive\s+decline\b", 
    r"\bamyloid\s+plaques\b", r"\bswelling\b", r"\bconfusion\b", r"\bfatigue\b",
    r"\bdiarrhea\b", r"\bvasogenic\s+edema\b", r"\brain\s+microhemorrhages\b", 
    r"\bhypertension\b", r"\bmicro-hemorrhage\b"
]

DURATION_PATTERNS = [
    r"\b\d+\s*weeks\b", r"\b\d+\s*months\b", r"\b\d+\s*years\b", r"\b\d+\s*days\b",
    r"\b12-week\b", r"\b24-month\b", r"\b6-month\b"
]

class MedicalNER:
    """Clinical Trial text parsing engine for Named Entity Recognition (NER)."""
    
    @staticmethod
    def extract_entities(text: str) -> dict:
        """Extracts and counts medical entities from raw clinical logs."""
        entities = {
            "DRUG": [],
            "DOSAGE": [],
            "ADVERSE_EVENT": [],
            "DURATION": []
        }
        
        # Extract Drugs
        for pattern in DRUG_PATTERNS:
            matches = re.findall(pattern, text, re.IGNORECASE)
            entities["DRUG"].extend(matches)
            
        # Extract Dosages
        for pattern in DOSAGE_PATTERNS:
            matches = re.findall(pattern, text, re.IGNORECASE)
            entities["DOSAGE"].extend(matches)
            
        # Extract Adverse Events
        for pattern in ADVERSE_EVENT_PATTERNS:
            matches = re.findall(pattern, text, re.IGNORECASE)
            entities["ADVERSE_EVENT"].extend(matches)
            
        # Extract Durations
        for pattern in DURATION_PATTERNS:
            matches = re.findall(pattern, text, re.IGNORECASE)
            entities["DURATION"].extend(matches)
            
        # Deduplicate and return
        return {k: list(set(v)) for k, v in entities.items()}

    @staticmethod
    def highlight_entities_html(text: str) -> str:
        """
        Parses clinical logs and embeds CSS-styled HTML span tags.
        Replicates spaCy's displacy visualization inside responsive dark-theme Streamlit markdown.
        """
        html = text
        
        # Define styles for glowing medical entities
        styles = {
            "DRUG": "background-color: rgba(59, 130, 246, 0.25); color: #60A5FA; border: 1px solid #3B82F6;",
            "DOSAGE": "background-color: rgba(16, 185, 129, 0.25); color: #34D399; border: 1px solid #10B981;",
            "ADVERSE_EVENT": "background-color: rgba(239, 68, 68, 0.25); color: #F87171; border: 1px solid #EF4444;",
            "DURATION": "background-color: rgba(139, 92, 246, 0.25); color: #A78BFA; border: 1px solid #8B5CF6;"
        }
        
        # We perform replacements in a systematic order to avoid breaking HTML structures.
        # To avoid nested replacement bugs, we collect match spans and apply tags from right to left (back to front).
        replacements = []
        
        # Collect Drug indices
        for pattern in DRUG_PATTERNS:
            for match in re.finditer(pattern, html, re.IGNORECASE):
                replacements.append((match.start(), match.end(), match.group(), "DRUG"))
                
        # Collect Dosage indices
        for pattern in DOSAGE_PATTERNS:
            for match in re.finditer(pattern, html, re.IGNORECASE):
                replacements.append((match.start(), match.end(), match.group(), "DOSAGE"))
                
        # Collect Adverse Event indices
        for pattern in ADVERSE_EVENT_PATTERNS:
            for match in re.finditer(pattern, html, re.IGNORECASE):
                replacements.append((match.start(), match.end(), match.group(), "ADVERSE_EVENT"))
                
        # Collect Duration indices
        for pattern in DURATION_PATTERNS:
            for match in re.finditer(pattern, html, re.IGNORECASE):
                replacements.append((match.start(), match.end(), match.group(), "DURATION"))
                
        # Sort replacements by start index descending to prevent offset shifting during replacements!
        # Also filter out overlaps
        replacements = sorted(replacements, key=lambda x: x[0], reverse=True)
        
        last_start = len(html) + 1
        for start, end, val, category in replacements:
            # Overlap safety check
            if end <= last_start:
                tag = (
                    f"<span style='display: inline-block; padding: 0.15rem 0.4rem; "
                    f"margin: 0 0.15rem; border-radius: 4px; font-weight: 500; font-size: 0.88rem; "
                    f"{styles[category]}'>{val} <span style='font-size: 0.65rem; font-weight: 700; "
                    f"opacity: 0.8; margin-left: 3px; text-transform: uppercase;'>{category}</span></span>"
                )
                html = html[:start] + tag + html[end:]
                last_start = start
                
        # Convert raw linebreaks to HTML
        html = html.replace("\n", "<br>")
        return html
