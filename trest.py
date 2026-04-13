import subprocess
import time
import json
import urllib.request
import pandas as pd
import numpy as np
from Bio import Entrez
from tqdm.auto import tqdm
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# ==============================================================================
# CONFIGURATION
# ==============================================================================
# Replace with your actual email for PubMed API access
Entrez.email = "your.email@example.com" 

# Update these strings to match the exact names in your 'ollama list'
TAGGING_MODEL = "qwen2.5:7b" 
EVAL_MODELS = ["qwen2.5:7b"] # You can add "llama3.2" here if you have it

TAXONOMY = """
Core Disease Tags: Non-Small Cell Lung Carcinoma, Lung Adenocarcinoma, Lung Squamous Cell Carcinoma, Large Cell Lung Carcinoma, Metastatic NSCLC, Early-Stage NSCLC, Advanced-Stage NSCLC.
Molecular & Biomarker Tags: Biomarker Discovery, Predictive Biomarkers, Prognostic Biomarkers, Diagnostic Biomarkers, Molecular Profiling, Genomic Alterations, Tumor Mutational Burden (TMB), Microsatellite Instability (MSI), PD-L1 Expression, Circulating Tumor DNA (cDNA), Liquid Biopsy, Radiomic Biomarkers, Transcriptomic Signatures, Proteomics, Multi-omics Integration.
AI / Computational Method Tags: Artificial Intelligence, Machine Learning, Deep Learning, Neural Networks, Convolutional Neural Networks (CNN), Transformer Models, Natural Language Processing (NLP), Explainable AI (XAI), Federated Learning, Reinforcement Learning, Supervised Learning, Unsupervised Learning, Feature Selection, Model Interpretability, Predictive Modeling.
Data Modalities: Radiomics, Pathomics, Histopathology Imaging, Whole Slide Imaging (WSI), Computed Tomography (CT), Positron Emission Tomography (PET), Genomic Sequencing, RNA Sequencing, Electronic Health Records (EHR), Clinical Trial Data.
Therapeutic Context: Immunotherapy, Targeted Therapy, EGFR Mutation, ALK Rearrangement, KRAS Mutation, BRAF Mutation, Immune Checkpoint Inhibitors, Treatment Response Prediction, Drug Resistance.
Clinical & Translational Context: Precision Oncology, Personalized Medicine, Clinical Decision Support Systems, Risk Stratification, Survival Analysis, Progression-Free Survival (PFS), Overall Survival (OS), Translational Research.
"""

QUESTIONS = [
    "What artificial intelligence techniques have been applied to biomarker discovery in Non-Small Cell Lung Carcinoma?",
    "Which machine learning models have been used to identify diagnostic biomarkers in NSCLC?",
    "How has deep learning been used to discover prognostic biomarkers in NSCLC patients?",
    "What studies describe AI-driven radiomic biomarker discovery for NSCLC using CT imaging?",
    "How has AI been used to predict treatment response biomarkers in NSCLC immunotherapy?",
    "Which genomic biomarkers in NSCLC have been identified using machine learning approaches?",
    "How has multi-omics data integration with artificial intelligence contributed to biomarker discovery in NSCLC?",
    "What role do convolutional neural networks play in histopathology-based biomarker discovery for NSCLC?",
    "How are explainable AI methods applied in validating biomarker discovery models for NSCLC?",
    "What validation strategies are reported for AI-discovered biomarkers in NSCLC (e.g., external cohort validation, cross-validation)?"
]

def query_ollama(prompt, model):
    """Interacts with local Ollama models via API."""
    url = "http://localhost:11434/api/generate"
    data = {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0.1}}
    req = urllib.request.Request(url, data=json.dumps(data).encode('utf-8'), headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req) as response:
            return json.loads(response.read().decode('utf-8')).get('response', '')
    except Exception as e:
        print(f"Error querying Ollama: {e}")
        return ""

# ==============================================================================
# STEP 1: FETCH DOCUMENTS FROM PUBMED
# ==============================================================================
print("\n--- STEP 1: Fetching 36 Documents from PubMed ---")
search_term = "nsclc artificial intelligence biomarker discovery"
handle = Entrez.esearch(db="pubmed", term=search_term, retmax=36)
record = Entrez.read(handle)
handle.close()

handle = Entrez.efetch(db="pubmed", id=record["IdList"], retmode="xml")
records = Entrez.read(handle)
handle.close()

documents = []
for p in records['PubmedArticle']:
    pmid = p['MedlineCitation']['PMID']
    title = p['MedlineCitation']['Article']['ArticleTitle']
    # Handle missing abstracts gracefully
    abstract_list = p['MedlineCitation']['Article'].get('Abstract', {}).get('AbstractText', ['No abstract available.'])
    abstract = " ".join([str(t) for t in abstract_list])
    documents.append({"ID": str(pmid), "Title": title, "Text": abstract})

print(f"Successfully loaded {len(documents)} documents.")

# ==============================================================================
# STEP 2 & 3: TAGGING
# ==============================================================================
def extract_tags(text, model=TAGGING_MODEL):
    prompt = f"Extract exact matching tags from the taxonomy for this text. Return ONLY comma-separated tags.\n\nTaxonomy:\n{TAXONOMY}\n\nText:\n{text[:1500]}"
    res = query_ollama(prompt, model)
    return [t.strip() for t in res.split(',') if len(t.strip()) > 2]

print(f"\n--- STEP 2 & 3: Tagging Docs and Questions using {TAGGING_MODEL} ---")
for doc in tqdm(documents, desc="Tagging Documents"):
    doc["Tags"] = extract_tags(doc["Title"] + " " + doc["Text"])

question_data = []
for q in tqdm(QUESTIONS, desc="Tagging Questions"):
    question_data.append({"Question": q, "Tags": extract_tags(q)})

df_questions = pd.DataFrame(question_data)
df_documents = pd.DataFrame(documents)

# ==============================================================================
# STEP 4 & 5: RETRIEVAL & EVALUATION
# ==============================================================================
print("\n--- STEP 4 & 5: Measuring Retrieval (Precision@5 & Recall) ---")

embedder = SentenceTransformer('all-MiniLM-L6-v2')
# Embed the tags for retrieval
doc_tag_strings = [" ".join(d["Tags"]) for d in documents]
doc_embeddings = embedder.encode(doc_tag_strings)

def get_relevance_score(question, doc_text, model):
    prompt = f"Question: {question}\nDocument: {doc_text[:1500]}\nRate how relevant this document is to answering the question on a scale of 0 to 10. Return ONLY the number."
    res = query_ollama(prompt, model).strip()
    try:
        # Simple extraction of the numeric value
        nums = [s for s in res.split() if s.replace('.','',1).isdigit()]
        return float(nums[0]) if nums else 0.0
    except:
        return 0.0

final_metrics = []

for q_idx, q_info in enumerate(tqdm(question_data, desc="Evaluating Queries")):
    q_vec = embedder.encode([" ".join(q_info["Tags"])])
    sims = cosine_similarity(q_vec, doc_embeddings)[0]
    top_5_indices = np.argsort(sims)[::-1][:5]
    
    for model_name in EVAL_MODELS:
        total_relevant = 0
        relevant_in_top_5 = 0
        
        # Establishing Ground Truth per Question per Model
        for d_idx, doc in enumerate(documents):
            score = get_relevance_score(q_info["Question"], doc["Title"] + " " + doc["Text"], model_name)
            is_relevant = 1 if score >= 7.0 else 0
            
            total_relevant += is_relevant
            if d_idx in top_5_indices and is_relevant == 1:
                relevant_in_top_5 += 1
                
        p_at_5 = relevant_in_top_5 / 5.0
        recall = relevant_in_top_5 / total_relevant if total_relevant > 0 else 0.0
        
        final_metrics.append({
            "Question": f"Q{q_idx + 1}",
            "Model": model_name,
            "Precision@5": round(p_at_5, 3),
            "Recall": round(recall, 3)
        })

df_outputs = pd.DataFrame(final_metrics)

# ==============================================================================
# FINAL OUTPUT
# ==============================================================================
print("\n" + "="*50)
print("FINAL EVALUATION METRICS")
print("="*50)
print(df_outputs.to_string(index=False))

excel_filename = 'nsclc_analysis_results.xlsx'
with pd.ExcelWriter(excel_filename, engine='openpyxl') as writer:
    df_questions.to_excel(writer, sheet_name='Question Tagging', index=False)
    df_documents.to_excel(writer, sheet_name='Paper Tagging', index=False)
    df_outputs.to_excel(writer, sheet_name='Model Outputs', index=False)

print(f"\nPipeline Complete. Results saved to '{excel_filename}'.")