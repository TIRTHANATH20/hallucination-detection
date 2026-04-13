import requests

def verify(paragraph, answer):
    # We add a request for the specific subject/actor mismatch
    prompt = (f"Auditor: In '{answer}', is the actor (Subject) performing the action correctly per '{paragraph}'? "
              f"Format: REASONING: <brief> | STATUS: <Hallucination Detected/No Hallucination> | ELEMENTS: <identify the wrong subject/actor or None>")
    try:
        res = requests.post("http://localhost:11434/api/generate", json={"model": "qwen2.5:7b", "prompt": prompt, "stream": False})
        out = res.json().get("response", "").strip()
        is_h = "Hallucination Detected" in out
        
        # Parse the elements out of the response
        elements = out.split("ELEMENTS:")[-1].strip() if "ELEMENTS:" in out else "None"
        return is_h, out, elements
    except Exception as e:
        return False, f"REASONING: Error {str(e)} | STATUS: No Hallucination", "None"