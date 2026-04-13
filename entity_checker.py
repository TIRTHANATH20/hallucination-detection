import requests

def verify(paragraph, answer):
    # Prompt now asks for specific sub-categories 1.A or 1.B
    prompt = (f"Auditor: Check if '{answer}' contains nouns/names not in '{paragraph}'. "
              f"If the name is a real-world entity but not in the paragraph, it is '1.B'. "
              f"If the name is totally made up/fake, it is '1.A'. "
              f"Format: REASONING: <brief> | STATUS: <1.A/1.B/None> | ELEMENTS: <names>")
    try:
        res = requests.post("http://localhost:11434/api/generate", json={"model": "qwen2.5:7b", "prompt": prompt, "stream": False})
        out = res.json().get("response", "").strip()
        
        is_1a = "1.A" in out
        is_1b = "1.B" in out
        elements = out.split("ELEMENTS:")[-1].strip() if "ELEMENTS:" in out else "None"
        return is_1a, is_1b, out, elements
    except Exception as e:
        return False, False, f"REASONING: Error {str(e)} | STATUS: None", "None"