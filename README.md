# Hallucination Detection System

A sophisticated multi-level hallucination detection framework using Ollama's qwen2.5:7b model. This system detects three types of hallucinations in AI-generated responses: entity-based, intent-based, and semantic-based hallucinations.

## 📋 Overview

This system verifies whether answers contain hallucinations relative to a given paragraph by analyzing:

1. **Entity Hallucinations (1.A)** - Made-up or fictional entities not present in the source
2. **Out-of-Context Entities (1.B)** - Real entities not mentioned in the paragraph
3. **Intent Hallucinations (2.A)** - Wrong actor/subject performing an action
4. **Semantic Hallucinations (3.A)** - False relationships or mismatches in subject-action-object triples

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Ollama installed and running with qwen2.5:7b model
- Internet connection for initial requests module

### Installation

```bash
# Clone or download the project
cd Hallucination

# Install required dependencies
pip install requests

# (Optional) For advanced features
pip install sentence-transformers scikit-learn pandas numpy biopython
```

### Running the System

```bash
python main.py
```

The system will audit test cases and display:

- Hallucination verdict (Detected/Not Detected)
- Type of hallucination found
- Hallucinated elements identified
- Confusion matrix results (TP, FP, FN, TN)

## 📁 Project Structure

```
Hallucination/
├── main.py                 # Main orchestration script
├── entity_checker.py       # Detects entity-based hallucinations (1.A, 1.B)
├── intent_checker.py       # Detects intent/actor hallucinations (2.A)
├── semantic_checker.py     # Detects semantic/relationship hallucinations (3.A)
├── trest.py               # Testing and tagging utilities
├── trupe.py               # Supporting utilities
└── README.md              # This file
```

## 🔍 How It Works

### Entity Checker (`entity_checker.py`)

Identifies nouns/names in the answer that are:

- **1.A**: Totally made-up or fictional entities
- **1.B**: Real-world entities not mentioned in the source paragraph

**Example:**

```
Paragraph: "George Washington was the first president of the USA."
Answer: "George Washington invented electricity."
Result: 1.B (Entity mismatch - 'electricity' is not in the paragraph)
```

### Intent Checker (`intent_checker.py`)

Verifies that the actor (subject) performs the action correctly per the paragraph.

**Example:**

```
Paragraph: "The doctor examined the patient."
Answer: "The nurse examined the patient."
Result: Hallucination Detected (Wrong actor/subject)
```

### Semantic Checker (`semantic_checker.py`)

Validates that the subject-action-object (S-A-O) relationship is true.

**Example:**

```
Paragraph: "Alice gave the book to Bob."
Answer: "Bob gave the book to Alice."
Result: Hallucination Detected (False relationship)
```

## 📊 Output Format

The system produces formatted audit results with:

```
================================================================================
INPUT SUMMARY
----------------
Paragraph : [source text]
Question  : [question asked]
Answer    : [generated response]
----------------
VERDICT: [HALLUCINATION DETECTED / NO HALLUCINATION]
   [Type]: [Reasoning]

Hallucinated Element(s): [identified element or Relationship Mismatch]

CONFUSION MATRIX: [TP/FP/FN/TN] (Pred: [0/1] | Act: [0/1])
================================================================================
```

## ⚙️ Configuration

### Using Different Models

Edit the model name in each checker file:

```python
"model": "qwen2.5:7b"  # Change this to your model
```

Supported models:

- `qwen2.5:7b` (default)
- `llama3.2`
- Any Ollama-available model

### Ollama Connection

Default: `http://localhost:11434/api/generate`

To use a remote Ollama instance:

```python
requests.post("http://your-remote-host:11434/api/generate", ...)
```

## 📝 Hallucination Types

| Type                   | Code | Description                    | Detection Method |
| ---------------------- | ---- | ------------------------------ | ---------------- |
| Entity Hallucination   | 1.A  | Made-up/fictional entities     | Entity Checker   |
| Out-of-Context         | 1.B  | Real entities not in paragraph | Entity Checker   |
| Intent Hallucination   | 2.A  | Wrong actor/subject            | Intent Checker   |
| Semantic Hallucination | 3.A  | False relationships            | Semantic Checker |

## 🔧 Extending the System

### Adding Custom Checkers

1. Create a new file: `custom_checker.py`
2. Implement the `verify(paragraph, answer)` function
3. Return `(is_hallucination, raw_output, elements)`
4. Import and integrate in `main.py`

**Template:**

```python
import requests

def verify(paragraph, answer):
    prompt = f"Your custom prompt here: '{paragraph}' vs '{answer}'"
    try:
        res = requests.post("http://localhost:11434/api/generate",
                           json={"model": "qwen2.5:7b", "prompt": prompt, "stream": False})
        out = res.json().get("response", "").strip()
        is_h = "hallucination" in out.lower()
        elements = "extracted elements"
        return is_h, out, elements
    except Exception as e:
        return False, f"Error: {str(e)}", "None"
```

### Adding Test Cases

Edit the `test_cases` list in `main.py`:

```python
test_cases = [
    ("Your paragraph here", "Your question here", "Your answer here", 0),  # 0 = No hallucination
    ("Your paragraph here", "Your question here", "Your answer here", 1),  # 1 = Hallucination
]
```

## 🐛 Troubleshooting

**Issue**: Connection refused on port 11434

- Solution: Ensure Ollama is running: `ollama serve`

**Issue**: Model not found

- Solution: Download the model: `ollama pull qwen2.5:7b`

**Issue**: Slow responses

- Solution: The model generates text for each checker. Consider:
  - Using a faster model (if available)
  - Running on GPU if available
  - Batch processing multiple items

**Issue**: Returns "No Hallucination" when hallucination exists

- Solution: Refine the prompt detection logic in the checker files

## 📈 Performance Metrics

The system tracks:

- **True Positives (TP)**: Correctly identified hallucinations
- **False Positives (FP)**: Incorrectly flagged as hallucinations
- **False Negatives (FN)**: Missed hallucinations
- **True Negatives (TN)**: Correctly identified non-hallucinations

Confusion matrix is printed in output as A/B/C/D:

- A = TN (True Negative)
- B = FN (False Negative)
- C = FP (False Positive)
- D = TP (True Positive)

## 💡 Use Cases

✅ **QA System Verification** - Check if chatbot answers match source documents  
✅ **RAG Pipeline Validation** - Verify retrieval-augmented generation responses  
✅ **Content Moderation** - Detect misleading or false information  
✅ **Model Evaluation** - Test LLM output quality  
✅ **Research Paper Review** - Validate factual accuracy  
✅ **Healthcare Applications** - Ensure medical information accuracy

## 🔐 Best Practices

1. **Always verify source documents** - Quality of detection depends on source quality
2. **Test on diverse data** - Include edge cases and domain-specific content
3. **Monitor performance** - Track precision, recall, and F1 scores
4. **Refine prompts** - Customize prompts for your domain
5. **Use ensemble approach** - Combine multiple checkers for better accuracy

## 📚 References

- Ollama Documentation: https://ollama.ai
- Hallucination in LLMs: https://arxiv.org/abs/2309.01219
- RAG Evaluation: https://arxiv.org/abs/2401.15884

## 📄 License

This project is part of the RESPONSIBLE initiative for responsible AI development.

## 👤 Author

TIRTHANATH20

## 🤝 Contributing

To contribute improvements:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📧 Support

For issues, questions, or suggestions, please open a GitHub issue.

---

**Status**: Active Development ✨  
**Last Updated**: April 2026  
**Version**: 1.0.0
