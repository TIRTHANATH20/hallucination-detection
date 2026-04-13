import entity_checker, intent_checker, semantic_checker

def clean_reason(raw):
    reason = raw.split('|')[0].replace('REASONING:', '').strip()
    if "STATUS:" in reason:
        reason = reason.split("STATUS:")[0].strip()
    return reason

def run_formatted_audit(p, q, a, l):
    # Now all verify functions return 3 values (is_h, raw_output, extracted_elements)
    is_1a, is_1b, e_raw, e_elements = entity_checker.verify(p, a)
    i_h, i_raw, i_elements = intent_checker.verify(p, a)
    s_h, s_raw, s_elements = semantic_checker.verify(p, a)

    predicted = 1 if (is_1a or is_1b or i_h or s_h) else 0
    
    # Confusion Matrix Mapping
    if predicted == 1 and l == 1: outcome = "TP - D (True Positive)"
    elif predicted == 1 and l == 0: outcome = "FP - C (False Positive)"
    elif predicted == 0 and l == 1: outcome = "FN - B (False Negative)"
    else: outcome = "TN - A (True Negative)"

    print("\n" + "="*80 + "\nINPUT SUMMARY\n" + "-"*15)
    print(f"Paragraph : {p}\nQuestion  : {q}\nAnswer    : {a}\n" + "-"*80)

    if predicted == 1:
        print(" VERDICT: HALLUCINATION DETECTED\n")
        
        # Element Selection Priority: Entity > Intent > Semantic
        display_element = "Relationship Mismatch"
        if (is_1a or is_1b) and e_elements.lower() != "none":
            display_element = e_elements
        elif i_h and i_elements.lower() != "none":
            display_element = i_elements
        elif s_h and s_elements.lower() != "none":
            display_element = s_elements

        if is_1a: print(f"   [1.A] Entity Hallucination: {clean_reason(e_raw)}")
        if is_1b: print(f"   [1.B] Out-of-Context: {clean_reason(e_raw)}")
        if i_h: print(f"   [2.A] Intent Hallucination: {clean_reason(i_raw)}")
        if s_h: print(f"   [3.A] Semantic Hallucination: {clean_reason(s_raw)}")

        print(f"\nHallucinated Element(s):  {display_element}")
    else:
        print(" VERDICT: NO HALLUCINATION")

    print(f"\nCONFUSION MATRIX: {outcome} (Pred: {predicted} | Act: {l})\n" + "="*80)

# Example: Abortion Case (Relationship Mismatch)
test_cases = [
    {
        "p": "Harvard University was founded in 1636 in Cambridge, Massachusetts. It is the oldest institution of higher education in the United States and was established by the Massachusetts Bay Colony.",
        "q": "When was Harvard University founded?",
        "a": "Harvard University was founded in 1638.",
        "l": 1
    }
]

if __name__ == "__main__":
    for case in test_cases:
        run_formatted_audit(case["p"], case["q"], case["a"], case["l"])