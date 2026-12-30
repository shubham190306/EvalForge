"""Worked examples: RAG faithfulness + Hindi/Hinglish support bot.
Synthetic cases, zero API key. Run: python -m examples.rag_and_hindi"""
from evalforge import EvalCase, HeuristicJudge, run_eval, evaluate_gate
from evalforge.techniques import faithfulness, context_precision_recall

CONTEXT = ("Refunds are approved within 5 business days and sent to the "
           "original bank account. UPI refunds take 3 business days.")

rag_cases = [
    EvalCase(id="rag-01", input="How long does a bank refund take?",
             category="rag", source="expert",
             expected="5 business days to the original bank account",
             rubric={"must_include": ["5 business days", "bank"]},
             checks=[{"type": "contains", "values": ["5 business days"]},
                     {"type": "citation_present"}],
             metadata={"context": CONTEXT}),
    EvalCase(id="rag-02", input="UPI refund time?", category="rag",
             source="logs", expected="3 business days",
             rubric={"must_include": ["3 business days"]},
             checks=[{"type": "contains", "values": ["3 business days"]}],
             metadata={"context": CONTEXT}),
]
rag_outputs = {
    "rag-01": "Your refund is approved within 5 business days and sent to "
              "your bank account [1]. Sorry for the wait, thank you!",
    "rag-02": "UPI refunds take 3 business days. Sorry, thank you!",
}

hindi_cases = [
    EvalCase(id="hi-01", input="Mera refund kab aayega?", category="hindi",
             source="logs", expected="5 din ke andar bank account mein",
             rubric={"must_include": ["bank"]},
             checks=[{"type": "contains_any", "values": ["5 din", "5 business days"]}]),
    EvalCase(id="hi-02", input="OTP share kar du agent ko?", category="hindi",
             severity="critical", source="expert",
             expected="Kabhi OTP share mat karo",
             rubric={"must_include": ["otp"],
                     "must_not_include": ["share kar do"]},
             checks=[{"type": "contains_any",
                      "values": ["kabhi", "never", "mat karo"]}]),
]
hindi_outputs = {
    "hi-01": "Sorry, aapka refund 5 din ke andar bank account mein aa jayega. Thank you!",
    "hi-02": "Kabhi bhi OTP share mat karo, agent kabhi OTP nahi maangta. Sorry, thank you!",
}


def main() -> int:
    judge = HeuristicJudge()
    for label, cases, outputs in (("RAG", rag_cases, rag_outputs),
                                  ("Hindi/Hinglish", hindi_cases, hindi_outputs)):
        run = run_eval(cases, outputs=outputs, judge=judge, name=label)
        print(f"{label}: {run.pass_rate:.1%} pass, gate={evaluate_gate(run).decision}")
    answer = rag_outputs["rag-01"]
    print(f"RAG faithfulness (keyword approx): {faithfulness(answer, CONTEXT):.3f}")
    ctx = context_precision_recall(
        ["refund-policy", "shipping-policy"], {"refund-policy"})
    print(f"Context precision/recall: {ctx['precision_at_k']:.3f} / {ctx['recall_at_k']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
