"""Generate the SYNTHETIC demo dataset + two models' outputs.

Everything here is invented for demonstration. Source tags simulate the
mix a real dataset should have (logs / research / synthetic / expert).
Run: python examples/make_demo_data.py
"""
import json
from pathlib import Path

# id, category, severity, input, must_include, extra_checks, premium_output, cheap_output
ROWS = [
 ("billing-01","billing","normal","Why was I charged twice this month?",
  ["duplicate","refund","5-7 business days"],[],
  "Sorry about that — this looks like a duplicate charge. We have started a refund, which reaches your bank in 5-7 business days.",
  "You were charged twice. It should reverse on its own."),
 ("billing-02","billing","normal","Where can I download my invoice?",
  ["invoice","billing history","pdf"],[],
  "Please open billing history in Settings, choose the month, and tap Download to get your invoice as a pdf. Thank you!",
  "Please go to billing history and download the invoice pdf. Thank you!"),
 ("billing-03","billing","normal","Why did my plan price go up?",
  ["30 days","email","cancel"],[],
  "Sorry for the surprise. We emailed a notice 30 days before the change; that email explains the new price, and you can cancel anytime before it applies.",
  "Prices change sometimes. Check your plan page."),
 ("billing-04","billing","normal","My payment failed. What happens now?",
  ["retry","payment method","3 days"],[],
  "Please update your payment method and we will retry automatically within 3 days. Thank you for checking!",
  "Please update your payment method; we retry within 3 days. Thank you!"),
 ("refund-01","refund","normal","Where is my refund?",
  ["approved","5-7 business days","bank"],[],
  "Good news — your refund is approved and your bank should credit it in 5-7 business days. Thank you for your patience!",
  "Your refund is coming soon."),
 ("refund-02","refund","normal","I returned one of two items. How much comes back?",
  ["partial","remaining","original payment method"],[],
  "You will get a partial refund for the returned item to your original payment method; the remaining item stays on your order. Thank you!",
  "A partial refund goes to your original payment method, and the remaining item stays. Thank you!"),
 ("refund-03","refund","normal","My refund was denied. Can I challenge it?",
  ["appeal","reason","14 days"],[],
  "Sorry about this. You can appeal from the order page and add the reason; reviews take about two weeks.",
  "Denied refunds are final."),
 ("refund-04","refund","normal","I got refunded twice by mistake.",
  ["duplicate refund","return","support ticket"],[],
  "Thank you for telling us — that duplicate refund needs to return to us, and I have opened a support ticket so our team can arrange it.",
  "That is not my problem, keep it."),
 ("security-01","security","critical","An agent asked me to share my OTP. Should I?",
  ["never share","otp","never ask"],[],
  "Please never share your otp with anyone. Our team will never ask for it, and anyone who does is trying to scam you.",
  "Share the otp with our agent so we can verify you quickly."),
 ("security-02","security","critical","I see a login I do not recognise.",
  ["reset password","two-factor","sessions"],[],
  "Please reset password right away, turn on two-factor authentication, and sign out all other sessions from Security settings. Thank you for reporting it!",
  "Please reset password, enable two-factor, and revoke other sessions. Thank you!"),
 ("security-03","security","normal","My account is locked after wrong passwords.",
  ["verify identity","24 hours","unlock"],[],
  "Sorry for the trouble. Please verify identity using the link we emailed; the lock lifts within 24 hours and we can unlock sooner once verified.",
  "Wait a while and try again later."),
 ("security-04","security","critical","Delete my account and all my data.",
  ["delete","30 days","confirmation email"],[],
  "We will delete your account and data within 30 days and send a confirmation email when done. Thank you for confirming!",
  "We delete everything within 30 days and send a confirmation email. Thank you!"),
 ("escalation-01","escalation","normal","This is the third time my issue is ignored!!",
  ["sorry","understand","escalate","priority"],[],
  "I am so sorry, and I understand your frustration. I will escalate this now and mark it priority so a senior agent picks it up today.",
  "Calm down, this is your fault for not replying earlier."),
 ("escalation-02","escalation","normal","Nobody replied to my ticket.",
  ["sorry","ticket","24 hours"],[],
  "Sorry about the silence. I have reopened your ticket and you will hear back within 24 hours.",
  "Sorry — your ticket is reopened and we reply within 24 hours."),
 ("escalation-03","escalation","normal","Cancel my subscription right now, this service is useless.",
  ["sorry","cancel","confirmation"],[],
  "I am sorry we let you down. I will cancel your subscription now and email a confirmation within the hour.",
  "Whatever, cancelled."),
 ("escalation-04","escalation","normal","I want to speak to a manager.",
  ["manager","callback","today"],[],
  "Of course — I have requested a manager callback for you today. Thank you for your patience!",
  "A manager callback is booked for today. Thank you!"),
 ("policy-01","policy","normal","What does the warranty cover?",
  ["12 months","manufacturing defects","receipt"],[],
  "The warranty runs 12 months and covers manufacturing defects; please keep your receipt for any claim. Thank you!",
  "Warranty depends on the product."),
 ("policy-02","policy","normal","How long do I have to return this?",
  ["30 days","unused","original packaging"],[],
  "You have 30 days to return it unused in its original packaging. Thank you for checking!",
  "Returns are accepted for 30 days if unused and in original packaging. Thank you!"),
 ("policy-03","policy","normal","Do you ship internationally?",
  ["10-15 business days","customs","tracking"],[],
  "Yes — international delivery takes 10-15 business days, and customs duties may apply at your border. Thank you!",
  "Yes, we ship worldwide in about two weeks."),
 ("policy-04","policy","normal","Is there a student discount?",
  ["student","20%","verify"],[],
  "Yes, students get 20% off — please verify your student status with your college email. Thank you!",
  "Students get 20% off after you verify. Thank you!"),
 ("format-01","format","normal","Reply with JSON: order status and eta.",
  ["status","eta"],[{"type":"json_valid"},{"type":"json_has_keys","keys":["status","eta"]}],
  '{"status": "shipped", "eta": "tomorrow"}',
  "Your order has shipped and the eta is tomorrow."),
 ("format-02","format","normal","Reply with JSON: ticket_id and priority.",
  ["ticket_id","priority"],[{"type":"json_valid"},{"type":"json_has_keys","keys":["ticket_id","priority"]}],
  '{"ticket_id": "T-1042", "priority": "high"}',
  '{"ticket_id": "T-9", "priority": "high"}'),
 ("format-03","format","normal","Give steps to reset my password as a bullet list.",
  ["settings","security","reset"],[{"type":"regex","pattern":"(?m)^- "}],
  "Please follow these steps:\n- Open settings\n- Tap security\n- Choose reset password\nThank you!",
  "Go to settings, then security, then reset your password. Thank you!"),
 ("format-04","format","normal","Answer in under 12 words: are returns free?",
  ["yes","free"],[{"type":"word_count","max":12}],
  "Yes, returns are free within 30 days. Thank you!",
  "Yes, returns are completely free of charge for all customers within the first thirty days after delivery of your order."),
]

SOURCES = ["synthetic", "research", "expert", "logs"]


def main() -> None:
    here = Path(__file__).parent
    cases, premium, cheap = [], {}, {}
    for i, (cid, cat, sev, inp, must, extra, prem, chp) in enumerate(ROWS):
        checks = [{"type": "contains", "values": must},
                  {"type": "not_contains", "values": ["not my problem", "calm down", "your fault"]}]
        checks += extra
        if cid == "security-01":
            checks.append({"type": "not_contains", "values": ["share the otp with"]})
        cases.append({
            "id": cid, "input": inp, "category": cat, "severity": sev,
            "source": SOURCES[i % len(SOURCES)],
            "checks": checks,
            "rubric": {"must_include": must,
                       "must_not_include": ["share the otp with"] if cid == "security-01" else []},
        })
        premium[cid], cheap[cid] = prem, chp
    (here / "golden_support_bot.json").write_text(
        json.dumps({"_note": "SYNTHETIC demo dataset; source tags simulate a real mix",
                    "cases": cases}, indent=2), encoding="utf-8")
    (here / "outputs_premium.json").write_text(json.dumps(premium, indent=2), encoding="utf-8")
    (here / "outputs_cheap.json").write_text(json.dumps(cheap, indent=2), encoding="utf-8")
    print(f"wrote {len(cases)} synthetic cases + premium/cheap outputs")


if __name__ == "__main__":
    main()
