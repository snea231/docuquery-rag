import sys
sys.stdout.reconfigure(encoding="utf-8")
import time
from rag import answer

# (question, keyword that must appear in the answer)
TESTS = [
    ("How many days of paid leave do employees get per year?", "18"),
    ("How many weeks of maternity leave for the first two children?", "26"),
    ("How many days of paternity leave are given?", "10"),
    ("What is the notice period after confirmation?", "90"),
    ("What is the notice period during probation?", "30"),
    ("How long is the probation period?", "6 months"),
    ("What is the employee referral bonus?", "20,000"),
    ("What is the referral bonus for Manager and above?", "40,000"),
    ("What is the monthly internet reimbursement limit?", "1,000"),
    ("How many work from home days are allowed per week?", "2"),
    ("How many days of earned leave can be carried forward?", "10"),
    ("After how many years is gratuity payable?", "5 years"),
    ("What is the sum insured under group health insurance?", "5,00,000"),
    ("Within how many days is full and final settlement processed?", "45"),
    ("Within how many days must expense claims be submitted?", "30"),
    ("What is the policy on cryptocurrency trading?", "know"),  # not in the document
]


def norm(s: str) -> str:
    return s.lower().replace(",", "")


passed = 0
for q, kw in TESTS:
    ans, _ = answer(q)
    ok = norm(kw) in norm(ans)
    passed += ok
    print("PASS" if ok else "FAIL", "|", q)
    print("    ->", ans[:150].replace("\n", " "))
    time.sleep(2)  # avoids Groq rate limits

print(f"\nAccuracy: {passed}/{len(TESTS)} = {passed / len(TESTS):.0%}")