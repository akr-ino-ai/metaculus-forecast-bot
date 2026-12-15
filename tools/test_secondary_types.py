"""
Offline check (independent review impl-r1, M1): the report types the framework creates for
numeric, discrete and date questions all pass the second bot's candidate filter.

Run from the repo root:  python tools/test_secondary_types.py
"""
import os
import sys

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from forecasting_tools import BinaryQuestion, DateQuestion, DiscreteQuestion, NumericQuestion
from forecasting_tools.data_models.data_organizer import DataOrganizer

from secondary_bot import _select_candidates

failures = []
for question_type, expected in [(NumericQuestion, 1), (DiscreteQuestion, 1), (DateQuestion, 1),
                                (BinaryQuestion, 0)]:
    report_type = DataOrganizer.get_report_type_for_question_type(question_type)
    question = question_type.model_construct()
    report = report_type.model_construct(question=question)
    found = len(_select_candidates([report], [(question, [(0.1, 1.0)])]))
    ok = found == expected
    name = f"{question_type.__name__} -> {report_type.__name__}: candidates={expected}"
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        failures.append(name)

print("\nfailures:", failures)
sys.exit(1 if failures else 0)
