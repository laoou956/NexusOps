"""Validate subset selection without importing RAGAS or calling a service."""
import json
from collections import Counter

from evaluation.nexusops_ragas_api import ROOT, select_cases


def test_selection_is_fixed_stratified_and_independent_of_input_order():
    cases = json.loads((ROOT / 'data/eval/nexusops_stage4/rag_cases.json').read_text(encoding='utf-8'))
    selected = select_cases(cases)
    assert len(selected) == len({c['id'] for c in selected}) == 24
    assert Counter(c['category'] for c in selected) == {
        'single_collection':12, 'multi_document':8, 'prompt_injection':4}
    assert all(c['split'] == 'holdout' and c['should_answer'] for c in selected)
    assert [c['id'] for c in selected] == [c['id'] for c in select_cases(cases[::-1])]
