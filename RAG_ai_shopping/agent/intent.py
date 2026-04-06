"""Lightweight intent classifier + entity extractor.

This is intentionally simple: it uses keyword matching and some regexes. You may
replace it with an LLM-based classifier if you prefer.
"""
import re
from typing import Dict, Any


def classify_intent(text: str) -> str:
    t = text.lower()

    if re.search(r'\b(add|put)\b.*\b(cart)\b|\b(cart)\b.*\b(add|put)\b', t):
        return 'add_to_cart'

    if re.search(r'\b(create|place)\b.*\b(order|checkout)\b', t):
        return 'create_order'

    if re.search(r'\b(price|cost|how much)\b', t):
        return 'price_query'

    if re.search(r'\b(best|recommend|suggest)\b', t):
        return 'recommendation'

    if re.search(r'\b(under|below|less than)\b', t):
        return 'product_search'

    return 'product_search'


print("INTENT:", classify_intent("text me some good phones under $500"))


# def extract_entities(text: str) -> Dict[str, Any]:
#     entities = {'budget': None, 'product_name': None, 'quantity': 1}

#     # budget
#     m = re.search(r'(?:under|below|less than)\s*([\d,]+)', text.lower())
#     if m:
#         entities['budget'] = int(m.group(1).replace(',', ''))

#     # price expressed with currency symbol
#     m2 = re.search(r'\$\s*([\d,]+)', text)
#     if m2:
#         entities['budget'] = int(m2.group(1).replace(',', ''))

#     # quantity
#     m3 = re.search(r'\b(\d+)\s*(?:pieces|qty|quantity|units|x)\b', text.lower())
#     if m3:
#         entities['quantity'] = int(m3.group(1))

#     # product name heuristic: look for known product tokens in text (simple)
#     # real code should fuzzy-match against catalog
#     # We'll leave product_name empty here; assistant will try to match against results

#     return entities


def extract_entities(text: str) -> Dict[str, Any]:
    text_l = text.lower()

    entities = {
        'budget': None,
        'budget_operator': None,   # 'lt' (under) | 'gt' (over)
        'product_name': None,
        'quantity': 1
    }

    # ---------- budget with comparison ----------
    # under / below / less than
    m = re.search(r'(under|below|less than)\s*([\d,]+)', text_l)
    if m:
        entities['budget_operator'] = 'lt'
        entities['budget'] = int(m.group(2).replace(',', ''))

    # over / above / more than
    m = re.search(r'(over|above|more than)\s*([\d,]+)', text_l)
    if m:
        entities['budget_operator'] = 'gt'
        entities['budget'] = int(m.group(2).replace(',', ''))

    # currency-based price (default = under)
    m = re.search(r'\$\s*([\d,]+)', text)
    if m:
        entities['budget'] = int(m.group(1).replace(',', ''))
        if not entities['budget_operator']:
            entities['budget_operator'] = 'lt'

    # ---------- quantity ----------
    m = re.search(r'\b(\d+)\s*(pieces|qty|quantity|units|x)\b', text_l)
    if m:
        entities['quantity'] = int(m.group(1))

    return entities
