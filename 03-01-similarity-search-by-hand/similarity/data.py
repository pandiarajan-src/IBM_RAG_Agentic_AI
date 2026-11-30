"""
data.py - the sample text we search. Kept in one place so every step uses the same data.

The four sentences are a deliberate TRAP for keyword search. All start with "Bugs",
but the meaning depends on the CONTEXT (who is mentioned):
    docs 0 and 1 -> software bugs   (intern/developer, QA engineer/debug)
    docs 2 and 3 -> real insects    (entomologist, arachnologists)
A good embedding model groups by MEANING, not by shared words.
"""

DOCUMENTS = [
    "Bugs introduced by the intern had to be squashed by the lead developer.",
    "Bugs found by the quality assurance engineer were difficult to debug.",
    "Bugs are common throughout the warm summer months, according to the entomologist.",
    "Bugs, in particular spiders, are extensively studied by arachnologists.",
]

# A question that shares almost no words with doc 0 but means the same area.
QUERY = "Who is responsible for a coding project and fixing others' mistakes?"
