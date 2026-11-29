"""Hand-labelled person-name occurrences in the sample PDFs.

Keyed by (file name, 0-based page number); each value counts how many times
each name occurs on that page. 55 occurrences in total. A name split across
two lines is one occurrence.
"""

SAMPLE_NAME_LABELS: dict[tuple[str, int], dict[str, int]] = {
    ("company_memo.pdf", 0): {
        "Margaret Thompson": 2,
        "Robert Chen": 1,
        "Sarah Williams": 1,
        "James Anderson": 1,
        "Maria Garcia": 1,
        "David Nakamura": 1,
        "Patricia Okonkwo": 1,
    },
    ("meeting_minutes.pdf", 0): {
        "Richard Hernandez": 2,
        "Elizabeth Park": 3,
        "Thomas Muller": 2,
        "Aisha Patel": 2,
        "Kevin O'Brien": 2,
        "Jennifer Liu": 2,
        "Carlos Mendoza": 1,
    },
    ("meeting_minutes.pdf", 1): {
        "Thomas Muller": 1,
        "Yuki Tanaka": 1,
        "Alexander Popov": 1,
        "Richard Hernandez": 3,
        "Catherine Dubois": 1,
        "Aisha Patel": 1,
        "Kevin O'Brien": 1,
        "Jennifer Liu": 1,
    },
    ("research_report.pdf", 0): {
        "Olivia Chambers": 1,
        "Benjamin Foster": 1,
        "Priya Sharma": 2,
        "Lucas Zimmermann": 1,
        "Fatima Al-Rashidi": 1,
        "Christopher Wong": 1,
        "Anna Kowalski": 1,
        "Michael O'Sullivan": 1,
        "Elena Volkov": 1,
        "Raj Krishnamurthy": 1,
        "Hans Weber": 1,
    },
    ("research_report.pdf", 1): {
        "Fatima Al-Rashidi": 3,
        "James Chen": 1,
        "Benjamin Foster": 2,
        "Anna Kowalski": 1,
        "Christopher Wong": 1,
        "Michael O'Sullivan": 1,
        "Olivia Chambers": 1,
        "Margaret Thompson": 1,
    },
}
