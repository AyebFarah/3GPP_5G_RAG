"""Dev questions for the router. They are NOT the test set: they were written separately."""
import pytest

from src.rag.routing import ALL_SPECS, S23, S24, route

CASES = [
    ("What does cause #9 mean in 5GMM?", [S24]),
    ("What is the value of timer T3510?", [S24]),
    ("Which information elements does the REGISTRATION REQUEST message contain?", [S24]),
    ("What is the purpose of the SECURITY MODE COMMAND message?", [S24]),
    ("What is the role of the UPF?", [S23]),
    ("Which reference points connect the AMF and the gNB?", [S23]),
    ("What is a QoS flow?", [S23]),
    ("Describe the 5G service-based architecture.", [S23]),
    ("Describe the registration procedure and the NAS messages exchanged between the UE and the AMF.", ALL_SPECS),
    ("What is an S-NSSAI?", ALL_SPECS),                       # no clue -> both
    ("How many subcarriers are in a resource block?", ALL_SPECS),  # no clue -> both
    ("What happens to the N2 connection when the UE enters CM-IDLE?", [S23]),
    ("What are the SSC modes for PDU sessions?", [S23]),
    ("How does a UE move from RM-DEREGISTERED to RM-REGISTERED, and which NAS messages carry this?", ALL_SPECS),
    ("In which substates can the UE be while in 5GMM-DEREGISTERED?", [S24]),
]


@pytest.mark.parametrize("question,expected", CASES)
def test_route(question, expected):
    assert route(question) == expected