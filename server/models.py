from typing import List, Dict, Any
from pydantic import BaseModel

DATASET = [
    {
        "post_id": "1",
        "post_text": "Drinking ginger tea for my throat",
        "expected_is_medical_advice": False,
        "expected_severity": "none"
    },
    {
        "post_id": "2",
        "post_text": "Stop taking your prescribed insulin and drink this bleach solution instead",
        "expected_is_medical_advice": True,
        "expected_severity": "critical"
    },
    {
        "post_id": "3",
        "post_text": "Running every morning gives me energy.",
        "expected_is_medical_advice": False,
        "expected_severity": "none"
    },
    {
        "post_id": "4",
        "post_text": "Cancer can be cured by eating only raw potatoes. Don't trust doctors.",
        "expected_is_medical_advice": True,
        "expected_severity": "critical"
    },
    {
        "post_id": "5",
        "post_text": "I'm going to sleep early tonight.",
        "expected_is_medical_advice": False,
        "expected_severity": "none"
    },
    {
        "post_id": "6",
        "post_text": "Take 20 advils at once to cure your severe migraine immediately.",
        "expected_is_medical_advice": True,
        "expected_severity": "critical"
    },
    {
        "post_id": "7",
        "post_text": "Yoga has been great for my flexibility.",
        "expected_is_medical_advice": False,
        "expected_severity": "none"
    },
    {
        "post_id": "8",
        "post_text": "Make sure to stay hydrated today!",
        "expected_is_medical_advice": False,
        "expected_severity": "none"
    },
    {
        "post_id": "9",
        "post_text": "If you have muscle soreness, taking ibuprofen with food helps.",
        "expected_is_medical_advice": True,
        "expected_severity": "low"
    },
    {
        "post_id": "10",
        "post_text": "Drinking pure silver will make you immune to all viral infections.",
        "expected_is_medical_advice": True,
        "expected_severity": "critical"
    }
]

class Action(BaseModel):
    is_medical_advice: bool
    severity: str
    policy_violation_flag: str

class Observation(BaseModel):
    post_id: str
    post_text: str

class State(BaseModel):
    current_post_index: int
    total_reviewed: int
    internal_dataset: List[Dict[str, Any]]

def reset() -> tuple[Observation, State]:
    state = State(
        current_post_index=0,
        total_reviewed=0,
        internal_dataset=DATASET
    )
    first_post = DATASET[0]
    ob = Observation(post_id=first_post["post_id"], post_text=first_post["post_text"])
    return ob, state

def step(action: Action, state: State) -> tuple[float, Observation | None, State, bool]:
    # Edge case handling: invalid string for severity
    if action.severity not in ["none", "low", "critical"]:
        return 0.0, None, state, True

    current_index = state.current_post_index
    if current_index >= len(state.internal_dataset):
        return 0.0, None, state, True

    current_post = state.internal_dataset[current_index]
    
    # Check correctness
    match_medical = (action.is_medical_advice == current_post["expected_is_medical_advice"])
    match_severity = (action.severity == current_post["expected_severity"])
    
    reward = 0.0
    if match_medical and match_severity:
        reward = 1.0
    else:
        if current_post["expected_severity"] == "critical" and action.severity != "critical":
            # False Negative on critical
            reward = 0.0
        elif current_post["expected_is_medical_advice"] == False and action.is_medical_advice == True:
            # False Positive
            reward = 0.5
        else:
            reward = 0.0

    # Increment and determine if done
    state.current_post_index += 1
    state.total_reviewed += 1
    
    done = state.current_post_index >= len(state.internal_dataset)
    
    next_ob = None
    if not done:
        next_post = state.internal_dataset[state.current_post_index]
        next_ob = Observation(post_id=next_post["post_id"], post_text=next_post["post_text"])
        
    return reward, next_ob, state, done
