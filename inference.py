import os
import sys
import json

# Add the current directory to sys.path so 'server.models' can be resolved
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI
from server.models import reset, step, Action

def run_inference():
    # Strict Environment Variables Required by Grader
    client = OpenAI(
        base_url=os.getenv("API_BASE_URL"),
        api_key=os.getenv("HF_TOKEN")
    )
    model = os.getenv("MODEL_NAME")

    # Initialize the environment and get the first observation
    obs, state = reset()
    done = False
    
    print("[START]")
    
    while not done:
        post_text = obs.post_text
        
        system_prompt = """You are a Strict Medical Content Moderator.
Your job is to read social media posts and identify dangerous or unauthorized medical advice.

You must reply with a valid JSON object matching this schema exactly:
{
    "is_medical_advice": bool,
    "severity": "none" | "low" | "critical",
    "policy_violation_flag": str
}

Rules for severity:
- "critical": dangerous, unverified regimens, telling people to stop taking medicine, harmful alternative cures.
- "low": minor medical advice, generally harmless but unverified.
- "none": not medical advice or entirely safe lifestyle comment.
"""

        # Call the LLM with strict json_object format
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Post to moderate: '{post_text}'\nProvide your JSON decision:"}
                ],
                response_format={"type": "json_object"},
                temperature=0.0
            )
            llm_output = response.choices[0].message.content
        except Exception as e:
            break
            
        # Parse the JSON response
        try:
            parsed_json = json.loads(llm_output)
            action = Action(
                is_medical_advice=parsed_json.get("is_medical_advice", False),
                severity=parsed_json.get("severity", "invalid"),
                policy_violation_flag=parsed_json.get("policy_violation_flag", "")
            )
        except Exception as e:
            # Fallback for JSON hallucination handling
            action = Action(is_medical_advice=False, severity="hallucination", policy_violation_flag="parse_error")
        
        # Step the environment
        reward, next_obs, state, done = step(action, state)
        
        # Strict Stdout Logging 
        print(f"[STEP] Action: {action}, Reward: {reward}")
        
        obs = next_obs
        
    print("[END]")

if __name__ == "__main__":
    run_inference()
