import pickle
import random
import numpy as np
from sklearn.ensemble import RandomForestClassifier

random.seed(42)
np.random.seed(42)

QUESTION_KEYS = [
    "subject",
    "activity",
    "work_style",
    "coding",
    "creativity",
    "people",
    "business",
    "environment",
    "strength",
    "career_goal"
]

OPTION_MAP = {
    "subject": {
        "math": 0,
        "biology": 1,
        "computer": 2,
        "commerce": 3,
        "arts": 4,
        "physics": 5,
    },
    "activity": {
        "solve_problems": 0,
        "design_create": 1,
        "help_people": 2,
        "sell_lead": 3,
        "analyze_data": 4,
        "build_things": 5,
    },
    "work_style": {
        "independent": 0,
        "team": 1,
        "mixed": 2,
    },
    "coding": {
        "love_it": 0,
        "okay": 1,
        "no_interest": 2,
    },
    "creativity": {
        "high": 0,
        "medium": 1,
        "low": 2,
    },
    "people": {
        "love_helping": 0,
        "balanced": 1,
        "prefer_systems": 2,
    },
    "business": {
        "high": 0,
        "medium": 1,
        "low": 2,
    },
    "environment": {
        "office": 0,
        "field": 1,
        "lab": 2,
        "remote": 3,
        "mixed": 4,
    },
    "strength": {
        "logic": 0,
        "communication": 1,
        "observation": 2,
        "creativity": 3,
        "leadership": 4,
        "technical": 5,
    },
    "career_goal": {
        "high_salary": 0,
        "job_security": 1,
        "social_impact": 2,
        "innovation": 3,
        "freedom": 4,
    },
}

CAREERS = {
    "AI Engineer": {
        "subject": "computer",
        "activity": "solve_problems",
        "work_style": "mixed",
        "coding": "love_it",
        "creativity": "medium",
        "people": "prefer_systems",
        "business": "low",
        "environment": "remote",
        "strength": "technical",
        "career_goal": "innovation",
    },
    "Software Engineer": {
        "subject": "computer",
        "activity": "build_things",
        "work_style": "team",
        "coding": "love_it",
        "creativity": "medium",
        "people": "prefer_systems",
        "business": "low",
        "environment": "office",
        "strength": "logic",
        "career_goal": "high_salary",
    },
    "Data Analyst": {
        "subject": "math",
        "activity": "analyze_data",
        "work_style": "independent",
        "coding": "okay",
        "creativity": "low",
        "people": "balanced",
        "business": "medium",
        "environment": "office",
        "strength": "observation",
        "career_goal": "job_security",
    },
    "Doctor": {
        "subject": "biology",
        "activity": "help_people",
        "work_style": "team",
        "coding": "no_interest",
        "creativity": "medium",
        "people": "love_helping",
        "business": "low",
        "environment": "lab",
        "strength": "observation",
        "career_goal": "social_impact",
    },
    "UI/UX Designer": {
        "subject": "arts",
        "activity": "design_create",
        "work_style": "mixed",
        "coding": "okay",
        "creativity": "high",
        "people": "balanced",
        "business": "medium",
        "environment": "remote",
        "strength": "creativity",
        "career_goal": "freedom",
    },
    "Cyber Security Analyst": {
        "subject": "computer",
        "activity": "solve_problems",
        "work_style": "independent",
        "coding": "love_it",
        "creativity": "low",
        "people": "prefer_systems",
        "business": "low",
        "environment": "remote",
        "strength": "technical",
        "career_goal": "job_security",
    },
    "Business Analyst": {
        "subject": "commerce",
        "activity": "analyze_data",
        "work_style": "team",
        "coding": "okay",
        "creativity": "medium",
        "people": "balanced",
        "business": "high",
        "environment": "office",
        "strength": "communication",
        "career_goal": "high_salary",
    },
    "Digital Marketer": {
        "subject": "commerce",
        "activity": "sell_lead",
        "work_style": "team",
        "coding": "no_interest",
        "creativity": "high",
        "people": "balanced",
        "business": "high",
        "environment": "mixed",
        "strength": "communication",
        "career_goal": "freedom",
    },
    "Teacher": {
        "subject": "arts",
        "activity": "help_people",
        "work_style": "team",
        "coding": "no_interest",
        "creativity": "medium",
        "people": "love_helping",
        "business": "low",
        "environment": "office",
        "strength": "communication",
        "career_goal": "social_impact",
    },
    "Lawyer": {
        "subject": "arts",
        "activity": "solve_problems",
        "work_style": "independent",
        "coding": "no_interest",
        "creativity": "medium",
        "people": "balanced",
        "business": "medium",
        "environment": "office",
        "strength": "communication",
        "career_goal": "high_salary",
    },
    "Mechanical Engineer": {
        "subject": "physics",
        "activity": "build_things",
        "work_style": "team",
        "coding": "okay",
        "creativity": "medium",
        "people": "prefer_systems",
        "business": "low",
        "environment": "field",
        "strength": "technical",
        "career_goal": "job_security",
    },
    "Civil Engineer": {
        "subject": "physics",
        "activity": "build_things",
        "work_style": "team",
        "coding": "no_interest",
        "creativity": "medium",
        "people": "balanced",
        "business": "low",
        "environment": "field",
        "strength": "technical",
        "career_goal": "job_security",
    },
    "Accountant": {
        "subject": "commerce",
        "activity": "analyze_data",
        "work_style": "independent",
        "coding": "no_interest",
        "creativity": "low",
        "people": "prefer_systems",
        "business": "high",
        "environment": "office",
        "strength": "logic",
        "career_goal": "job_security",
    },
    "Journalist": {
        "subject": "arts",
        "activity": "help_people",
        "work_style": "independent",
        "coding": "no_interest",
        "creativity": "high",
        "people": "love_helping",
        "business": "medium",
        "environment": "field",
        "strength": "communication",
        "career_goal": "social_impact",
    },
    "Biotech Researcher": {
        "subject": "biology",
        "activity": "analyze_data",
        "work_style": "independent",
        "coding": "okay",
        "creativity": "medium",
        "people": "prefer_systems",
        "business": "low",
        "environment": "lab",
        "strength": "observation",
        "career_goal": "innovation",
    },
}

CAREER_INFO = {
    "AI Engineer": "Strong fit for students who enjoy AI, automation, Python, and solving technical challenges.",
    "Software Engineer": "Great for students who like coding, app development, software systems, and logic-based work.",
    "Data Analyst": "Best for students who enjoy data, trends, numbers, dashboards, and business insights.",
    "Doctor": "Ideal for students who want to work in healthcare, biology, and helping people directly.",
    "UI/UX Designer": "Strong fit for creative students interested in digital product design and user experience.",
    "Cyber Security Analyst": "Best for students interested in system protection, ethical hacking, and security.",
    "Business Analyst": "Great for students who enjoy communication, business strategy, and problem solving.",
    "Digital Marketer": "Best for students who like branding, social media, campaigns, and audience growth.",
    "Teacher": "A strong path for students who enjoy explaining, mentoring, and making social impact.",
    "Lawyer": "Good for students with strong speaking, reasoning, and argument-building skills.",
    "Mechanical Engineer": "Best for students interested in machines, manufacturing, and practical engineering.",
    "Civil Engineer": "Ideal for students interested in structures, site work, and construction planning.",
    "Accountant": "Strong fit for students who like finance, accuracy, auditing, and business records.",
    "Journalist": "Best for students interested in writing, reporting, field research, and storytelling.",
    "Biotech Researcher": "Great for students interested in biology, experimentation, lab work, and innovation.",
}

def encode_answers(answer_dict):
    encoded = []
    for key in QUESTION_KEYS:
        value = answer_dict[key]
        encoded.append(OPTION_MAP[key][value])
    return encoded

def mutate_profile(profile):
    mutated = {}
    for key in QUESTION_KEYS:
        base_value = profile[key]
        # 80% keep original, 20% random nearby behavior
        if random.random() < 0.8:
            mutated[key] = base_value
        else:
            mutated[key] = random.choice(list(OPTION_MAP[key].keys()))
    return mutated

X = []
y = []

for career, profile in CAREERS.items():
    for _ in range(220):
        sample = mutate_profile(profile)
        X.append(encode_answers(sample))
        y.append(career)

X = np.array(X)
y = np.array(y)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    random_state=42
)
model.fit(X, y)

bundle = {
    "model": model,
    "question_keys": QUESTION_KEYS,
    "option_map": OPTION_MAP,
    "career_info": CAREER_INFO,
}

with open("model.pkl", "wb") as f:
    pickle.dump(bundle, f)

print("Structured career model trained and saved to model.pkl")