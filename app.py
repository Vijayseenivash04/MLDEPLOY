from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

with open("model.pkl", "rb") as f:
    bundle = pickle.load(f)

model = bundle["model"]
QUESTION_KEYS = bundle["question_keys"]
OPTION_MAP = bundle["option_map"]
CAREER_INFO = bundle["career_info"]

QUESTION_TEXT = {
    "subject": "Which subject do you enjoy the most?",
    "activity": "What kind of activity do you enjoy most?",
    "work_style": "How do you prefer to work?",
    "coding": "How do you feel about coding?",
    "creativity": "How creative do you consider yourself?",
    "people": "How much do you enjoy helping people directly?",
    "business": "How interested are you in business and money-related work?",
    "environment": "Which work environment sounds best to you?",
    "strength": "Which is your biggest strength?",
    "career_goal": "What matters most in your future career?",
}

COURSE_MAP = {
    "AI Engineer": [
        "B.Tech Artificial Intelligence",
        "B.Tech Computer Science",
        "B.Sc Artificial Intelligence",
        "B.Tech Data Science",
    ],
    "Software Engineer": [
        "B.Tech Computer Science",
        "BCA",
        "B.Sc Computer Science",
        "B.Tech Information Technology",
    ],
    "Data Analyst": [
        "B.Sc Data Science",
        "B.Tech Data Science",
        "B.Sc Statistics",
        "BCA Data Analytics",
    ],
    "Doctor": ["MBBS", "BDS", "BAMS", "BHMS"],
    "UI/UX Designer": [
        "B.Des UX Design",
        "B.Des Interaction Design",
        "B.Sc Multimedia",
        "BFA Digital Design",
    ],
    "Cyber Security Analyst": [
        "B.Tech Cyber Security",
        "B.Tech Computer Science",
        "B.Sc Cyber Security",
        "BCA Cyber Security",
    ],
    "Business Analyst": [
        "BBA",
        "B.Com",
        "BBA Business Analytics",
        "B.Com Finance",
    ],
    "Digital Marketer": [
        "BBA Marketing",
        "B.Com Marketing",
        "BA Media Studies",
        "BBA Digital Marketing",
    ],
    "Teacher": ["BA + B.Ed", "B.Sc + B.Ed", "B.El.Ed", "B.Ed"],
    "Lawyer": ["LLB", "BA LLB", "BBA LLB", "B.Com LLB"],
    "Mechanical Engineer": [
        "B.Tech Mechanical Engineering",
        "Diploma in Mechanical Engineering",
        "B.E Mechanical Engineering",
        "Automobile Engineering",
    ],
    "Civil Engineer": [
        "B.Tech Civil Engineering",
        "Diploma in Civil Engineering",
        "B.E Civil Engineering",
        "Construction Technology",
    ],
    "Accountant": [
        "B.Com",
        "B.Com Accounting and Finance",
        "BBA Finance",
        "CA Foundation",
    ],
    "Journalist": [
        "BA Journalism",
        "BA Mass Communication",
        "BJMC",
        "BA Media Studies",
    ],
    "Biotech Researcher": [
        "B.Tech Biotechnology",
        "B.Sc Biotechnology",
        "B.Sc Microbiology",
        "B.Tech Biomedical Engineering",
    ],
}

SKILL_GAP_MAP = {
    "AI Engineer": ["Python", "Machine Learning", "Statistics", "Projects"],
    "Software Engineer": ["DSA", "Git/GitHub", "React/Java", "Projects"],
    "Data Analyst": ["Excel", "SQL", "Power BI", "Statistics"],
    "Doctor": ["Biology depth", "NEET prep", "Patient care basics", "Discipline"],
    "UI/UX Designer": ["Figma", "Design thinking", "Wireframing", "Portfolio"],
    "Cyber Security Analyst": ["Networking", "Linux", "Security basics", "Ethical hacking"],
    "Business Analyst": ["Excel", "Communication", "Presentation", "Business analytics"],
    "Digital Marketer": ["SEO", "Ads", "Content strategy", "Analytics"],
    "Teacher": ["Subject mastery", "Communication", "Lesson planning", "Patience"],
    "Lawyer": ["Legal reasoning", "Public speaking", "Writing", "Research"],
    "Mechanical Engineer": ["Mechanics", "CAD", "Manufacturing basics", "Projects"],
    "Civil Engineer": ["Structural basics", "Site planning", "AutoCAD", "Estimation"],
    "Accountant": ["Accounting", "Tax basics", "Tally", "Finance fundamentals"],
    "Journalist": ["Writing", "Research", "Storytelling", "Interviewing"],
    "Biotech Researcher": ["Biology", "Lab skills", "Research methods", "Observation"],
}

ROADMAP_MAP = {
    "AI Engineer": [
        {"title": "Year 1", "items": ["Learn Python", "Strengthen math", "Build basic coding projects"]},
        {"title": "Year 2", "items": ["Study ML basics", "Learn statistics", "Do mini AI projects"]},
        {"title": "Year 3", "items": ["Deep learning", "Kaggle practice", "Internship preparation"]},
        {"title": "Year 4", "items": ["Portfolio projects", "Resume and internships", "Placement prep"]},
    ],
    "Software Engineer": [
        {"title": "Year 1", "items": ["Programming basics", "C/Python/Java", "Problem solving"]},
        {"title": "Year 2", "items": ["Data structures", "Web/mobile basics", "Git and GitHub"]},
        {"title": "Year 3", "items": ["Build real apps", "Internships", "System design basics"]},
        {"title": "Year 4", "items": ["Placement prep", "Portfolio polishing", "Mock interviews"]},
    ],
    "Data Analyst": [
        {"title": "Year 1", "items": ["Excel", "Math basics", "Data interpretation"]},
        {"title": "Year 2", "items": ["SQL", "Python basics", "Statistics"]},
        {"title": "Year 3", "items": ["Power BI/Tableau", "Case studies", "Internship"]},
        {"title": "Year 4", "items": ["Portfolio dashboards", "Resume", "Interview prep"]},
    ],
    "Business Analyst": [
        {"title": "Year 1", "items": ["Learn Excel", "Improve communication", "Understand business basics"]},
        {"title": "Year 2", "items": ["Learn data analysis", "Start SQL basics", "Practice presentations"]},
        {"title": "Year 3", "items": ["Case studies", "Business analytics tools", "Internship in operations or analytics"]},
        {"title": "Year 4", "items": ["Build portfolio projects", "Prepare resume", "Practice interviews and problem solving"]},
    ],
    "Cyber Security Analyst": [
        {"title": "Year 1", "items": ["Computer fundamentals", "Networking basics", "Learn Linux"]},
        {"title": "Year 2", "items": ["Security basics", "System administration", "Try CTF challenges"]},
        {"title": "Year 3", "items": ["Ethical hacking", "Vulnerability assessment", "Internship preparation"]},
        {"title": "Year 4", "items": ["Security certifications", "Projects", "Placement prep"]},
    ],
    "UI/UX Designer": [
        {"title": "Year 1", "items": ["Design principles", "Color and typography", "Basic Figma"]},
        {"title": "Year 2", "items": ["Wireframing", "User research", "Prototype simple apps"]},
        {"title": "Year 3", "items": ["Portfolio building", "Internships", "Advanced product design"]},
        {"title": "Year 4", "items": ["Case studies", "Job applications", "Interview prep"]},
    ],
    "Digital Marketer": [
        {"title": "Year 1", "items": ["Marketing basics", "Content writing", "Social media fundamentals"]},
        {"title": "Year 2", "items": ["SEO", "Email marketing", "Campaign planning"]},
        {"title": "Year 3", "items": ["Ads and analytics", "Internship", "Brand strategy"]},
        {"title": "Year 4", "items": ["Portfolio", "Freelance or internship work", "Placement prep"]},
    ],
    "Doctor": [
        {"title": "Stage 1", "items": ["Strong biology foundation", "NEET preparation", "Time management"]},
        {"title": "Stage 2", "items": ["Medical college admission", "Core MBBS subjects", "Clinical observation"]},
        {"title": "Stage 3", "items": ["Hospital exposure", "Specialization awareness", "Patient care skills"]},
        {"title": "Stage 4", "items": ["Internship", "PG preparation", "Career specialization planning"]},
    ],
}

SALARY_MAP = {
    "AI Engineer": {"starting": "₹6–12 LPA", "mid": "₹15–30 LPA", "demand": "Very High"},
    "Software Engineer": {"starting": "₹4–10 LPA", "mid": "₹12–25 LPA", "demand": "High"},
    "Data Analyst": {"starting": "₹4–8 LPA", "mid": "₹10–18 LPA", "demand": "High"},
    "Doctor": {"starting": "₹6–12 LPA", "mid": "₹15–40 LPA", "demand": "High"},
    "UI/UX Designer": {"starting": "₹4–8 LPA", "mid": "₹10–20 LPA", "demand": "High"},
    "Cyber Security Analyst": {"starting": "₹5–10 LPA", "mid": "₹12–24 LPA", "demand": "Very High"},
    "Business Analyst": {"starting": "₹5–9 LPA", "mid": "₹12–22 LPA", "demand": "High"},
    "Digital Marketer": {"starting": "₹3–7 LPA", "mid": "₹8–18 LPA", "demand": "High"},
    "Teacher": {"starting": "₹2.5–5 LPA", "mid": "₹5–10 LPA", "demand": "Stable"},
    "Lawyer": {"starting": "₹3–8 LPA", "mid": "₹10–25 LPA", "demand": "Stable"},
    "Mechanical Engineer": {"starting": "₹3–7 LPA", "mid": "₹8–16 LPA", "demand": "Moderate"},
    "Civil Engineer": {"starting": "₹3–6 LPA", "mid": "₹8–15 LPA", "demand": "Moderate"},
    "Accountant": {"starting": "₹3–6 LPA", "mid": "₹7–14 LPA", "demand": "Stable"},
    "Journalist": {"starting": "₹2.5–6 LPA", "mid": "₹6–14 LPA", "demand": "Moderate"},
    "Biotech Researcher": {"starting": "₹4–8 LPA", "mid": "₹10–20 LPA", "demand": "Growing"},
}

COLLEGE_MAP = {
    "AI Engineer": ["IIT Madras", "VIT Vellore", "SRM Chennai", "Amrita Vishwa Vidyapeetham"],
    "Software Engineer": ["IIT Bombay", "NIT Trichy", "VIT Vellore", "PSG Tech"],
    "Data Analyst": ["Christ University", "Loyola College", "VIT Vellore", "SRM Chennai"],
    "Doctor": ["CMC Vellore", "MMC Chennai", "JIPMER", "Stanley Medical College"],
    "UI/UX Designer": ["NID", "MIT Institute of Design", "Srishti", "UID"],
    "Cyber Security Analyst": ["VIT Vellore", "SRM Chennai", "Amrita", "LPU"],
    "Business Analyst": ["Loyola College", "Christ University", "SRM", "Hindustan Institute"],
}

COUNSELOR_TIPS = {
    "AI Engineer": [
        "Start with Python and math confidence.",
        "Build 2 or 3 real AI mini-projects.",
        "Do not wait for the perfect course to begin learning.",
    ],
    "Software Engineer": [
        "Practice coding every week.",
        "Build projects early, not only theory.",
        "Strong communication improves placements.",
    ],
    "Data Analyst": [
        "Learn Excel and SQL early.",
        "Make visual dashboards for your portfolio.",
        "Statistics matters more than most students expect.",
    ],
    "Business Analyst": [
        "Improve communication and structured thinking.",
        "Learn Excel and business fundamentals first.",
        "Case studies and presentations matter a lot in this path.",
    ],
}

def encode_answers(answers):
    encoded = []
    for key in QUESTION_KEYS:
        value = answers.get(key)
        if value not in OPTION_MAP[key]:
            raise ValueError(f"Invalid option for '{key}': {value}")
        encoded.append(OPTION_MAP[key][value])
    return encoded

def format_list(items):
    if not items:
        return "No specific items available right now."
    return ", ".join(items)

def detect_topic(question: str):
    q = question.lower()

    if any(word in q for word in ["salary", "package", "pay", "income", "money"]):
        return "salary"
    if any(word in q for word in ["course", "degree", "study", "college major"]):
        return "course"
    if any(word in q for word in ["skill", "learn", "improve", "focus", "study first"]):
        return "skills"
    if any(word in q for word in ["roadmap", "plan", "step", "start", "after 12th"]):
        return "roadmap"
    if any(word in q for word in ["college", "university", "campus"]):
        return "college"
    if any(word in q for word in ["hard", "difficult", "easy", "can i do", "possible"]):
        return "difficulty"
    if any(word in q for word in ["switch", "change", "later", "move"]):
        return "switch"
    if any(word in q for word in ["job", "future", "demand", "scope"]):
        return "scope"
    return "general"

def build_counselor_answer(career, question):
    courses = COURSE_MAP.get(career, [])
    skill_gap = SKILL_GAP_MAP.get(career, [])
    roadmap = ROADMAP_MAP.get(career, [])
    salary = SALARY_MAP.get(career, {})
    colleges = COLLEGE_MAP.get(career, [])
    tips = COUNSELOR_TIPS.get(career, [
        "Focus on fundamentals.",
        "Stay consistent with learning.",
        "Build projects and confidence step by step.",
    ])

    topic = detect_topic(question)

    if topic == "salary":
        return (
            f"For {career}, salary growth can be very good if you build the right skills early. "
            f"Typical starting range is {salary.get('starting', 'N/A')}, and long-term growth can reach {salary.get('mid', 'N/A')}. "
            f"My advice is to focus less on only salary at the beginning and more on becoming strong in the core skills: {format_list(skill_gap[:4])}. "
            f"That is what improves salary faster."
        )

    if topic == "course":
        return (
            f"If you are aiming for {career}, the most suitable courses are {format_list(courses[:4])}. "
            f"Choose the course based on your current stream, budget, and comfort level. "
            f"If you want the safest path, pick a course that gives broad fundamentals and also allows specialization later. "
            f"While studying, start building practical skills in parallel instead of depending only on college subjects."
        )

    if topic == "skills":
        return (
            f"For {career}, the most important skills to focus on first are {format_list(skill_gap[:4])}. "
            f"A simple way to start is: first strengthen the basics, then do one mini project, then move to advanced tools. "
            f"My honest advice is not to learn everything at once. Focus on one skill at a time and build visible progress."
        )

    if topic == "roadmap":
        if roadmap:
            first_stage = roadmap[0]
            first_items = format_list(first_stage.get("items", []))
            return (
                f"For {career}, start with {first_stage.get('title', 'the first phase')}. "
                f"In that phase, focus on {first_items}. "
                f"Do not worry about mastering the full career immediately. "
                f"The correct approach is to build step by step and complete each stage with consistency."
            )
        return (
            f"For {career}, start with the basics first, then move into projects, internships, and placements. "
            f"Even if a full roadmap is not available, the right order is always fundamentals → practice → projects → real exposure."
        )

    if topic == "college":
        return (
            f"For {career}, some good colleges to explore are {format_list(colleges[:4])}. "
            f"But do not choose a college only by name. Check fees, placement support, location, faculty, and whether the course structure actually fits your goal. "
            f"A good student in a decent college with strong skills can still do very well."
        )

    if topic == "difficulty":
        return (
            f"{career} is achievable, but like any strong career path, it becomes easier when you break it into small stages. "
            f"The career may feel difficult if you expect instant results. "
            f"My advice is to start with fundamentals, accept that progress takes time, and stay consistent. "
            f"Based on this path, you should especially focus on {format_list(skill_gap[:3])} first."
        )

    if topic == "switch":
        return (
            f"Yes, switching later is possible in many cases. For {career}, what matters most is whether you can build the needed skills and portfolio over time. "
            f"If your current course is not perfect, do not panic. Use side learning, internships, certifications, and projects to move toward the career gradually."
        )

    if topic == "scope":
        return (
            f"The future scope for {career} looks {salary.get('demand', 'promising')}. "
            f"Still, scope alone should not decide your choice. "
            f"The best result comes when your interest, strengths, and long-term effort match the field. "
            f"If you stay consistent and build the right skills, this path can be a strong option."
        )

    return (
        f"My advice for {career} is this: start with the right foundation, choose a practical course, and build real skills early. "
        f"Good starting courses are {format_list(courses[:3])}. "
        f"The key skills to focus on are {format_list(skill_gap[:4])}. "
        f"Also remember these tips: {format_list(tips[:3])}. "
        f"If you want, ask me a more specific question about salary, courses, difficulty, colleges, skills, or roadmap."
    )

@app.route("/")
def home():
    return "AI Career Guidance API Running"

@app.route("/questions", methods=["GET"])
def questions():
    payload = []
    for key in QUESTION_KEYS:
        payload.append(
            {
                "key": key,
                "question": QUESTION_TEXT[key],
                "options": [
                    {"label": option.replace("_", " ").title(), "value": option}
                    for option in OPTION_MAP[key].keys()
                ],
            }
        )
    return jsonify({"success": True, "questions": payload})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        answers = data.get("answers", {})

        for key in QUESTION_KEYS:
            if key not in answers:
                return jsonify({"success": False, "message": f"Missing answer for '{key}'"}), 400

        features = np.array([encode_answers(answers)])
        probabilities = model.predict_proba(features)[0]
        classes = model.classes_

        ranked = []
        for career, prob in zip(classes, probabilities):
            ranked.append(
                {
                    "career": career,
                    "confidence": round(float(prob) * 100, 2),
                    "description": CAREER_INFO.get(career, "Recommended based on your answers."),
                    "courses": COURSE_MAP.get(career, []),
                    "skill_gap": SKILL_GAP_MAP.get(career, []),
                    "roadmap": ROADMAP_MAP.get(career, []),
                    "salary": SALARY_MAP.get(career, {"starting": "N/A", "mid": "N/A", "demand": "N/A"}),
                    "colleges": COLLEGE_MAP.get(career, []),
                    "counselor_tips": COUNSELOR_TIPS.get(career, [
                        "Explore this path through projects and research.",
                        "Compare courses carefully before choosing.",
                        "Build foundational skills consistently."
                    ]),
                }
            )

        ranked.sort(key=lambda x: x["confidence"], reverse=True)
        top_5 = ranked[:5]
        best = top_5[0]

        return jsonify(
            {
                "success": True,
                "answers": answers,
                "suggested_courses": best["courses"],
                "skill_gap": best["skill_gap"],
                "roadmap": best["roadmap"],
                "salary": best["salary"],
                "colleges": best["colleges"],
                "counselor_tips": best["counselor_tips"],
                "best_match": best,
                "recommendations": top_5,
            }
        )
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/counselor", methods=["POST"])
def counselor():
    try:
        data = request.get_json()

        career = data.get("career", "Recommended Career")
        question = data.get("question", "").strip()

        if not question:
            return jsonify({
                "success": False,
                "message": "Question is required."
            }), 400

        answer = build_counselor_answer(career, question)

        return jsonify({
            "success": True,
            "answer": answer
        })
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port, debug=False)