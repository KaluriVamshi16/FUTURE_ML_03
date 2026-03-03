import spacy

# Load model once (VERY important for speed)
nlp = spacy.load("en_core_web_sm")

# Strong skill dictionary
SKILLS = {
    "python","java","c++","sql","machine learning","deep learning",
    "nlp","data analysis","pandas","numpy","tensorflow","pytorch",
    "excel","tableau","power bi","aws","azure","docker","kubernetes",
    "git","github","html","css","javascript","react","node",
    "flask","django","statistics","mysql","mongodb"
}

def extract_skills(text):

    if not isinstance(text, str):
        return []

    text = text.lower()
    doc = nlp(text)

    found_skills = set()

    # check single-word skills
    for token in doc:
        if token.text in SKILLS:
            found_skills.add(token.text)

    # check multi-word skills
    for skill in SKILLS:
        if " " in skill and skill in text:
            found_skills.add(skill)

    return list(found_skills)
