#!/usr/bin/env python3
"""Configuration, social actor lexicons, and Hallidayan SFL process mappings for CADS."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# 1. Lemmatization overrides for known spaCy en_core_web_sm edge cases
# ---------------------------------------------------------------------------
VERB_LEMMA_FIXES: dict[str, str] = {
    "fined": "fine",
    "fining": "fine",
    "fines": "fine",
    "feed": "feed",
    "sued": "sue",
    "suing": "sue",
    "sues": "sue",
    "banned": "ban",
    "banning": "ban",
    "bans": "ban",
    "curbed": "curb",
    "curbing": "curb",
    "curbs": "curb",
    "halted": "halt",
    "halting": "halt",
}

# ---------------------------------------------------------------------------
# 2. Focal Social Actor Groups (head-lemma + modifier disambiguation)
# ---------------------------------------------------------------------------
# Explicit non-EU state/institutional modifiers to prevent e.g. "US lawmakers"
# or "Chinese regulators" from being misclassified into EU_Regulators.
NON_EU_MODIFIERS: set[str] = {
    "us", "u.s.", "american", "america", "united states", "federal",
    "congress", "congressional", "senate", "white", "biden", "trump",
    "california", "state-level", "uk", "u.k.", "british", "britain",
    "china", "chinese", "beijing", "russia", "russian", "india", "indian",
    "brazil", "brazilian", "japan", "japanese", "australian", "australia",
    "canadian", "canada", "ftc", "sec",
}

EU_MODIFIERS: set[str] = {
    "eu", "e.u.", "european", "brussels", "member", "bloc",
}

# Always-EU nominal heads (unless functioning as a modifier of another noun)
EU_CORE_HEADS: set[str] = {
    "eu", "e.u.", "brussels", "europe", "mep", "eurocrat",
}

# Institutional heads that refer to EU authorities unless modified by NON_EU_MODIFIERS
EU_INSTITUTIONAL_HEADS: set[str] = {
    "commission",
    "parliament",
    "council",
    "regulator",
    "lawmaker",
    "legislator",
    "policymaker",
    "watchdog",
    "authority",
    "official",
    "minister",
    "commissioner",
    "presidency",
    "bloc",
}

# Tech industry & corporate heads
TECH_GENERIC_HEADS: set[str] = {
    "company",
    "firm",
    "corporation",
    "business",
    "enterprise",
    "startup",
    "start-up",
    "developer",
    "provider",
    "deployer",
    "vendor",
    "platform",
    "industry",
    "tech",       # disambiguated below (e.g. "Big Tech")
    "giant",      # disambiguated below (e.g. "tech giants")
    "maker",      # disambiguated below (e.g. "AI makers", "chipmakers")
}

TECH_NAMED_ENTITIES: set[str] = {
    "openai",
    "google",
    "alphabet",
    "meta",
    "facebook",
    "microsoft",
    "apple",
    "amazon",
    "nvidia",
    "anthropic",
    "mistral",
    "deepmind",
    "ibm",
    "tiktok",
    "bytedance",
    "cohere",
    "huggingface",
}

# Citizens, users, workers & civil society heads
CITIZEN_PUBLIC_HEADS: set[str] = {
    "citizen",
    "european",   # when nominal head ("Europeans")
    "user",
    "consumer",
    "customer",
    "worker",
    "employee",
    "person",
    "people",
    "public",
    "individual",
    "society",
    "human",
    "voter",
    "resident",
    "child",
    "minor",
    "patient",
    "student",
    "creator",
    "artist",
    "author",
    "journalist",
    "citizenry",
}

CIVIL_SOCIETY_MODIFIERS: set[str] = {
    "civil", "rights", "privacy", "consumer", "digital", "human", "advocacy", "ngo",
}

ACTOR_LABELS: dict[str, str] = {
    "EU_Regulators": "EU Regulators & Institutions",
    "Tech_Firms": "Tech Industry & Firms",
    "Citizens_Public": "Citizens, Users & Public",
}

# ---------------------------------------------------------------------------
# 3. Hallidayan SFL Process Type Lexicon
# ---------------------------------------------------------------------------
VERBAL_VERBS: set[str] = {
    "say", "tell", "warn", "argue", "claim", "state", "announce", "declare",
    "urge", "call", "ask", "demand", "stress", "emphasize", "emphasise",
    "note", "add", "explain", "describe", "point", "suggest", "propose",
    "criticize", "criticise", "slam", "praise", "welcome", "accuse", "blame",
    "allege", "deny", "confirm", "report", "write", "speak", "talk", "discuss",
    "debate", "negotiate", "lobby", "petition", "complain", "respond", "reply",
    "answer", "comment", "question", "promise", "pledge", "vow", "threaten",
    "advise", "recommend", "insist", "express", "voice", "cite", "highlight",
    "outline", "detail", "disclose", "inform", "notify", "publish", "mention",
}

MENTAL_VERBS: set[str] = {
    "think", "know", "believe", "see", "view", "consider", "expect", "want",
    "fear", "worry", "hope", "feel", "trust", "understand", "realize", "realise",
    "recognize", "recognise", "perceive", "find", "discover", "learn", "notice",
    "watch", "hear", "prefer", "like", "love", "hate", "doubt", "suspect",
    "wonder", "imagine", "intend", "plan", "aim", "seek", "decide", "choose",
    "agree", "disagree", "accept", "reject", "assess", "evaluate", "judge",
    "care", "suffer", "experience", "enjoy",
}

RELATIONAL_VERBS: set[str] = {
    "be", "have", "become", "remain", "seem", "appear", "look", "sound",
    "include", "contain", "comprise", "consist", "represent", "constitute",
    "mean", "involve", "entail", "reflect", "show", "demonstrate", "indicate",
    "reveal", "prove", "lack", "own", "possess", "hold", "belong", "depend",
    "rely", "differ", "vary", "match", "equal", "resemble", "stand", "exist",
    "need", "face", "carry", "bear", "pose", "mark", "serve", "act",
}

# Subtypes within Material Processes to capture regulatory vs. productive vs. protective semantics
MATERIAL_REGULATORY: set[str] = {
    "regulate", "ban", "prohibit", "outlaw", "restrict", "limit", "curb",
    "fine", "penalize", "penalise", "sanction", "punish", "enforce", "impose",
    "investigate", "probe", "audit", "monitor", "oversee", "supervise", "police",
    "scrutinize", "scrutinise", "sue", "prosecute", "charge", "block", "halt",
    "stop", "suspend", "delay", "postpone", "approve", "pass", "adopt", "enact",
    "draft", "amend", "revise", "water", "ease", "relax", "simplify", "tighten",
    "strengthen", "implement", "apply", "comply", "violate", "breach", "break",
    "follow", "obey", "evade", "bypass", "exempt", "govern", "control", "rule",
    "mandate", "require", "oblige", "force", "compel", "allow", "permit", "let",
}

MATERIAL_TECH_PRODUCTIVE: set[str] = {
    "build", "develop", "train", "launch", "deploy", "release", "roll",
    "create", "make", "produce", "generate", "design", "engineer", "test",
    "use", "utilize", "utilise", "adopt", "integrate", "implement", "run",
    "operate", "offer", "provide", "supply", "sell", "market", "distribute",
    "invest", "fund", "spend", "hire", "acquire", "buy", "scale", "innovate",
    "compete", "lead", "dominate", "pull", "withhold", "withdraw", "leave",
}

MATERIAL_PROTECTIVE_HARM: set[str] = {
    "protect", "safeguard", "shield", "defend", "preserve", "uphold", "respect",
    "help", "support", "assist", "empower", "enable", "benefit", "serve",
    "educate", "train",
    "harm", "hurt", "damage", "threaten", "endanger", "exploit", "manipulate",
    "deceive", "discriminate", "surveil", "track", "target", "affect", "impact",
    "expose", "replace", "displace",
}

# Outlet / geographical boilerplate lemmas to flag in pure discourse keyness tables
BOILERPLATE_STOP_LEMMAS: set[str] = {
    "forbes", "techcrunch", "techradar", "reuters", "afp", "ansa", "rte", "rté",
    "cyprus", "irish", "ireland", "dublin", "malta", "maltese", "estonia",
    "spanish", "spain", "catalonia", "italian", "italy", "german", "germany",
    "french", "france", "newsletter", "subscribe", "cookie", "podcast", "getty",
    "image", "photo", "read", "click", "share", "copyright", "editor",
    "cent", "per",
}

# Transatlantic UK -> US spelling unification so British/Irish vs. US orthography
# does not create spurious keyness or split verb collocates.
UK_TO_US_LEMMA_MAP: dict[str, str] = {
    "organisation": "organization",
    "organise": "organize",
    "recognise": "recognize",
    "emphasise": "emphasize",
    "criticise": "criticize",
    "analyse": "analyze",
    "penalise": "penalize",
    "scrutinise": "scrutinize",
    "prioritise": "prioritize",
    "personalise": "personalize",
    "realise": "realize",
    "minimise": "minimize",
    "maximise": "maximize",
    "categorise": "categorize",
    "harmonise": "harmonize",
    "standardise": "standardize",
    "authorise": "authorize",
    "characterise": "characterize",
    "utilise": "utilize",
    "modernise": "modernize",
    "monetise": "monetize",
    "digitalise": "digitalize",
    "digitise": "digitize",
    "commercialise": "commercialize",
    "criminalise": "criminalize",
    "legalise": "legalize",
    "centralise": "centralize",
    "decentralise": "decentralize",
    "summarising": "summarize",
    "summarise": "summarize",
    "apologise": "apologize",
    "specialise": "specialize",
    "centre": "center",
    "programme": "program",
    "defence": "defense",
    "offence": "offense",
    "licence": "license",
    "practise": "practice",
    "labour": "labor",
    "behaviour": "behavior",
    "favour": "favor",
    "colour": "color",
    "honour": "honor",
    "neighbour": "neighbor",
    "rumour": "rumor",
    "endeavour": "endeavor",
    "traveller": "traveler",
    "modelling": "modeling",
    "labelling": "labeling",
    "signalling": "signaling",
    "fuelling": "fueling",
    "sceptic": "skeptic",
    "sceptical": "skeptical",
    "scepticism": "skepticism",
    "grey": "gray",
}

# Regex matching residual web-chrome / newsletter / cookie / disclaimer paragraphs
BOILERPLATE_PARA_RE = (
    r"(?:sign up (?:to|for) (?:the |our )?.*?(?:newsletter|news|alerts)|"
    r"subscribe to our .*?(?:newsletter|alerts)|"
    r"we need your consent to load this rte-player|"
    r"forbes (?:technology|business|agency|finance|communications|coaches) council is an? |"
    r"do i qualify\?$|"
    r"confirm your public display name before commenting|"
    r"prompted to enter your display name|"
    r"produced as part of techradar\s*pro|"
    r"views expressed here are those of the author|"
    r"opinions expressed in fortune\.com commentary|"
    r"all rights reserved|"
    r"does not provide investment advice|"
    r"click here to get the .*? app|"
    r"follow .*? on google news|"
    r"delivered straight to your inbox|"
    r"by (?:signing up|subscribing), you (?:will create|agree to)|"
    r"to embed this post, copy the code|"
    r"authors, interviewed people, publishers or programme broadcasters are solely responsible)"
)


def unify_spelling(lemma: str) -> str:
    """Normalize common British English lemmas to canonical American spelling."""
    return UK_TO_US_LEMMA_MAP.get(lemma, lemma)


def classify_process(verb_lemma: str) -> tuple[str, str]:
    """Return (Hallidayan_Process_Type, Material_Subtype) for a verb lemma."""
    v = verb_lemma.lower()
    if v in VERBAL_VERBS:
        return "Verbal", "Verbal"
    if v in MENTAL_VERBS:
        return "Mental", "Mental"
    if v in RELATIONAL_VERBS:
        return "Relational", "Relational"
    # Material process + semantic subtype
    if v in MATERIAL_REGULATORY:
        return "Material", "Regulatory & Deontic"
    if v in MATERIAL_TECH_PRODUCTIVE:
        return "Material", "Productive & Commercial"
    if v in MATERIAL_PROTECTIVE_HARM:
        return "Material", "Protection & Impact"
    return "Material", "General Material"
