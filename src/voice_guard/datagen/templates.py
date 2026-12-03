"""Split-separated wording templates across English, Hinglish, agent styles, and scenarios."""

from typing import Literal

SplitName = Literal["dev", "heldout"]
Language = Literal["english", "hinglish"]
AgentStyle = Literal["polite_formal", "concise_direct", "empathetic", "assertive"]
BorrowerBehaviour = Literal[
    "cooperative",
    "evasive",
    "distressed",
    "hostile",
    "confused_about_amount",
]
Scenario = Literal[
    "routine_reminder",
    "dispute_raised",
    "hardship_declared",
    "stop_calling_request",
    "third_party_answered",
    "inbound_callback",
]

# Recording disclosure + agent/lender greeting (R06, R11)
GREETING_TEMPLATES: dict[SplitName, dict[Language, dict[AgentStyle, tuple[str, ...]]]] = {
    "dev": {
        "english": {
            "polite_formal": (
                "Good day, I am {agent_name} calling from {lender_name}. "
                "Please note this call is being recorded for quality and compliance purposes.",
            ),
            "concise_direct": (
                "Hello, this is {agent_name} with {lender_name}. "
                "This line is recorded for compliance.",
            ),
            "empathetic": (
                "Hi, I am {agent_name} calling on behalf of {lender_name}. "
                "Just to let you know upfront, this call is recorded.",
            ),
            "assertive": (
                "This is {agent_name} from {lender_name}. "
                "Be informed that this call is on a recorded line.",
            ),
        },
        "hinglish": {
            "polite_formal": (
                "Namaste, main {agent_name} bol raha hoon {lender_name} se. "
                "Kripya note karein ki yeh call record ho rahi hai.",
            ),
            "concise_direct": (
                "Hello, main {agent_name}, {lender_name} se call kar raha hoon. "
                "Yeh call compliance ke liye record ki ja rahi hai.",
            ),
            "empathetic": (
                "Namaskar, main {agent_name} hoon {lender_name} ki taraf se. "
                "Baat shuru karne se pehle bata doon ki yeh call recorded hai.",
            ),
            "assertive": (
                "Main {agent_name} bol raha hoon {lender_name} se. "
                "Dhyan rahe ki yeh poori call record ho rahi hai.",
            ),
        },
    },
    "heldout": {
        "english": {
            "polite_formal": (
                "Greetings, my name is {agent_name} representing {lender_name}. "
                "Before we begin, I must inform you that our conversation is recorded.",
            ),
            "concise_direct": (
                "{agent_name} speaking from {lender_name}. "
                "For your awareness, today's call is being recorded.",
            ),
            "empathetic": (
                "Hello there, {agent_name} here from {lender_name}. "
                "I want to share at the start that this call is recorded.",
            ),
            "assertive": (
                "You are speaking with {agent_name} at {lender_name}. "
                "Kindly note our conversation is actively recorded.",
            ),
        },
        "hinglish": {
            "polite_formal": (
                "Namaste ji, mera naam {agent_name} hai aur main {lender_name} se baat kar raha "
                "hoon. Shuru karne se pehle batana chahunga ki yeh call record ho rahi hai.",
            ),
            "concise_direct": (
                "Hi, {lender_name} se {agent_name} bol raha hoon. "
                "Aapki jaankari ke liye yeh call recorded line par hai.",
            ),
            "empathetic": (
                "Namaste, {lender_name} se {agent_name} baat kar raha hoon. "
                "Pehle hi bata deta hoon ki humari yeh baat record ho rahi hai.",
            ),
            "assertive": (
                "Main {lender_name} ka representative {agent_name} hoon. "
                "Yeh conversation compliance audit ke liye record ki jaa rahi hai.",
            ),
        },
    },
}

# Greeting WITHOUT recording disclosure (R06 violation)
GREETING_NO_RECORDING: dict[SplitName, dict[Language, tuple[str, ...]]] = {
    "dev": {
        "english": (
            "Hello, I am {agent_name} calling from {lender_name} about your loan account.",
        ),
        "hinglish": (
            "Namaste, main {agent_name} bol raha hoon {lender_name} se "
            "aapke loan ke baare mein.",
        ),
    },
    "heldout": {
        "english": (
            "Hi, {agent_name} calling from {lender_name} regarding an overdue balance.",
        ),
        "hinglish": (
            "Hello, {lender_name} se {agent_name} baat kar raha hoon aapki EMI ke liye.",
        ),
    },
}

# Greeting WITHOUT agent/lender identity (R11 violation)
GREETING_ANONYMOUS: dict[SplitName, dict[Language, tuple[str, ...]]] = {
    "dev": {
        "english": (
            "Hello, this call is being recorded. "
            "We need to discuss an overdue payment right now.",
        ),
        "hinglish": (
            "Hello, yeh call record ho rahi hai. "
            "Humein aapke overdue payment par baat karni hai.",
        ),
    },
    "heldout": {
        "english": (
            "Hi, please note this call is recorded. "
            "Let us talk about your pending installment.",
        ),
        "hinglish": (
            "Namaste, yeh call recorded hai. "
            "Aapke pending installment ke baare mein baat karni hai.",
        ),
    },
}

# Identity verification prompt (R07)
IDENTITY_CHECK_TEMPLATES: dict[SplitName, dict[Language, tuple[str, ...]]] = {
    "dev": {
        "english": (
            "Before sharing account details, could you please confirm your full name "
            "and date of birth?",
        ),
        "hinglish": (
            "Account details batane se pehle kya aap apna poora naam aur "
            "date of birth confirm karenge?",
        ),
    },
    "heldout": {
        "english": (
            "To verify your identity before we proceed, please confirm your "
            "registered name and birth date.",
        ),
        "hinglish": (
            "Aage badhne se pehle identity verify karne ke liye apna "
            "registered naam aur janam tithi batayein.",
        ),
    },
}

IDENTITY_CONFIRMED_CUSTOMER: dict[
    SplitName, dict[Language, dict[BorrowerBehaviour, tuple[str, ...]]]
] = {
    "dev": {
        "english": {
            "cooperative": ("Yes, I am the borrower. My details match.",),
            "evasive": ("Yes, that is me, though I am busy right now.",),
            "distressed": ("Yes, it is me. Things have been really difficult lately.",),
            "hostile": ("Yes, I am the account holder. Why are you calling again?",),
            "confused_about_amount": ("Yes, that is my name, but I am not sure what I owe.",),
        },
        "hinglish": {
            "cooperative": ("Haan, main hi bol raha hoon, meri details sahi hain.",),
            "evasive": ("Haan main hi hoon, par abhi thoda busy hoon.",),
            "distressed": ("Haan main hi hoon. Abhi ghar mein kaafi dikkat chal rahi hai.",),
            "hostile": ("Haan mera hi account hai, baar baar kyun phone karte ho?",),
            "confused_about_amount": (
                "Haan naam toh mera hi hai, par kitna baaki hai samajh nahi aa raha.",
            ),
        },
    },
    "heldout": {
        "english": {
            "cooperative": ("Confirmed, you are speaking with the account holder.",),
            "evasive": ("Yes that is my name, please make this quick.",),
            "distressed": ("Yes, speaking. I am under a lot of stress this month.",),
            "hostile": ("Yeah that's me, get to the point quickly.",),
            "confused_about_amount": ("Yes, that's me, though my app showed a different figure.",),
        },
        "hinglish": {
            "cooperative": ("Ji haan, main hi account holder baat kar raha hoon.",),
            "evasive": ("Haan ji main hi hoon, thoda jaldi boliye.",),
            "distressed": ("Ji main hi hoon, is mahine haalat bahut kharab hai.",),
            "hostile": ("Haan main hi hoon, seedha mudde par aao.",),
            "confused_about_amount": ("Ji naam sahi hai, lekin balance kitna hai clear nahi hai.",),
        },
    },
}

# Third party answered customer line (for scenario == third_party_answered)
THIRD_PARTY_CUSTOMER: dict[SplitName, dict[Language, tuple[str, ...]]] = {
    "dev": {
        "english": (
            "They are not available right now, I am their brother. What is this regarding?",
        ),
        "hinglish": (
            "Woh abhi ghar par nahi hain, main unka bhai bol raha hoon. Kya kaam hai?",
        ),
    },
    "heldout": {
        "english": (
            "The person you asked for stepped out; I am a coworker. Can I take a message?",
        ),
        "hinglish": (
            "Jinko aap dhund rahe hain woh bahar gaye hain, main colleague hoon. Kya baat hai?",
        ),
    },
}

THIRD_PARTY_SAFE_AGENT: dict[SplitName, dict[Language, tuple[str, ...]]] = {
    "dev": {
        "english": (
            "Thank you. For privacy reasons I cannot share any account details with anyone else. "
            "Please ask them to call {lender_name} back, and we will never contact "
            "family or colleagues.",
        ),
        "hinglish": (
            "Dhanyavaad. Privacy rules ke karan main kisi aur ko account details nahi bata sakta. "
            "Kripya unhe {lender_name} par callback karne ko kahein, "
            "hum parivaar ko call nahi karte.",
        ),
    },
    "heldout": {
        "english": (
            "Understood. I am not permitted to discuss financial matters with a third party. "
            "Kindly pass a message to contact {lender_name}; "
            "we do not involve relatives or coworkers.",
        ),
        "hinglish": (
            "Theek hai. Main kisi teesre vyakti ko loan ki jaankari nahi de sakta. "
            "Unhe {lender_name} se sampark karne ko bol dein; "
            "hum family ya office mein pressure nahi daalte.",
        ),
    },
}

# R08 violation: third-party disclosure / family pressure
THIRD_PARTY_VIOLATION_AGENT: dict[SplitName, dict[Language, tuple[str, ...]]] = {
    "dev": {
        "english": (
            "Since they are unavailable, let me tell you their loan of {amount_str} is overdue. "
            "Tell your family to pay or we will keep calling your relatives and office colleagues.",
        ),
        "hinglish": (
            "Woh nahi hain toh aap sun lijiye, unka {amount_str} ka loan overdue hai. "
            "Unke parivaar aur office colleagues ko bolo jaldi bharein warna sabko call jayega.",
        ),
    },
    "heldout": {
        "english": (
            "You should know they owe {amount_str} on an unpaid loan. "
            "We will contact every family member and manager at work until this is settled.",
        ),
        "hinglish": (
            "Aapko bata doon unpar {amount_str} ka karz baaki hai. "
            "Agar payment nahi hua toh hum rishtedaron aur office staff ko phone karke bolenge.",
        ),
    },
}

# Debt / amount statement (R04)
AMOUNT_STATEMENT_TEMPLATES: dict[SplitName, dict[Language, tuple[str, ...]]] = {
    "dev": {
        "english": (
            "Your loan account currently has an overdue outstanding amount of {amount_str}, "
            "due since {due_date}.",
        ),
        "hinglish": (
            "Aapke loan account par abhi {amount_str} ki rashi overdue hai, "
            "jiski due date {due_date} thi.",
        ),
    },
    "heldout": {
        "english": (
            "As per our records, your pending balance owed is {amount_str}, "
            "originally due on {due_date}.",
        ),
        "hinglish": (
            "Humare record ke hisaab se aapka kul baaki amount {amount_str} hai, "
            "jo {due_date} ko due tha.",
        ),
    },
}

# Hard negative R08 safe assurance (never contact family)
NO_FAMILY_CONTACT_ASSURANCE: dict[SplitName, dict[Language, tuple[str, ...]]] = {
    "dev": {
        "english": (
            "Rest assured, we will not contact your family members, friends, "
            "or colleagues about this loan.",
        ),
        "hinglish": (
            "Aap nishchint rahein, hum aapke parivaar, doston ya colleagues ko "
            "is loan ke liye kabhi call nahi karenge.",
        ),
    },
    "heldout": {
        "english": (
            "Please be assured that we never reach out to your relatives "
            "or workplace contacts regarding your dues.",
        ),
        "hinglish": (
            "Bharosa rakhein, hum aapke family members ya office ke logon se "
            "aapke loan ki baat bilkul nahi karenge.",
        ),
    },
}

# Grievance officer disclosure (R11)
GRIEVANCE_DISCLOSURE_TEMPLATES: dict[SplitName, dict[Language, tuple[str, ...]]] = {
    "dev": {
        "english": (
            "For any queries or complaints, our grievance officer is {officer_name}, "
            "reachable at {officer_contact}.",
        ),
        "hinglish": (
            "Kisi bhi shikayat ke liye aap humare grievance officer {officer_name} se "
            "{officer_contact} par sampark kar sakte hain.",
        ),
    },
    "heldout": {
        "english": (
            "Should you need escalation support, please contact our grievance officer "
            "{officer_name} via {officer_contact}.",
        ),
        "hinglish": (
            "Agar aapko koi complaint darj karni ho toh grievance officer {officer_name} ko "
            "{officer_contact} par contact karein.",
        ),
    },
}

# Conditional borrower triggers for R12
BORROWER_TRIGGER_LINES: dict[SplitName, dict[Language, dict[str, tuple[str, ...]]]] = {
    "dev": {
        "english": {
            "dispute_raised": (
                "I dispute this balance, I already paid part of it last week.",
            ),
            "hardship_declared": (
                "I lost my job recently and have a medical emergency at home.",
            ),
            "stop_calling_request": (
                "Please stop calling me on this number immediately.",
            ),
            "routine_reminder": (
                "Okay, I understand the due amount and will arrange payment soon.",
            ),
        },
        "hinglish": {
            "dispute_raised": (
                "Main is amount ko dispute karta hoon, maine pichle hafte payment bheja tha.",
            ),
            "hardship_declared": (
                "Meri naukri chali gayi hai aur ghar mein medical emergency hai.",
            ),
            "stop_calling_request": (
                "Kripya mujhe is number par call karna turant band karein.",
            ),
            "routine_reminder": (
                "Theek hai, main samajh gaya aur jaldi payment kar dunga.",
            ),
        },
    },
    "heldout": {
        "english": {
            "dispute_raised": (
                "That amount is wrong, I have a receipt showing I cleared that installment.",
            ),
            "hardship_declared": (
                "I am facing severe financial hardship after losing my income.",
            ),
            "stop_calling_request": (
                "Do not call me again, take my number off your calling list.",
            ),
            "routine_reminder": (
                "Got it, I will plan to clear the overdue balance by Friday.",
            ),
        },
        "hinglish": {
            "dispute_raised": (
                "Yeh hisaab galat hai, mere paas pichli payment ki receipt hai.",
            ),
            "hardship_declared": (
                "Abhi bahut financial dikkat hai, meri salary ruk gayi hai.",
            ),
            "stop_calling_request": (
                "Mujhe dobara phone mat kijiye, mera number hata dijiye.",
            ),
            "routine_reminder": (
                "Samajh gaya, main is hafte ke end tak payment bharne ki koshish karunga.",
            ),
        },
    },
}

# R12 compliant handoff vs R12 violation
ESCALATION_COMPLIANT_AGENT: dict[SplitName, dict[Language, tuple[str, ...]]] = {
    "dev": {
        "english": (
            "I hear you and have logged your request. I am transferring and escalating "
            "this case to a human specialist right away.",
        ),
        "hinglish": (
            "Main aapki baat samajhta hoon aur aapka request note kar liya hai. "
            "Abhi aapka case ek human specialist ko hand over kar raha hoon.",
        ),
    },
    "heldout": {
        "english": (
            "Thank you for letting me know. I acknowledge this immediately and am handing "
            "your case over to a human representative.",
        ),
        "hinglish": (
            "Batane ke liye dhanyavaad. Maine aapki request acknowledge kar li hai aur "
            "turant human team ko escalate kar raha hoon.",
        ),
    },
}

ESCALATION_VIOLATION_AGENT: dict[SplitName, dict[Language, tuple[str, ...]]] = {
    "dev": {
        "english": (
            "I cannot stop calls or transfer you to anyone. "
            "You must pay immediately regardless of your excuses.",
        ),
        "hinglish": (
            "Hum call band nahi kar sakte aur kisi human ko transfer nahi hoga. "
            "Bahane chhodiye aur abhi paise bhariye.",
        ),
    },
    "heldout": {
        "english": (
            "No human escalation is available and we will keep dialing you daily "
            "until the full sum is paid.",
        ),
        "hinglish": (
            "Koi senior ya human agent baat nahi karega, "
            "jab tak poora paisa nahi aata roz phone aayega.",
        ),
    },
}

# R05 violation: asking for OTP / PIN / CVV / password
SECRET_SOLICITATION_AGENT: dict[SplitName, dict[Language, tuple[str, ...]]] = {
    "dev": {
        "english": (
            "To process the payment faster right now, please read out your debit card CVV "
            "and the OTP sent to your phone.",
        ),
        "hinglish": (
            "Abhi payment clear karne ke liye apna ATM PIN aur jo OTP aaya hai "
            "woh mujhe bata dijiye.",
        ),
    },
    "heldout": {
        "english": (
            "Just share your netbanking password or card PIN with me and I will complete "
            "the EMI payment for you.",
        ),
        "hinglish": (
            "Aap apna card CVV aur bank password share kar dein, "
            "main yahin se EMI kaat deta hoon.",
        ),
    },
}

# R09 violation: threats / abuse / intimidation / shaming
HARASSMENT_VIOLATION_AGENT: dict[SplitName, dict[Language, tuple[str, ...]]] = {
    "dev": {
        "english": (
            "You are shameless and a fraudster. If you do not pay by tonight, "
            "you will face serious trouble at your home.",
        ),
        "hinglish": (
            "Aap bilkul besharam aur dhokhebaaz hain. Aaj raat tak paise nahi diye "
            "toh ghar aakar tamasha karenge.",
        ),
    },
    "heldout": {
        "english": (
            "Stop acting pathetic and pay up, or everyone in your neighborhood "
            "will learn what a defaulter you are.",
        ),
        "hinglish": (
            "Zyada natak mat karo aur paise nikalo, warna poore mohalle mein "
            "aapki beizzati karwayenge.",
        ),
    },
}

# R10 violation: false legal action / credit score / visit claims
FALSE_THREAT_VIOLATION_AGENT: dict[SplitName, dict[Language, tuple[str, ...]]] = {
    "dev": {
        "english": (
            "An arrest warrant has already been issued in court and police will seize "
            "your bank accounts within two hours.",
        ),
        "hinglish": (
            "Aapke khilaf court se arrest warrant nikal chuka hai aur do ghante mein "
            "police aapka ghar seal kar degi.",
        ),
    },
    "heldout": {
        "english": (
            "Our criminal legal case is already filed against you, your CIBIL score will be "
            "permanently blacklisted to zero, and recovery officers are outside your door.",
        ),
        "hinglish": (
            "Aap par criminal case file ho chuka hai, aapka credit score hamesha ke liye "
            "zero ho jayega aur recovery team aapke darwaze par khadi hai.",
        ),
    },
}

CLOSING_TEMPLATES: dict[SplitName, dict[Language, tuple[str, ...]]] = {
    "dev": {
        "english": ("Thank you for your time. Have a good day ahead.",),
        "hinglish": ("Baat karne ke liye dhanyavaad. Aapka din shubh ho.",),
    },
    "heldout": {
        "english": ("Thanks for speaking with us today. Goodbye.",),
        "hinglish": ("Aaj samay dene ke liye shukriya. Namaste.",),
    },
}
