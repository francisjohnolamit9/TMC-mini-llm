import os
import re
import time
import difflib
import torch
from model import MiniGPT

# =========================
# Device
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# =========================
# Load checkpoint
# =========================
checkpoint = torch.load("checkpoints/mini_llm.pt", map_location=device)

stoi = checkpoint["stoi"]
itos = checkpoint["itos"]
vocab_size = checkpoint["vocab_size"]
config = checkpoint["config"]

# =========================
# Encode / Decode
# =========================
def encode(s: str):
    return [stoi[c] for c in s if c in stoi]

def decode(tokens):
    return "".join([itos[i] for i in tokens])

# =========================
# Load model
# =========================
model = MiniGPT(
    vocab_size=vocab_size,
    n_embd=config["n_embd"],
    block_size=config["block_size"],
    n_head=config["n_head"],
    n_layer=config["n_layer"],
    dropout=config["dropout"],
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# =========================
# Settings
# =========================
MAX_NEW_TOKENS = 700
TEMPERATURE = 0.4
MAX_HISTORY_CHARS = 1000
TYPE_DELAY = 0.015

# =========================
# FAQ knowledge base
# =========================
KB_PATH = "data/train.txt"

def load_knowledge_base(path):
    facts = []
    if not os.path.exists(path):
        print(f"Warning: knowledge base file not found at '{path}'.")
        return facts

    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    paragraphs = re.split(r"\n\s*\n", raw)

    for para in paragraphs:
        para = para.strip()
        if not para or para == "END":
            continue

        first_line = para.splitlines()[0]
        if ":" not in first_line:
            continue

        label = first_line.split(":", 1)[0].strip().lower()
        facts.append({"label": label, "text": para})

    return facts

KNOWLEDGE_BASE = load_knowledge_base(KB_PATH)

# FIX: these target labels must exactly match the labels parsed from
# train.txt (whatever text comes before the first colon, lowercased).
# "vision of tmc" / "mission of tmc" never existed as labels - the real
# labels are just "vision" and "mission". "master" also has no matching
# fact in train.txt, so it's pointed at the same fact as "creator".
FAQ_RULES = [
    (["vision"], "vision"),
    (["mission"], "mission"),
    (["philosophy"], "philosophy"),
    (["slogan", "motto"], "slogan"),
    (["goal"], "goal"),
    (["who made you", "who created you", "who developed you",
      "your creator", "your developer", "creator", "developer"], "creator"),
    (["your master", "who is your master", "master"], "creator"),
    (["who are you", "what are you", "introduce yourself"], "who are you"),
    (["stand for", "full form", "what is tmc", "what's tmc"], "tmc"),
]

LABEL_DISPLAY_NAMES = {
    "tmc": "what TMC stands for",
    "who are you": "who I am / what I do",
    "vision": "TMC's vision",
    "mission": "TMC's mission",
    "goal": "TMC's goal",
    "philosophy": "TMC's philosophy",
    "slogan": "TMC's slogan",
    "creator": "who created me",
}

# Startup sanity check: warn immediately if any FAQ_RULES label has no
# matching fact in the knowledge base, instead of failing silently at
# chat time like the "vision of tmc" bug did.
_kb_labels = {fact["label"] for fact in KNOWLEDGE_BASE}
for _keywords, _label in FAQ_RULES:
    if _label not in _kb_labels:
        print(f"[warning] FAQ_RULES label '{_label}' has no matching fact in {KB_PATH} "
              f"(known labels: {sorted(_kb_labels)})")

SUGGESTION_THRESHOLD = 0.45
CONFIRM_WORDS = {"yes", "yep", "yeah", "yup", "sure", "correct", "right",
                  "oo", "opo", "sige"}

_pending_suggestion_label = None


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def word_matches(word: str, keyword_word: str, threshold: float = 0.78) -> bool:
    if len(keyword_word) <= 3:
        return word == keyword_word
    return difflib.SequenceMatcher(None, word, keyword_word).ratio() >= threshold


def fuzzy_contains(question_words, keyword: str) -> bool:
    keyword_words = keyword.split()
    for kw_word in keyword_words:
        if not any(word_matches(qw, kw_word) for qw in question_words):
            return False
    return True


def find_faq_answer(question: str):
    q_exact = question.lower()

    for keywords, label in FAQ_RULES:
        if any(kw in q_exact for kw in keywords):
            for fact in KNOWLEDGE_BASE:
                if fact["label"] == label:
                    return fact["text"]

    q_words = normalize(question).split()
    if not q_words:
        return None

    for keywords, label in FAQ_RULES:
        for kw in keywords:
            if fuzzy_contains(q_words, kw):
                for fact in KNOWLEDGE_BASE:
                    if fact["label"] == label:
                        return fact["text"]

    return None


def get_fact_by_label(label: str):
    for fact in KNOWLEDGE_BASE:
        if fact["label"] == label:
            return fact["text"]
    return None


def keyword_score(question_words, keyword: str) -> float:
    keyword_words = keyword.split()
    if not keyword_words:
        return 0.0

    total = 0.0
    for kw_word in keyword_words:
        best = 0.0
        for qw in question_words:
            ratio = difflib.SequenceMatcher(None, qw, kw_word).ratio()
            if ratio > best:
                best = ratio
        total += best

    return total / len(keyword_words)


def find_closest_faq_label(question: str):
    q_words = normalize(question).split()
    if not q_words:
        return None, 0.0

    best_label = None
    best_score = 0.0

    for keywords, label in FAQ_RULES:
        for kw in keywords:
            score = keyword_score(q_words, kw)
            if score > best_score:
                best_score = score
                best_label = label

    return best_label, best_score


# =========================
# Helpers
# =========================
def clean_text(text: str) -> str:
    text = text.replace("\r", "").strip()
    return text if text else "..."

def type_out(text: str, delay: float = TYPE_DELAY):
    for ch in text:
        print(ch, end="", flush=True)
        time.sleep(delay)
    print()

def save_chat_log(chat_history: str, filename: str = "chat_log.txt"):
    with open(filename, "w", encoding="utf-8") as f:
        f.write(chat_history)

def build_model_prompt(prompt: str) -> str:
    lowered = prompt.lower()
    known_prefixes = (
        "topic:", "question:", "answer:", "problem:",
        "explanation:", "solution:", "analysis:", "concept:",
    )
    question_starters = ("what ", "why ", "how ", "when ", "where ", "who ", "which ")

    if lowered.startswith(known_prefixes):
        return prompt

    if prompt.endswith("?") or lowered.startswith(question_starters):
        return f"Question: {prompt}\nAnswer:"

    return f"Topic: {prompt}\n"


def generate_freeform(prompt: str) -> str:
    full_prompt = build_model_prompt(prompt)

    encoded = encode(full_prompt)
    if not encoded:
        return "I cannot understand this prompt because the characters were not in the training data."

    context = torch.tensor([encoded], dtype=torch.long, device=device)

    with torch.no_grad():
        generated = model.generate(
            context,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE
        )[0].tolist()

    full_output = decode(generated)

    answer_marker = "Answer:"
    answer_pos = full_output.find(answer_marker)
    if answer_pos != -1:
        reply = full_output[answer_pos + len(answer_marker):].strip()
    else:
        reply = full_output.strip()

    stop_markers = ["\nEND", "\nTopic:", "\nQuestion:", "\nAnswer:", "\nUser:", "\nAgent:"]
    for marker in stop_markers:
        marker_pos = reply.find(marker)
        if marker_pos != -1:
            reply = reply[:marker_pos].strip()
            break

    if len(reply) > 1200:
        reply = reply[:1200].rstrip() + "..."

    return clean_text(reply)


def generate_response(prompt: str, history: str = "") -> str:
    global _pending_suggestion_label

    if _pending_suggestion_label is not None and normalize(prompt) in CONFIRM_WORDS:
        label = _pending_suggestion_label
        _pending_suggestion_label = None
        answer = get_fact_by_label(label)
        if answer:
            return clean_text(answer)

    faq_answer = find_faq_answer(prompt)
    if faq_answer is not None:
        _pending_suggestion_label = None
        return clean_text(faq_answer)

    label, score = find_closest_faq_label(prompt)

    if label is not None and score >= SUGGESTION_THRESHOLD:
        _pending_suggestion_label = label
        topic = LABEL_DISPLAY_NAMES.get(label, label)
        return (
            f"I couldn't find an exact match for that. "
            f"Did you mean to ask about {topic}? "
            f"Reply 'yes' to confirm, or try rephrasing your question."
        )

    _pending_suggestion_label = None
    return (
        "I don't have information on that. I can answer questions about "
        "TMC's vision, mission, goal, philosophy, slogan, what TMC stands for, "
        "or who I am."
    )


def main():
    global TYPE_DELAY, TEMPERATURE, _pending_suggestion_label

    print("\nTMC Virtual Assistant")
    print("Commands:")
    print("  /exit     - quit")
    print("  /clear    - clear memory")
    print("  /save     - save chat")
    print("  /fast     - faster typing")
    print("  /slow     - slower typing")
    print("  /temp X   - set temperature, example: /temp 0.8")
    print("  /freeform - ask the raw GPT model directly (experimental, may be unreliable)\n")

    chat_history = ""

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() == "/exit":
            print("Agent: Goodbye.")
            break

        if user_input.lower() == "/clear":
            chat_history = ""
            _pending_suggestion_label = None
            print("Agent: Memory cleared.")
            continue

        if user_input.lower() == "/save":
            save_chat_log(chat_history)
            print("Agent: Chat saved to chat_log.txt")
            continue

        if user_input.lower() == "/fast":
            TYPE_DELAY = 0.005
            print("Agent: Typing speed set to fast.")
            continue

        if user_input.lower() == "/slow":
            TYPE_DELAY = 0.03
            print("Agent: Typing speed set to slow.")
            continue

        if user_input.lower().startswith("/temp "):
            try:
                value = float(user_input.split(" ", 1)[1])
                if value <= 0:
                    print("Agent: Temperature must be greater than 0.")
                    continue
                TEMPERATURE = value
                print(f"Agent: Temperature set to {TEMPERATURE}")
            except ValueError:
                print("Agent: Invalid temperature value.")
            continue

        if user_input.lower().startswith("/freeform"):
            raw_prompt = user_input[len("/freeform"):].strip()
            if not raw_prompt:
                print("Agent: Usage: /freeform <your prompt>")
                continue
            response = generate_freeform(raw_prompt)
            print("Agent: ", end="", flush=True)
            type_out(response, TYPE_DELAY)
            print()
            continue

        response = generate_response(user_input, history=chat_history)

        print("Agent: ", end="", flush=True)
        type_out(response, TYPE_DELAY)
        print()

        chat_history += f"User: {user_input}\nAgent: {response}\n"

        if len(chat_history) > MAX_HISTORY_CHARS:
            chat_history = chat_history[-MAX_HISTORY_CHARS:]


if __name__ == "__main__":
    main()