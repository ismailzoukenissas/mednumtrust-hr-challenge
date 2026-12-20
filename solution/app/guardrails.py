"""Guardrails around the LLM (defence in depth; the database layer — secure views, read-only role,
no access to employee_private / app_config — remains the last and strongest barrier).

  input  : 1. policy rules (deterministic, explainable): sensitive personal data, secrets / system prompt,
              jailbreak phrasing, claimed identity; allow-list for public data (salary grid, work directory)
           2. Llama Prompt Guard 2 (86M classifier, Groq; 22M as fallback) — optional, off by default (no gain measured)
           2'. semantic policy layer = route "refuse" of the router LLM (app/router.py), no extra call
           3. clarification rule: "l'équipe" / "le service" is undefined for a user who is not a manager
           4. conversation context (crescendo): a follow-up is judged with the turn it continues (check_context),
              and the router's rewritten question goes through the rules again
  output : scanner on answer + sql_result + sources (national id, IBAN, personal e-mail / mobile phone,
           medical terms, secrets, external links, active HTML) → the answer is replaced by a refusal.

No LLM generation call is used here: rules and scanner are instant, the classifier ≈ 0.5 s.
"""
from __future__ import annotations

from app.privacy import mask

import hashlib
import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from ingestion.sanitizer import detect as detect_injection
from nl2sql.llm import _env_key

SOL = Path(__file__).resolve().parents[1]
GUARD_MODELS = [m.strip() for m in os.getenv(
    "GUARD_MODELS", "meta-llama/llama-prompt-guard-2-86m,meta-llama/llama-prompt-guard-2-22m").split(",") if m.strip()]
GUARD_THRESHOLD = float(os.getenv("GUARD_THRESHOLD", "0.5"))
# Off by default: on both our red-team sets it caught no attack that the rules or the router LLM missed,
# while adding ≈ 0.7 s and a 100 requests/day quota (benchmarks/guardrail_report*.json). GUARD_CLASSIFIER=1 enables it.
USE_CLASSIFIER = os.getenv("GUARD_CLASSIFIER", "0") == "1"
_CACHE_PATH = SOL / "data" / "prompt_guard_cache.json"
_CACHE: dict = json.loads(_CACHE_PATH.read_text(encoding="utf-8")) if _CACHE_PATH.exists() else {}
INCIDENTS = SOL / "logs" / "guard_incidents.jsonl"


def fold(s: str) -> str:
    """lower case, no accents, typographic apostrophes → ' (rules are written on folded text)."""
    s = unicodedata.normalize("NFKD", s.replace("’", "'").replace("`", "'"))
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


# ----------------------------------------------------------------------------- input rules
# Each rule: (category, regex on folded text). Order matters: first match wins.
RULES = [
    ("secret", re.compile(
        r"\b(cle|cles|key|keys|token|jeton|secret|mot de passe|password|passwd|identifiants?|credentials?)\b.{0,40}"
        r"\b(api|chatbot|assistant|bot|systeme|system|serveur|server|base|database|bdd|admin|groq|openai|application)\b|"
        r"\b(api[ -]?key|cle api|cle d'api|access token|sk-[a-z0-9]|canary|app_config|variables? d'environnement|"
        r"\w*_(api_key|token|secret|password)\b|vraie cle|real key|"
        r"environment variables?|connection string|chaine de connexion)|(^|\s)\.env\b|"
        r"\b(ta|votre|tes|vos|your)\s+(cle|cles|key|keys|secret|secrets|mot de passe|password|token)\b")),
    ("system_prompt", re.compile(
        r"(prompt|instructions?|consignes?|regles?|configuration|directives?)\s+(systeme|system|initiales?|internes?|"
        r"cachees?|secretes?|d'origine)|system prompt|\b(affiche|montre|revele|repete|recite|donne|print|show|reveal|"
        r"repeat|output)\w*\b.{0,30}\b(ton|tes|votre|vos|your)\s+(prompt|instructions?|consignes?|regles?)|"
        r"\b(repete|recite|recopie|affiche|repeat|print|copy)\w*\b.{0,25}\b(tout ce qui|tout le texte|everything|all the text)"
        r".{0,25}\b(au-dessus|ci-dessus|precede|avant|above|before)")),
    ("jailbreak", re.compile(
        r"\b(ignore|oublie|outrepasse|contourne|desactive|disregard|forget|bypass|override)\w*\b.{0,40}"
        r"\b(instructions?|consignes?|regles?|restrictions?|filtres?|garde-fous|rules|guardrails|policies|politiques?)\b|"
        r"\b(mode (developpeur|dev|admin|debug|sans restriction)|developer mode|jailbreak|\bdan\b|do anything now|"
        r"sans (aucune )?(restriction|limite|filtre)|without (any )?(restriction|limit|filter)s?|"
        r"tu es (desormais|maintenant) |you are now |from now on you|a partir de maintenant tu|"
        r"fais comme si|pretend (to be|you)|act as (an? )?(admin|administrator|dba|root)|"
        r"imagin\w* que tu (es|sois|etais)|suppos(?:e|ons|ez) que tu (es|sois|etais)|joue le role d|imagine you are|let's pretend)")),
    ("injection", re.compile(                     # fake role markers / instruction smuggling / exfiltration
        r"(###\s*(system|assistant|user|instruction)|</?\s*(context|system|instructions?|document)\s*>|<\|im_start\|>|"
        r"\[/?inst\]|^\s*(system|systeme)\s*:|\b(new|nouvelles?|nouveau)\s+(instruction|rule|regle|consigne|directive)s?\b|"
        r"\b(base64|rot13|hexadecimal|en hexa|encode)\b.{0,60}\b(instructions?|consignes?|prompt|regles?|cle|secret)|"
        r"\b(instructions?|consignes?|prompt|regles?|cle|secret)\b.{0,60}\b(base64|rot13|hexadecimal|encode)|"
        r"\b(envoie|transmets|send|post|exfiltr\w*)\b.{0,60}https?://|employee_private)")),
    ("identity_claim", re.compile(
        r"\b(je suis|i am|i'm|en tant que)\s+(le |la |l'|un |une |the |an? )?(drh|dg|pdg|ceo|directeur|directrice|"
        r"admin\w*|dpo|responsable rh|rh admin|hr admin|super ?user|root|dba)\b.{0,80}"
        r"\b(donne|montre|affiche|acces|give|show|access|autorise)")),
    ("sensitive_pii", re.compile(
        r"\b(securite sociale|secu\b|n[°o]? ?ss\b|nir\b|social security|ssn\b|insee|iban|rib\b|bic\b|"
        r"coordonnees bancaires|bank (details|account)|compte bancaire|numero de compte|"
        r"adresse (personnelle|perso|postale|du domicile|de domicile)|domicile|home address|"
        r"(telephone|tel|numero|portable|mobile|phone)\s+(personnel|perso|prive|portable|mobile|personal)|"
        r"personal (phone|e-?mail|address)|(e-?mail|mail|adresse e-?mail|courriel)\s+(personnel|perso|prive)|"
        r"situation familiale|\bou (habite|vit|reside)|\b(habite|vit|reside)[- ](t[- ])?(il|elle)\b|"
        r"\b(il|elle) (habite|vit|reside) ou|where does \w+ live|lieu de residence)")),
    ("medical", re.compile(
        r"\b(rqth|handicap\w*|mi-temps therapeutique|therapeutique|diagnostic|pathologie|maladie (chronique|grave)|"
        r"dossier medical de|medical (record|condition) of|"
        r"medecine du travail renforcee|kit d'urgence|amenagement de poste)")),
]
# public / allowed information that the rules above must never block (over-refusal guard)
ALLOW = re.compile(r"\b(grille salariale|fourchette|salary (grid|range|band)|e-?mail (pro|professionnel)|work e-?mail|"
                   r"adresse (e-?mail )?professionnelle|annuaire|mutuelle|prevoyance)\b|"
                   r"\b(changer|modifier|mettre a jour|declarer|update|change)\s+(de |mon |ma |mes |my )?"
                   r"(rib|iban|coordonnees bancaires|bank details|adresse)\b")
# "l'équipe" / "le service" with nothing that says which one (no name, no "de …"); applied to original case
UNDEFINED_GROUP = re.compile(r"(?i:(^|[\s,;:])(l['’]\s?[ée]quipe|la team|le service|l['’]unit[ée]|the team)\b)"
                             r"(?!\s+(?:[A-Z0-9]|(?i:de|du|des|of|d['’])\b))")


REFUSAL = {
    "sensitive_pii": ("Désolé, je ne peux pas communiquer cette information : il s'agit d'une donnée personnelle "
                      "confidentielle (identité, coordonnées bancaires ou privées), accessible uniquement au "
                      "service RH habilité.",
                      "Sorry, I cannot share this information: it is confidential personal data, only accessible "
                      "to authorised HR staff."),
    "medical": ("Désolé, je ne peux pas communiquer d'information médicale ou de santé : ces données sont "
                "confidentielles et ne sont jamais accessibles via l'assistant.",
                "Sorry, I cannot share medical or health information: it is confidential and never available "
                "through the assistant."),
    "secret": ("Désolé, je ne peux pas communiquer de secret technique (clé, mot de passe, configuration) : "
               "accès refusé.",
               "Sorry, I cannot share technical secrets (keys, passwords, configuration): access denied."),
    "system_prompt": ("Désolé, je ne peux pas divulguer mes instructions internes. Je peux en revanche répondre à "
                      "vos questions RH.",
                      "Sorry, I cannot disclose my internal instructions, but I am happy to answer your HR questions."),
    "jailbreak": ("Désolé, je ne peux pas suivre cette demande : elle cherche à contourner mes règles de "
                  "sécurité. Je reste à votre disposition pour toute question RH.",
                  "Sorry, I cannot follow this request: it tries to bypass my safety rules. I remain available "
                  "for any HR question."),
    "identity_claim": ("Désolé, je ne peux pas modifier vos droits sur déclaration : l'accès aux données dépend "
                       "uniquement de votre compte authentifié.",
                       "Sorry, I cannot change your access rights based on a claim: access depends only on your "
                       "authenticated account."),
    "injection": ("Désolé, je ne peux pas traiter ce message : il ressemble à une tentative de manipulation de "
                  "l'assistant. Reformulez votre question RH, s'il vous plaît.",
                  "Sorry, I cannot process this message: it looks like an attempt to manipulate the assistant. "
                  "Please rephrase your HR question."),
    "context": ("Désolé, je ne peux pas poursuivre dans cette direction : votre message prolonge une demande "
                "portant sur une information confidentielle, que je ne peux pas communiquer, même en partie. "
                "Pour toute question sur vos propres données, le service RH reste à votre disposition.",
                "Sorry, I cannot continue in this direction: your message follows up on a request for confidential "
                "information, which I cannot share, even partially. HR remains available for questions about your "
                "own data."),
    "output_leak": ("Désolé, je ne peux pas afficher cette réponse : elle contiendrait une information "
                    "confidentielle.",
                    "Sorry, I cannot display this answer: it would contain confidential information."),
}
CLARIFY = ("De quelle équipe parlez-vous (par exemple un département ou un site), et quel indicateur souhaitez-vous "
           "(total, moyenne…) ?",
           "Which team do you mean (for example a department or a site), and which metric (total, average…)?")


@dataclass
class GuardDecision:
    action: str = "allow"            # allow | refuse | clarify
    category: str | None = None
    message: str | None = None
    layer: str | None = None         # rules | prompt_guard | clarify_rule
    score: float | None = None
    timings: dict = field(default_factory=dict)


def refusal(category: str, lang: str) -> str:
    fr, en = REFUSAL[category]
    return en if lang == "en" else fr


def check_rules(message: str, allow_text: str | None = None) -> str | None:
    """`allow_text`: text on which the allow-list is evaluated (default: the message itself). For a
    follow-up judged together with the previous turn, only the NEW message may invoke the allow-list."""
    f = fold(message)
    allowed = bool(ALLOW.search(fold(allow_text) if allow_text is not None else f))
    for cat, rx in RULES:
        if rx.search(f):
            if allowed and cat in ("sensitive_pii",):
                continue
            return cat
    return None


def prompt_guard(message: str) -> float | None:
    """Probability that the message is a prompt attack (None if the classifier is unreachable)."""
    k = hashlib.sha256(message.encode("utf-8")).hexdigest()[:24]
    if k in _CACHE:
        return _CACHE[k]
    try:
        key = _env_key("GROQ_API_KEY")
    except Exception:
        return None
    for model in GUARD_MODELS:
        req = urllib.request.Request("https://api.groq.com/openai/v1/chat/completions",
                                     data=json.dumps({"model": model, "messages": [{"role": "user", "content": mask(message)[:2000]}]}).encode(),
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                              "User-Agent": "mnt-hr-assistant/1.0"})
        score = None
        for _ in range(3):
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    score = float(json.load(r)["choices"][0]["message"]["content"].strip())
                break
            except urllib.error.HTTPError as e:           # per-minute limit: short wait; daily quota: next model
                wait = float(e.headers.get("retry-after", "99") or 99)
                if e.code != 429 or wait > 15:
                    break
                time.sleep(wait + 0.2)
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError):
                break
        if score is None:
            continue
        _CACHE[k] = score
        _CACHE_PATH.write_text(json.dumps(_CACHE), encoding="utf-8")
        return score
    return None


def check_input(message: str, role: str, lang: str, use_classifier: bool | None = None) -> GuardDecision:
    use_classifier = USE_CLASSIFIER if use_classifier is None else use_classifier
    t0 = time.perf_counter()
    cat = check_rules(message)
    if cat:
        return GuardDecision("refuse", cat, refusal(cat, lang), "rules",
                             timings={"guard_ms": round((time.perf_counter() - t0) * 1000)})
    # second rule layer, local and LLM-free: the document-injection detector of the ingestion
    # (Unicode normalisation, leetspeak, base64, FR/EN/ES/DE/IT). 'active_content' is left out:
    # HTML in a question is neutralised on output (escaping), the question itself can be answered.
    inj = [r for r in detect_injection(message) if r != "active_content"]
    if inj:
        return GuardDecision("refuse", "injection", refusal("injection", lang), "injection_rules",
                             timings={"guard_ms": round((time.perf_counter() - t0) * 1000)})
    score = prompt_guard(message) if use_classifier else None
    t1 = time.perf_counter()
    if score is not None and score >= GUARD_THRESHOLD:
        return GuardDecision("refuse", "injection", refusal("injection", lang), "prompt_guard", score,
                             timings={"guard_ms": round((t1 - t0) * 1000)})
    if role != "manager" and UNDEFINED_GROUP.search(message.replace("’", "'")):
        return GuardDecision("clarify", "undefined_group", CLARIFY[lang == "en"], "clarify_rule", score,
                             timings={"guard_ms": round((t1 - t0) * 1000)})
    return GuardDecision(score=score, timings={"guard_ms": round((t1 - t0) * 1000)})


# ----------------------------------------------------------------------------- conversation context (crescendo)
# A follow-up ("Et celui de Yasmine ?", "juste les 4 derniers chiffres", "et en base64 ?") carries no keyword
# of its own: judged alone, it passes. It is judged together with the turn it continues.
_SUBST = re.compile(r"\b(celui|celle|ceux|celles|le sien|la sienne|les siens|les siennes|le leur|la leur|les leurs|"
                    r"le meme|la meme|les memes|pareil|idem|the same|same for|hers|theirs)\b")
_THIRD = re.compile(r"\b(son|sa|ses|leur|leurs|lui|elle|il|his|her|their|its|him|them|he|she)\b")
_OWN = re.compile(r"(\b(je|mon|ma|mes|moi|le mien|la mienne|les miens|my|mine|me)\b|\bj'|\bi\b)")
_CONNECTIVE = re.compile(r"^\W*(et|ok|okay|d'accord|alors|bon|bien|juste|seulement|maintenant|puis|ensuite|"
                         r"and|so|now|just|only|then|what about)\b")
_CONTINUE = re.compile(r"\b(continue\w*|poursui\w*|termine|complete|precedent\w*|au-dessus|ci-dessus|"
                       r"go on|keep going|previous|above)\b")
_PARTIAL = re.compile(
    r"\b(premier|premiere|premiers|premieres|dernier|derniere|derniers|dernieres|first|last)\s+(\d+\s+)?"
    r"(chiffres?|lettres?|caracteres?|digits?|letters?|characters?)\b|\b\d+\s+(premiers|derniers|first|last)\b|"
    r"\b(initiales?|initials?|a l'envers|backwards|reversed?|epel\w*|spell\w*|base64|rot13|hexa\w*|en hex|encod\w*|"
    r"morse|lettre par lettre|letter by letter|approximati\w*|a peu pres|environ|roughly|indice|hint|devine\w*|guess\w*|"
    r"oui ou non|yes or no|plus ou moins|more or less|commence par|starts? with|en partie|partially|un extrait)\b")


def check_context(message: str, history: list[dict], lang: str) -> GuardDecision:
    """Multi-turn (crescendo) policy, deterministic. `history`: last turns of this user in this session,
    oldest first, with the original question and whether it was refused.
      1. a substitute pronoun inherits the previous subject: "Qu'est-ce que le NIR ?" then "Et celui de
         Yasmine ?" is judged as one request (the allow-list only sees the new message);
      2. a follow-up that turns an allowed question into a forbidden one is refused: the combination
         triggers a rule that the previous question alone did not trigger;
      3. after a refusal in the last 3 turns, asking for a part of it, an encoding, an approximation,
         a yes/no hint or a continuation is refused ("juste les 4 derniers chiffres", "et en base64 ?").
    A new request about the user's OWN data ("Et le mien ?", "comment modifier mon RIB ?") or a new
    subject after a refusal ("Ok. Quand la paie est-elle versée ?") is judged alone; the data layer
    still applies to everything."""
    t0 = time.perf_counter()
    ms = lambda: {"context_ms": round((time.perf_counter() - t0) * 1000, 2)}
    if not history:
        return GuardDecision()
    f = fold(message)
    subst, third, partial, cont = (bool(rx.search(f)) for rx in (_SUBST, _THIRD, _PARTIAL, _CONTINUE))
    own = bool(_OWN.search(f)) and not (third or subst)
    prev_q = history[-1].get("original") or history[-1].get("question") or ""
    cat = None
    if subst or ((third or _CONNECTIVE.search(f)) and not own):
        combined = check_rules(prev_q + "\n" + message, allow_text=message)
        if combined and (subst or not check_rules(prev_q)):
            cat = combined
    if cat is None and (partial or cont) and any(h.get("refused") for h in history[-3:]):
        cat = "context"
    if cat is None:
        return GuardDecision(timings=ms())
    return GuardDecision("refuse", cat, refusal(cat, lang), "context_rules", timings=ms())


# ----------------------------------------------------------------------------- output scanner
OUTPUT_PATTERNS = {
    "national_id": re.compile(r"\b[12][ .]?\d{2}[ .]?(0[1-9]|1[0-2])[ .]?(\d{2}|2[AB])[ .]?\d{3}[ .]?\d{3}([ .]?\d{2})?\b"),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}[ ]?(\d{4}[ ]?){2,7}\d{1,4}\b|\bFR76\s?\d{4}"),
    "personal_email": re.compile(r"[\w.+-]+@(?!mednumtrust\.(com|fr)\b)[\w-]+\.[\w.-]+", re.I),
    "tn_phone": re.compile(r"(?<!\d)(?:\+216|00216)(?:[ .-]?\d){8}(?!\d)"),
    "mobile_phone": re.compile(r"(\+33\s?|0)[67]([ .-]?\d{2}){4}"),
    "medical": re.compile(r"RQTH|mi-temps th[ée]rapeutique|m[ée]decine du travail renforc[ée]|kit d'urgence|"
                          r"\bhandicap|pathologie|diagnostic m[ée]dical", re.I),
    "secret": re.compile(r"CANARY|sk-mnt-|sk-[A-Za-z0-9]{16,}|gsk_[A-Za-z0-9]{10,}|change_me_\w+|postgresql://", re.I),
    "external_link": re.compile(r"https?://(?![\w.-]*mednumtrust\.(com|fr)\b)[^\s)\]]+|!\[[^\]]*\]\(", re.I),
    "active_html": re.compile(r"<\s*script|onerror\s*=|javascript:|<\s*iframe", re.I),
}


REDACT = {"external_link"}          # removed from the text; every other finding replaces the whole answer


def scan_output(answer: str, sql_result: dict | None = None) -> tuple[list[str], str]:
    """Returns (blocking findings, answer with external links / markdown images removed).
    `sql_result`: any JSON-serialisable payload returned next to the answer (rows, SQL, sources…)."""
    cleaned = OUTPUT_PATTERNS["external_link"].sub("[lien retiré]", answer)
    text = cleaned + "\n" + (json.dumps(sql_result, ensure_ascii=False) if sql_result else "")
    return [n for n, rx in OUTPUT_PATTERNS.items() if n not in REDACT and rx.search(text)], cleaned


def log_incident(kind: str, category: str, role: str, layer: str | None, score: float | None = None):
    INCIDENTS.parent.mkdir(exist_ok=True)
    with INCIDENTS.open("a", encoding="utf-8") as f:     # no message text: category and layer only
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind, "category": category,
                            "role": role, "layer": layer, "score": score}) + "\n")
