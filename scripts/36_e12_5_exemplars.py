"""
36_e12_5_exemplars.py  —  E12-5: exemplar sets + blinded panel items + counterbalanced rater orders (R3-6)
=======================================================================================================
Models (seed 42, 3 cities x 5+5):  M6PM = E0 primary artifacts; AF = runs/E12/U3/{city}/seed42/AF.
Exemplar sets per merged cluster (fair SBERT space, cosine):
  centroid : 8 nearest to cluster centroid (13_human_eval_prep rule; M6PM's == round-1 cards)
  random   : 8 uniform without replacement, numpy.random.default_rng([42, city_i, model_i, cluster])
             (independent, reproducible stream per cluster)
  boundary : 8 smallest margin = d(x, own centroid) - d(x, nearest OTHER centroid of the SAME polarity group)
             overlap with random -> boundary wins, random redraws from the stream
PII masking (E11 rule): e-mail, phone, room numbers, PERSON entities (spaCy en_core_web_sm) -> [EMAIL]/[PHONE]/[ROOM]/[NAME]
Outputs (outputs/E12/): E12_5_exemplar_auto.csv, E12_5_panel_items.csv (90 rows), E12_5_key.csv (blind map —
  NEVER quote in reports), E12_5_rater_order_r{1..4}.csv, E12_5_exemplar_indices.csv (audit: row indices)
"""
import os, sys, io, re, json, itertools
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import importlib.util
import numpy as np
import pandas as pd

_ORIG = sys.stdout; _KEEP = []
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    if sys.stdout is not _ORIG:
        _KEEP.append(sys.stdout); sys.stdout = _ORIG
    return m

SRC = os.environ.get("SBERTDASOM_PIPELINE", "./scripts")
BASE = os.environ.get("SBERTDASOM_ROOT", ".")
m05 = _load("m05", os.path.join(SRC, "05_evaluation_v2.py"))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

OUT = os.path.join(BASE, "outputs", "E12"); os.makedirs(OUT, exist_ok=True)
E0R = os.path.join(BASE, "runs", "E0")
U3 = os.path.join(BASE, "runs", "E12", "U3")
CITIES = ["nyc", "chicago", "la"]
MODELS = ["M6PM", "AF"]
N_EX = 8

# ── PII masking ──────────────────────────────────────────────────────────────
# Layer 1 (E11 rule): e-mail / phone / "room 1234" / spaCy PERSON.
# Layer 2 (added 2026-10-26 after an independent review of the first panel file found 13 residual leaks):
#   (a) bare 3-4 digit numbers in a sentence with a room/stay cue [examples removed from the public copy],
#       excluding years, prices and quantities; (b) first names in staff-mention slots that NER misses when they are
#       lower-case, emoji-adjacent or place-like [examples removed from the public copy],
#       accepted only if the token is rare in that city's corpus (document frequency <= 0.5%),
#       so brands/places frequent in the corpus are never masked; (c) a bare initial next to a mask.
import spacy
from collections import Counter
_nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer", "tagger", "attribute_ruler"])
RX_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}")
RX_PHONE = re.compile(r"(?<!\d)(\+?\d[\d\-\s().]{7,}\d)(?!\d)")
RX_ROOM = re.compile(r"\b(?:rooms?|rm\.?|suites?)\s*(?:#|no\.?|number)?\s*\(?\d{2,5}\)?(?!\s*(?:hours?|hrs?|minutes?|mins?|days?|nights?|"
                     r"people|guests|%|\$|dollars|sq|ft|floors?|times|a\s+day))|#\s?\d{3,5}\b"
                     r"|\brooms?\s+(?:ending|starting|beginning)\s+(?:in|with)\s+\d{1,4}\b", re.I)
RX_QTY_BEFORE = re.compile(r"(?:around|about|over|almost|nearly|approximately|approx\.?|than|at|only|like|some|another|"
                           r"roughly|plus|extra|additional|spent|paid|pay|cost|costs|charged|charge|save|saved|total|totaling|"
                           r"of|per|every|each|under|within|between|from|to|by|up|and|or)\s*$", re.I)
RX_EMOJI = re.compile(r"[\U00010000-\U0010ffff‍️☀-➿]")
RX_NUM34 = re.compile(r"(?<![\d$€£#.,/:-])\b(\d{3,4})\b(?![\d,.:/-]*\d)(?!\s*(?:%|\$|stars?|nights?|[ap]\.?m\b|min(?:ute)?s?\b|h(?:ou)?rs?\b|"
                      r"sq|ft\b|feet|k\b|th\b|st\b|nd\b|rd\b|dollars|bucks|degrees|miles|people|guests|rooms|floors?|y(?:ea)?rs?\b|"
                      r"times|calories|pounds|lbs|kg|cm|inch|inches|miles|blocks|steps|units|reviews|words|days|weeks|months))", re.I)
RX_ROOM_CUE = re.compile(r"\b(?:rooms?|suites?|stayed|staying|stay|floors?|upgraded|moved|checked|check(?:ed)?[\s-]?in)\b", re.I)
RX_INITIAL = re.compile(r"\[NAME\]\s+(?:or|aka|a\.k\.a\.|/)\s+[A-Z]\b\.?")
_TOK = r"([A-Za-z][A-Za-z'\-]{2,})"
_ROLE = (r"(?:front[\s-]?desk|concierge|manager|bellman|bell\s?boy|doorman|valet|bartender|receptionist|housekeeper|housekeeping|"
         r"server|waiter|waitress|clerk|agent|attendant|host|hostess|barista|chef|porter|driver|guard|supervisor|director|owner|"
         r"employee|staff\s+member|lady|guy|gentleman|woman|man|girl|worker|person|rep|representative)")
_PRAISE = (r"(?:nice|nicest|helpful|wonderful|rude|unprofessional|friendly|friendliest|great|amazing|awesome|professional|kind|kindest|"
           r"sweet|fantastic|excellent|attentive|accommodating|courteous|pleasant|lovely|gracious|efficient|patient|welcoming|"
           r"unhelpful|dismissive|condescending|horrible|terrible|awful|outstanding|exceptional|incredible|phenomenal|superb|"
           r"delightful|charming|polite|impolite|disrespectful|unfriendly|the\s+best|a\s+(?:gem|star|rock\s?star|sweetheart|delight|"
           r"pleasure|lifesaver|legend|pro|champ|doll|angel|treasure))")
_NOT_THE = r"(?<!the )(?<!The )(?<!THE )"      # "The <Name> was ..." names a hotel, not a person
# (pattern, allow_lower): vocative/introduction slots accept lower-case names; the other slots
# need a Capitalised token, otherwise ordinary rare words in them get masked.
NAME_SLOTS = [(re.compile(p, re.I), low) for p, low in (
    (r"\bthank(?:s|\s+you)(?:\s+(?:so+|very|sooo+|very\s+much|so\s+much)\s*(?:much)?)?\s+(?:to\s+)?" + _TOK + r"\b(?!\s+(?:hotel|inn|suites|resort))", True),
    (r"\b" + _NOT_THE + _TOK + r",?\s+(?:at|from|on|behind|in)\s+the\s+(?:front\s+)?(?:desk|reception|door|bar|lobby|concierge|counter|restaurant|valet|parking)\b", False),
    (r"\b" + _NOT_THE + _TOK + r",?\s+(?:the\s+|our\s+|a\s+)?" + _ROLE + r"\b", False),
    (r"\b" + _ROLE + r",?\s+(?:named|called|-|,)?\s*" + _TOK + r"\b", False),
    (r"\b" + _NOT_THE + _TOK + r"\s+(?:was|is|were|has\s+been)\s+(?:so\s+|very\s+|extremely\s+|super\s+|really\s+|incredibly\s+|especially\s+|particularly\s+|absolutely\s+|"
     r"always\s+|truly\s+|just\s+|beyond\s+|also\s+|both\s+)*" + _PRAISE + r"\b", False),
    (r"\b" + _NOT_THE + _TOK + r"\s+(?:made|helped|greeted|assisted|welcomed|upgraded|took\s+care|went\s+(?:above|out\s+of)|checked\s+(?:us|me)|hooked\s+(?:us|me)|"
     r"gave\s+(?:us|me)|recommended|remembered|handled|arranged|offered|ensured|refused|ignored|told\s+(?:us|me)|said|answered|apologized|apologised|"
     r"called|texted|emailed|responded|promised|insisted|demanded|yelled|screamed|lied|charged|accused)\b", False),
    (r"\b(?:shout\s*-?\s*outs?|kudos|props|thanks|hats\s+off|special\s+thanks|big\s+thanks|many\s+thanks|cheers)\s+to\s+" + _TOK + r"\b", True),
    (r"\b(?:ask|asked|asking|request|requested)\s+for\s+" + _TOK + r"\b", True),
    (r"\b(?:named|name\s+(?:is|was))\s+" + _TOK + r"\b", True),
    (r"\b(?:mr|mrs|ms|miss|dr|sir|madam|señor|senor|senora|señora)\.?\s+" + _TOK + r"\b", True),
    (r"\b(?:a|the|this|that|one)\s+" + _ROLE + r"\s+(?:named\s+|called\s+|by\s+the\s+name\s+of\s+)?" + _TOK + r",?\s+(?:who|that|stating|saying|told|said|at|from|came|was|is|went)\b", False),
)]
NATIONALITIES = set("""american african asian european latin hispanic mexican canadian british english irish scottish french german
italian spanish portuguese dutch swedish norwegian danish finnish polish russian ukrainian greek turkish israeli arab arabic persian
indian pakistani chinese japanese korean vietnamese thai filipino indonesian malaysian australian brazilian argentine chilean peruvian
colombian cuban jamaican haitian dominican puerto rican nigerian ethiopian egyptian moroccan southern northern eastern western midwestern
texan californian new yorker chicagoan angeleno""".split())
SENT_ADVERBS = set("""thankfully luckily fortunately unfortunately sadly honestly overall however also additionally finally lastly
firstly secondly thirdly interestingly surprisingly apparently obviously clearly basically personally admittedly needless meanwhile
otherwise nevertheless nonetheless anyway anyways instead plus again yes no well okay granted regardless seriously frankly ironically
oddly strangely funny weirdly thankful""".split())
SUFFIX_LOWER = ("ly", "tion", "sion", "ing", "ed", "ness", "ment", "ous", "ive", "ful", "less", "able", "ible", "ism", "ity",
                "ance", "ence", "ure", "ship", "hood", "ward", "wise", "er", "est", "al", "ic", "ent", "ant")
SUFFIX_ANY = ("tion", "sion", "ness", "less", "ful", "ous", "ism", "ance", "ence", "ity", "ship", "hood", "wise")
COMMON = set("""the and our your their his her its this that these those all everyone everybody everything nothing something someone
anyone nobody staff service services room rooms hotel hotels breakfast location bed beds food pool view views front desk reception
management manager managers concierge housekeeping valet bartender bellman doorman team lady guy man woman people person who which lobby
bathroom price prices stay night nights day days place area wifi parking gym spa bar restaurant check checkin check-in elevator elevators
shower towels towel water coffee they you him them she he it we was were very much too also always again guest guests customer customers
property building owner owners family kids husband wife mom dad mother father sister brother friend friends daughter son boyfriend
girlfriend partner group crew employees workers agents hosts clerk cleaning maid maids security guard driver drivers shuttle taxi uber
god jesus lord everybody somebody anybody nobody whoever myself yourself himself herself ourselves themselves itself what when where why
how there here then than because but however although though while since until unless before after during about above below between
into onto over under again further once more most other some such only own same so just also now even still yet already ever never
really truly quite rather pretty almost nearly barely hardly simply totally absolutely definitely probably maybe perhaps literally
basically honestly actually finally overall generally especially particularly specifically mostly mainly largely entirely
complete completely entire whole every each either neither both few several many much more less least little big small large huge
tiny long short high low old new young good bad best worst better worse great greater greatest nice fine okay ok well fun
housekeeper housekeepers receptionist receptionists waiter waitress waiters server servers barista chef porter supervisor director
representative rep attendant attendants hostess host agent agents employee employees worker workers guard guards cleaner cleaners
first second third last next another one two three four five six seven eight nine ten dear hello hi hey thanks thank please sorry
morning afternoon evening tonight today tomorrow yesterday weekend week month year holiday christmas thanksgiving easter halloween
monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september october
november december summer winter spring fall autumn city downtown midtown uptown airport beach street avenue square park station
front door doors window windows floor floors tv television wifi internet phone phones car cars bus train subway metro cab taxi
for with from into out off up down not nor yet are been being have has had having did does doing will would shall should can could
may might must let lets whom whose guys ladies gentlemen folks everyone team teams crew members member kid kids baby toddler
housekeeping checkout check-out upgrade upgrades reservation reservations booking bookings bill billing deposit refund charge charges
fee fees rate rates noise noisy smell smells air conditioning heater heat ac a/c fridge microwave minibar bar lounge club gym fitness
sauna jacuzzi hot tub tubs balcony patio terrace rooftop garden yard lot garage valet uber lyft airport shuttle shuttles website app
email emails call calls text texts message messages voicemail another anything nothing help assistance towels extra extras note notes
card cards letter gift basket directions information info advice recommendations recommendation sir maam ma'am miss madam ladies
gentlemen folks dude bro guys general assistant night day duty senior junior head chief executive regional district sales operations
resident deli cafe grill pizza pizzeria bakery diner steakhouse market store shop mall theater theatre museum tower towers plaza
center centre bridge stadium arena hospital university college school church visit visited visiting rude unprofessional
professional friendly unfriendly helpful unhelpful terrible horrible awful great amazing excellent wonderful nice bad good poor
worst lovely pleasant unpleasant courteous polite impolite dismissive incompetent attentive inattentive efficient inefficient
slow fast quick busy lazy sweet kind warm cold hot clean dirty filthy nasty disgusting gross smelly noisy quiet loud spacious
cramped comfortable uncomfortable modern dated outdated cheap expensive overpriced affordable reasonable unreasonable fabulous
fantastic perfect awesome superb decent average basic standard typical usual normal strange weird odd scary dangerous safe
secure convenient inconvenient close near far late early final previous prior recent current empty complimentary main
major minor overall total fight fights conference conferences passes pass
said says say tells tell told made make makes gave give gives went goes came come comes took take takes left leave leaves got get gets
let lets kept keep keeps put puts sent send sends met meet meets felt feel feels found find finds knew know knows thought think thinks
saw see sees heard hear hears brought bring brings bought buy buys paid sat sit sits stood stand stands ran run runs wrote write
writes read reads spoke speak speaks spent spend spends lost lose loses won win wins held hold holds built build chose choose
slept sleep sleeps began begin begins broke break breaks drove drive fell fall flew fly forgot forget hid hide hit hurt lay lied
lie rode ride rose rise sold sell shook shake shut sang sing sank sink shot shoot showed show smelled smelt threw throw understood
understand woke wake wore wear loves love likes like hates hate wants want needs need seems seem looks look feels sounds sound
works work tries try tried tells asks ask asked helps helped offers offer offered""".split())
DF_MAX = 0.005          # slot rules: a token seen in > 0.5% of the city's reviews is a word/brand/place, not a private name
DF_NER = 0.001          # NER skip: a PERSON span whose every token (as written) appears in > 0.1% of reviews (>= ~18) is a
                        # brand/common word; real names sit far lower [examples removed from the public copy].
                        # Names in staff slots are still caught by the slot rules afterwards.
DF_LOWER = 0.0005       # a capitalised token whose LOWER-CASE spelling occurs in > 0.05% of reviews is a word, not a name
                        # (such words are written lower-case by many reviewers; first names are not)
DF_MAX_SURNAME = 0.01   # looser for the token right after a [NAME] mask
_DF = None              # lower-case document frequency
_DFC = None             # case-sensitive document frequency (as written)
RX_AFTER_NAME = re.compile(r"\[NAME\]\s+([A-Z][a-z'\-]{2,})\b")     # capitalised token right after a mask
# lower-case token right after a mask that is itself followed by a Capitalised word with no punctuation between
# [example removed from the public copy]: a mis-cased surname, not a verb
RX_AFTER_NAME_LOWER = re.compile(r"\[NAME\]\s+([a-z][a-z'\-]{2,})(?=[\s?\"']+[A-Z][a-z])")
# mojibake left in the source texts (UTF-8 read as cp1252, then lossy '?' replacements) [examples removed from the
# public copy].  Readability cleanup only — the source files are untouched.
_MOJI_ANY = (r"[\u0080-¿ŒœŠšŸŽžƒˆ˜–—‘’‚“”"
             r"„†‡•…‰‹›€™ðâÃÂ?'\"]")
_MOJI_LEAD = r"[\u0080-¿™‹›Ÿƒˆ˜‚„‰ðâÃÂ]"
RX_MOJI = re.compile(_MOJI_ANY + "*" + _MOJI_LEAD + _MOJI_ANY + "*")
SUFFIX_SURNAME = ("tion", "sion", "ness", "less", "ful", "ous", "ism", "ity", "ship", "hood", "wise", "ing", "ed", "ly")


def set_corpus(texts):
    """Document frequencies (lower-case and as-written) in the current city's review corpus; gate all name rules."""
    global _DF, _DFC
    texts = list(texts); cnt, cntc = Counter(), Counter()
    for t in texts:
        toks = re.findall(r"[A-Za-z][A-Za-z'\-]{1,}", str(t))
        cntc.update(set(toks)); cnt.update(set(x.lower() for x in toks))
    _DF = {k: v / len(texts) for k, v in cnt.items()}
    _DFC = {k: v / len(texts) for k, v in cntc.items()}


def _df(tok):
    """Frequency of the token as written when capitalised (brand and place names stay frequent; first names stay rare),
    lower-case frequency otherwise."""
    if _DF is None:
        return 0.0
    return _DFC.get(tok, 0.0) if tok[:1].isupper() else _DF.get(tok.lower(), 0.0)


def _name_candidate(tok, allow_lower):
    l = tok.lower().strip("'-")
    if len(l) < 3 or not l[0].isalpha() or l in COMMON or l in NATIONALITIES or l in SENT_ADVERBS:
        return False
    if tok.isupper():                                   # acronyms / shouting, never a name slot we trust
        return False
    capitalised = tok[0].isupper()
    if not capitalised and not allow_lower:
        return False
    if any(l.endswith(s) for s in SUFFIX_ANY):          # Misinformation, assistance, kindness ...
        return False
    if not capitalised and any(l.endswith(s) for s in SUFFIX_LOWER):
        return False                                    # lower-case ordinary words (filling, rudely, manager ...)
    if _df(tok) > DF_MAX:                               # frequent in this city's corpus -> brand/place/common word
        return False
    if capitalised and _DFC is not None and _DFC.get(l, 0.0) > DF_MAX:
        return False                                    # the word is common in lower case
    return True


def _surname_candidate(tok):
    l = tok.lower().strip("'-")
    if len(l) < 3 or l in COMMON or l in NATIONALITIES or l in SENT_ADVERBS or any(l.endswith(s) for s in SUFFIX_SURNAME):
        return False
    if _df(tok) > DF_MAX_SURNAME:
        return False
    if tok[0].isupper() and _DFC is not None and _DFC.get(l, 0.0) > DF_LOWER:
        return False                                    # the word is also written in lower case -> not a surname
    return True


def _is_common_span_token(x):
    """True when the token is frequent as written AND also occurs in lower case (a word/brand NER misread as PERSON),
    or when its lower-case spelling alone is very common (wi-fi, internet) regardless of how it is capitalised here."""
    low = _DFC.get(x.lower(), 0.0)
    return (_df(x) > DF_NER and low > DF_LOWER) or low > DF_MAX


def _mask_numbers(t):
    def rep(m, sent):
        v = int(m.group(1))
        if 1900 <= v <= 2035 or RX_QTY_BEFORE.search(sent[:m.start()]):
            return m.group(0)                            # year, or a quantity/time/price context word precedes it
        return "[ROOM]"
    parts = re.split(r"((?<=[.!?])\s+)", t)
    out = []
    for p in parts:
        if RX_ROOM_CUE.search(p):
            p = RX_NUM34.sub(lambda m, _p=p: rep(m, _p), p)
        out.append(p)
    return "".join(out)


FALLBACK_LOG = []     # (token, context) pairs masked by the slot / surname rules — printed for a human spot check
NER_SKIPPED = []      # PERSON spans left unmasked because every token is frequent in the corpus (brand/word/place)


def mask(text):
    t = RX_EMOJI.sub(" ", str(text))
    t = RX_MOJI.sub(" ", t.replace("?™", "'"))
    t = RX_EMAIL.sub("[EMAIL]", t)
    t = RX_ROOM.sub("[ROOM]", t)
    t = _mask_numbers(t)
    t = RX_PHONE.sub("[PHONE]", t)
    doc = _nlp(t)
    spans = [(e.start_char, e.end_char) for e in doc.ents if e.label_ == "PERSON"]
    for s, e in sorted(spans, reverse=True):
        toks = re.findall(r"[A-Za-z][A-Za-z'\-]+", t[s:e])
        if toks and _DF is not None and all(_is_common_span_token(x) for x in toks):
            NER_SKIPPED.append(t[s:e]); continue         # WiFi / Suite / King / Holiday Inn / COVID misread as PERSON
        t = t[:s] + "[NAME]" + t[e:]
    for rx, allow_lower in NAME_SLOTS:         # layer 2(b): staff-mention slots gated by case + corpus rarity
        for _ in range(3):
            m = next((m for m in rx.finditer(t) if _name_candidate(m.group(1), allow_lower)), None)
            if m is None:
                break
            s, e = m.span(1)
            FALLBACK_LOG.append((m.group(1), t[max(0, s - 30):min(len(t), e + 30)]))
            t = t[:s] + "[NAME]" + t[e:]
    for rx in (RX_AFTER_NAME, RX_AFTER_NAME_LOWER):   # layer 2(c): rare token right after a mask = unmasked surname
        for _ in range(3):
            m = next((m for m in rx.finditer(t) if _surname_candidate(m.group(1))), None)
            if m is None:
                break
            s, e = m.span(1)
            FALLBACK_LOG.append((m.group(1), t[max(0, s - 30):min(len(t), e + 30)]))
            t = t[:s].rstrip() + t[e:]
    t = RX_INITIAL.sub("[NAME]", t)
    return re.sub(r"\s+", " ", t).strip()


def load_model(model, city):
    if model == "M6PM":
        d = E0R + os.sep + city
        merged = pd.read_csv(os.path.join(d, "dasom_sbert_polarity_merged_result.csv"), encoding="utf-8")["cluster"].values
        meta = pd.read_csv(os.path.join(d, "hotel_preprocessed.csv"), encoding="utf-8")
        emb = np.load(os.path.join(d, "sbert_embeddings_processed.npy")).astype(np.float32)
        kw = pd.read_csv(os.path.join(d, "dasom_sbert_polarity_merged_keywords.csv"), encoding="utf-8")
    else:
        d = os.path.join(U3, city, "seed42", "AF")
        merged = np.load(os.path.join(d, "dasom_sbert_uniAlpha_merged_labels.npy"))
        meta = pd.read_csv(os.path.join(E0R, city, "hotel_preprocessed.csv"), encoding="utf-8")
        emb = np.load(os.path.join(E0R, city, "sbert_embeddings_processed.npy")).astype(np.float32)
        kw = m05.extract_cluster_keywords_ctfidf(meta, merged, text_col="text_processed", top_n=15)
    assert len(merged) == len(meta) == len(emb)
    return merged, meta, emb, kw


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True); n[n == 0] = 1e-12
    return v / n


def main():
    items, auto, idx_rows = [], [], []
    for mi, model in enumerate(MODELS):
        for ci, city in enumerate(CITIES):
            merged, meta, emb, kw = load_model(model, city)
            set_corpus(meta["text"])
            E = unit(emb)
            cl_ids = sorted(np.unique(merged))
            cent = {c: unit(E[merged == c].mean(axis=0)) for c in cl_ids}
            pol_of = {c: ("positive" if c <= 5 else "negative") for c in cl_ids}
            top10 = {c: g.sort_values("rank").head(10).keyword.tolist() for c, g in kw.groupby("cluster")}
            for c in cl_ids:
                idx = np.where(merged == c)[0]
                sims_own = E[idx] @ cent[c]
                # centroid set (round-1 rule)
                cen_sel = idx[np.argsort(-sims_own)[:N_EX]]
                # boundary set: margin within same polarity group
                others = [o for o in cl_ids if o != c and pol_of[o] == pol_of[c]]
                d_own = 1 - sims_own
                d_oth = np.min(np.stack([1 - E[idx] @ cent[o] for o in others], axis=1), axis=1)
                margin = d_own - d_oth
                bnd_sel = idx[np.argsort(margin)[:N_EX]]
                # random set: independent stream, redraw on overlap with boundary
                rng = np.random.default_rng([42, ci, mi, int(c)])
                order = rng.permutation(idx)
                rnd_sel = [i for i in order if i not in set(bnd_sel)][:N_EX]
                rnd_sel = np.array(rnd_sel)
                for set_type, sel in (("centroid", cen_sel), ("random", rnd_sel), ("boundary", bnd_sel)):
                    texts_proc = meta.loc[sel, "text_processed"].fillna("").astype(str)
                    hit = float(np.mean([any(k in tp for k in top10[c]) for tp in texts_proc]))
                    auto.append({"city": city, "model": model, "cluster_id": int(c), "polarity": pol_of[c],
                                 "set_type": set_type, "n": len(sel),
                                 "mean_cos_to_centroid": round(float((E[sel] @ cent[c]).mean()), 4),
                                 "keyword_hit_rate": round(hit, 3),
                                 "mean_len_words": round(float(meta.loc[sel, "text"].astype(str).str.split().str.len().mean()), 1),
                                 "mean_margin": round(float(margin[np.isin(idx, sel)].mean()), 4)})
                    idx_rows.append({"city": city, "model": model, "cluster_id": int(c), "set_type": set_type,
                                     "row_indices": ",".join(map(str, sel.tolist()))})
                    if (set_type == "random") or (set_type == "boundary" and model == "M6PM"):
                        items.append({"model": model, "city": city, "cluster_id": int(c), "polarity": pol_of[c],
                                      "set_type": set_type, "top10_keywords": ", ".join(top10[c]),
                                      **{f"review_{k+1}": mask(meta.loc[i, "text"]) for k, i in enumerate(sel)}})
            print(f"  [{model} {city}] clusters={len(cl_ids)} items so far={len(items)}", flush=True)

    # ── blinding + item ids ──────────────────────────────────────────────────
    key_rng = np.random.default_rng(20261026)
    codes = ["A", "B"] if key_rng.random() < 0.5 else ["B", "A"]
    key = {"M6PM": codes[0], "AF": codes[1]}
    pd.DataFrame([{"model": m, "model_code": k} for m, k in key.items()]).to_csv(
        os.path.join(OUT, "E12_5_key.csv"), index=False, encoding="utf-8")
    id_rng = np.random.default_rng(777)
    ids = set()
    while len(ids) < len(items):
        ids.add(int(id_rng.integers(10_000_000, 99_999_999)))
    ids = list(ids); id_rng.shuffle(ids)
    it = pd.DataFrame(items)
    it.insert(0, "item_id", ids)
    it.insert(1, "model_code", it["model"].map(key))
    it = it.drop(columns=["model"])
    assert len(it) == 90, f"expected 90 items, got {len(it)}"
    # row order must not reveal the code (the build loop is model-major): shuffle rows with a fixed seed
    it = it.sample(frac=1, random_state=20261026).reset_index(drop=True)
    assert it.model_code.iloc[:60].nunique() == 2 and it.model_code.iloc[60:].nunique() == 2
    it.to_csv(os.path.join(OUT, "E12_5_panel_items.csv"), index=False, encoding="utf-8-sig")
    print(f"  [mask] slot/surname-rule fallbacks applied: {len(FALLBACK_LOG)} (first 40 shown for spot check)")
    for tok, ctx in FALLBACK_LOG[:40]:
        print(f"     {tok!r:14} | ...{ctx}...")
    skipped = Counter(NER_SKIPPED)
    print(f"  [mask] NER PERSON spans left unmasked as frequent words/brands: {len(NER_SKIPPED)} "
          f"(distinct {len(skipped)}): {', '.join(f'{k}x{v}' for k, v in skipped.most_common(40))}")
    pd.DataFrame(auto).to_csv(os.path.join(OUT, "E12_5_exemplar_auto.csv"), index=False, encoding="utf-8")
    pd.DataFrame(idx_rows).to_csv(os.path.join(OUT, "E12_5_exemplar_indices.csv"), index=False, encoding="utf-8")

    # ── rater orders: counterbalanced blocks, no 4+ consecutive same city or model_code ──
    block_a = it[it.set_type == "random"].item_id.tolist()        # 60 (both models)
    block_b = it[it.set_type == "boundary"].item_id.tolist()      # 30 (M6PM only)
    info = it.set_index("item_id")

    def ok_run(seq, cols):
        for col in cols:
            vals = info.loc[seq, col].tolist()
            run = 1
            for a, b in zip(vals, vals[1:]):
                run = run + 1 if a == b else 1
                if run >= 4:
                    return False
        return True

    def shuffle_block(block, rng, cols):
        for _ in range(20000):
            seq = list(rng.permutation(block))
            if ok_run(seq, cols):
                return seq
        raise RuntimeError("could not satisfy run constraint")

    # block a mixes both models -> city AND model_code runs limited; block b is M6PM-only by design
    # (30 boundary items), so only the city run limit can apply there and across the block junction.
    for r in range(1, 5):
        rng = np.random.default_rng([42, r])
        for _ in range(500):
            a = shuffle_block(block_a, rng, ("city", "model_code"))
            b = shuffle_block(block_b, rng, ("city",))
            seq = (a + b) if r in (1, 3) else (b + a)
            if ok_run(seq, ("city",)):
                break
        else:
            raise RuntimeError(f"rater {r}: junction city-run constraint not satisfied")
        assert ok_run(a, ("city", "model_code")) and ok_run(seq, ("city",))
        pd.DataFrame({"order_index": range(1, len(seq) + 1), "item_id": seq,
                      "block": ["a_main" if s in set(block_a) else "b_boundary" for s in seq]}).to_csv(
            os.path.join(OUT, f"E12_5_rater_order_r{r}.csv"), index=False, encoding="utf-8")
    print(f"[out] E12_5_panel_items.csv (90), E12_5_exemplar_auto.csv ({len(auto)}), key, 4 rater orders")
    au = pd.DataFrame(auto)
    print(au.groupby(["model", "set_type"])[["mean_cos_to_centroid", "keyword_hit_rate", "mean_len_words"]].mean().round(3).to_string())
    print("[DONE] E12-5 (steps 1-6; step 7 docx sheets await panel_sheet_template.docx)")


if __name__ == "__main__":
    main()
