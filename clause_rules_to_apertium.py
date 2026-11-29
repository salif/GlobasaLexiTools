"""The qgb->fra/deu/nld clause rules (verb forms), generated into the pairs' rtx files.

    python3 clause_rules_to_apertium.py            rewrite the block in the three .rtx files

The templates of these directions had no grammar; these rules give the clause its verb forms:
subject (pronoun or noun) + tense particle (none / nun / le / xa / ger) + negation (no, or le no
etc. as <neg> on the particle) + verb + pronoun object, modal + na + verb, the copula and the
imperative. The verb agrees with the subject, a pronoun object takes the object case (French: a
clitic before the verb). German/Dutch are written in Globasa order with <vmove> marks;
germanic-qgb-order.py (after the rtx) builds the verb bracket. Edit the table here, not the
generated block (between its header "Clauses with their verb forms" and "! Example rule:").
"""
import os
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "GlobasaTranslation")
TENSES = ["none", "pres", "past", "fut", "cni"]


def subj_ref(kind, k):
    """person and number of the subject: a pronoun's, or a noun phrase's (third person; its number
    comes from the NP rules: plu, numerals, multi)"""
    return (f"{k}.person", f"{k}.number") if kind == "prn" else ("p3", f"{k}.number")


# ---------------------------------------------------------------- German / Dutch
def germanic(lang):
    if lang == "deu":
        T = {"none": "pri", "pres": "pri", "past": "pii"}
        AUX = {"fut": ("werden", "vaux", "pri"), "cni": ("werden", "vaux", "pis")}
        NEG = "nicht@adv.vmove"
        OBJ = "role=dobj, case=acc"
    else:
        T = {"none": "pres", "pres": "pres", "past": "past"}
        AUX = {"fut": ("zullen", "vaux", "pres"), "cni": ("zullen", "vaux", "past")}
        NEG = "niet@adv.vmove"
        OBJ = "role=obj"

    def fin(k, t, sp, sn):
        if lang == "nld":
            if sn == "sg":
                return f'{k}[tense={t}, person={sp}, number=sg]'
            return (f'(if ({sn} = pl) [{k}[tense={t}, person="", number=pl]] '
                    f'else [{k}[tense={t}, person={sp}, number=sg]])')
        return f'{k}[tense={t}, person={sp}, number={sn}]'

    def aux_lit(lem, tag, t, sp, sn):
        """a literal auxiliary agreeing with the subject (literals take their tags in the path)"""
        if sn == "sg":
            return f"{lem}@{tag}.{t}.{sp}.sg"
        if sp == "p3":
            pl = f"{t}.pl" if lang == "nld" else f"{t}.p3.pl"
            return f"(if ({sn} = pl) [{lem}@{tag}.{pl}] else [{lem}@{tag}.{t}.p3.sg])"
        combos = [("p1", "sg"), ("p2", "sg"), ("p3", "sg"), ("p1", "pl"), ("p2", "pl")]
        out = []
        for i, (pe, nu) in enumerate(combos):
            kw = "if" if i == 0 else "elif"
            tags = f"{t}.pl" if (lang == "nld" and nu == "pl") else f"{t}.{pe}.{nu}"
            out.append(f"{kw} ({sp} = {pe} and {sn} = {nu}) [{lem}@{tag}.{tags}]")
        last = f"{t}.pl" if lang == "nld" else f"{t}.p3.pl"
        return "(" + " ".join(out) + f" else [{lem}@{tag}.{last}])"

    INF = 'tense=inf, person="", number="", move=vmove'
    rules = []
    for sk in ("prn", "n"):
        S = "prpers@prn" if sk == "prn" else "NP"
        for t in TENSES:
            for negpos in ("", "no", "noU"):
                if negpos == "noU" and t == "none":
                    continue
                for obj in (False, True):
                    pat = [S]
                    if negpos == "no" and t == "none":
                        pat.append("no@adv")
                    if negpos == "noU":
                        pat.append("no@adv")
                    if t != "none":
                        pat.append(f"u@vbpr.{t}")
                    if negpos == "no" and t != "none":
                        pat.append("no@adv")
                    pat.append("vblex")
                    if obj:
                        pat.append("prpers@prn")
                    n = len(pat)
                    iS, iV = 1, pat.index("vblex") + 1
                    iU = pat.index(f"u@vbpr.{t}") + 1 if t != "none" else None
                    sp, sn = subj_ref(sk, iS)
                    neg_always = bool(negpos)
                    negc = f"{iU}.polarity/sl = neg" if iU else None
                    def negout():
                        if neg_always:
                            return f" _ {NEG}"
                        if negc:
                            return f" (if ({negc}) [_ {NEG}])"
                        return ""
                    o = f" _ {n}[{OBJ}]" if obj else ""
                    if t in AUX:
                        lem, tag, at = AUX[t]
                        out = f"1 _ {aux_lit(lem, tag, at, sp, sn)}{o}{negout()} _ {iV}[{INF}]"
                    else:
                        out = f"1 _ {fin(iV, T[t], sp, sn)}{o}{negout()}"
                    rules.append((2 * n, " ".join(pat), out))
        # modal + na infinitive
        for neg in (False, True):
            for obj in (False, True):
                pat = [S] + (["no@adv"] if neg else []) + ["vbmod", "u@vbpr.inf", "vblex"] + (["prpers@prn"] if obj else [])
                n = len(pat)
                iM = pat.index("vbmod") + 1
                iV = pat.index("vblex") + 1
                sp, sn = subj_ref(sk, 1)
                o = f" _ {n}[{OBJ}]" if obj else ""
                ng = f" _ {NEG}" if neg else ""
                rules.append((2 * n, " ".join(pat), f"1 _ {fin(iM, T['none'], sp, sn)}{o}{ng} _ {iV}[{INF}]"))
        # copula: the negation stays with it (ist nicht gut)
        CNEG = "nicht@adv" if lang == "deu" else "niet@adv"
        for t in ("none", "past"):
            for neg in (False, True):
                pat = [S] + (["no@adv"] if neg else []) + ([f"u@vbpr.{t}"] if t != "none" else []) + ["vbser"]
                n = len(pat)
                sp, sn = subj_ref(sk, 1)
                ng = f" _ {CNEG}" if neg else ""
                rules.append((2 * n, " ".join(pat), f"1 _ {fin(n, T[t], sp, sn)}{ng}"))
    # imperative (Am yam! -> Iss! / Eet!)
    rules.append((4, "u@vbpr.imp vblex", '2[tense=imp, person="", number=sg]'))
    rules.append((6, "u@vbpr.imp vblex prpers@prn", f'2[tense=imp, person="", number=sg] _ 3[{OBJ}]'))
    return rules



ETRE = "aller venir partir arriver entrer sortir naître mourir rester tomber devenir revenir monter descendre retourner".split()


def fr_clitic(k):
    return (f"(if ({k}.person = p1 and {k}.number = sg) [me@prn.pro.p1.mf.sg] "
            f"elif ({k}.person = p2 and {k}.number = sg) [te@prn.pro.p2.mf.sg] "
            f"elif ({k}.person = p1) [nous@prn.pro.p1.mf.pl] elif ({k}.person = p2) [vous@prn.pro.p2.mf.pl] "
            f"else [le@prn.pro.p3.mf.pl])")


def fr_aux(lem, tag, sp, sn):
    if sn == "sg":
        return f"{lem}@{tag}.pri.{sp}.sg"
    if sp == "p3":
        return f"(if ({sn} = pl) [{lem}@{tag}.pri.p3.pl] else [{lem}@{tag}.pri.p3.sg])"
    combos = [("p1", "sg"), ("p2", "sg"), ("p3", "sg"), ("p1", "pl"), ("p2", "pl")]
    parts = [f"{'if' if i == 0 else 'elif'} ({sp} = {pe} and {sn} = {nu}) [{lem}@{tag}.pri.{pe}.{nu}]"
             for i, (pe, nu) in enumerate(combos)]
    return "(" + " ".join(parts) + f" else [{lem}@{tag}.pri.p3.pl])"


def fr_past(k, sp, sn, neg):
    cond = " or ".join(f'{k}.lem = "{v}"' for v in ETRE)
    pas = " _ pas@adv" if neg else ""
    num = "sg" if sn == "sg" else sn
    return (f"(if ({cond}) [{fr_aux('être', 'vbser', sp, sn)}{pas} _ {k}[tense=pp, person=\"\", gender=m, number={num}]] "
            f"else [{fr_aux('avoir', 'vbhaver', sp, sn)}{pas} _ {k}[tense=pp, person=\"\", gender=m, number=sg]])")


def expand(out):
    import re
    out = re.sub(r"OBJ\((\d+)\)", lambda m: fr_clitic(m.group(1)), out)
    out = re.sub(r"PASTNEG\((\d+), ([^,]+), ([^)]+)\)", lambda m: fr_past(m.group(1), m.group(2), m.group(3), True), out)
    out = re.sub(r"PAST\((\d+), ([^,]+), ([^)]+)\)", lambda m: fr_past(m.group(1), m.group(2), m.group(3), False), out)
    return out

# ---------------------------------------------------------------- French
def french():
    T = {"none": "pri", "pres": "pri", "fut": "fti", "cni": "cni"}
    rules = []
    for sk in ("prn", "n"):
        S = "prpers@prn" if sk == "prn" else "NP"
        for t in TENSES:
            for negpos in ("", "no", "noU"):
                if negpos == "noU" and t == "none":
                    continue
                for obj in (False, True):
                    pat = [S]
                    if negpos == "no" and t == "none":
                        pat.append("no@adv")
                    if negpos == "noU":
                        pat.append("no@adv")
                    if t != "none":
                        pat.append(f"u@vbpr.{t}")
                    if negpos == "no" and t != "none":
                        pat.append("no@adv")
                    pat.append("vblex")
                    if obj:
                        pat.append("prpers@prn")
                    n = len(pat)
                    iV = pat.index("vblex") + 1
                    iU = pat.index(f"u@vbpr.{t}") + 1 if t != "none" else None
                    sp, sn = subj_ref(sk, 1)
                    cl = f" _ OBJ({n})" if obj else ""
                    neg_always = bool(negpos)
                    negc = f"{iU}.polarity/sl = neg" if iU else None
                    if t == "past":
                        core = f"PAST({iV}, {sp}, {sn})"
                    else:
                        core = f'{iV}[tense={T[t]}, person={sp}, number={sn}, gender=""]'
                    if neg_always:
                        out = f"1 _ ne@adv{cl} _ {core} _ pas@adv" if t != "past" else f"1 _ ne@adv{cl} _ PASTNEG({iV}, {sp}, {sn})"
                    elif negc:
                        pos = f"1 _{cl.replace(' _ ', ' ', 1) if cl else ''} {core}" if False else None
                        if t == "past":
                            out = (f"(if ({negc}) [1 _ ne@adv{cl} _ PASTNEG({iV}, {sp}, {sn})] "
                                   f"else [1{cl} _ {core}])")
                        else:
                            out = (f"(if ({negc}) [1 _ ne@adv{cl} _ {core} _ pas@adv] "
                                   f"else [1{cl} _ {core}])")
                    else:
                        out = f"1{cl} _ {core}"
                    rules.append((2 * n, " ".join(pat), out))
        for neg in (False, True):
            for obj in (False, True):
                pat = [S] + (["no@adv"] if neg else []) + ["vbmod", "u@vbpr.inf", "vblex"] + (["prpers@prn"] if obj else [])
                n = len(pat)
                iM = pat.index("vbmod") + 1
                iV = pat.index("vblex") + 1
                sp, sn = subj_ref(sk, 1)
                cl = f" _ OBJ({n})" if obj else ""
                m = f'{iM}[tense=pri, person={sp}, number={sn}]'
                inf = f'{iV}[tense=inf, person="", gender="", number=""]'
                out = (f"1 _ ne@adv _ {m} _ pas@adv{cl} _ {inf}" if neg else f"1 _ {m}{cl} _ {inf}")
                rules.append((2 * n, " ".join(pat), out))
        for t in ("none", "past", "fut"):
            for neg in (False, True):
                pat = [S] + (["no@adv"] if neg else []) + ([f"u@vbpr.{t}"] if t != "none" else []) + ["vbser"]
                n = len(pat)
                sp, sn = subj_ref(sk, 1)
                tt = {"none": "pri", "past": "pii", "fut": "fti"}[t]
                v = f"{n}[tense={tt}, person={sp}, number={sn}]"
                rules.append((2 * n, " ".join(pat), f"1 _ ne@adv _ {v} _ pas@adv" if neg else f"1 _ {v}"))
    rules.append((4, "u@vbpr.imp vblex", '2[tense=imp, person=p2, number=sg, gender=""]'))
    return [(w, p, expand(o)) for w, p, o in rules]


def with_vbmod(rules):
    """vole / abil ... without na is a full verb (vole cay = want tea): the verb slot also takes vbmod"""
    out = list(rules)
    for w, pat, o in rules:
        if " vblex" in " " + pat and "vbmod" not in pat:
            out.append((w, pat.replace("vblex", "vbmod", 1), o))
    return out


def block(rules, title):
    rules = with_vbmod(rules)
    lines = ["CL -> " + "\n    | ".join(f"{w}: {pat} {{ {out} }}" for w, pat, out in rules) + "\n    ;"]
    return title + "\n".join(lines) + "\n"


TITLE = """
!---------------------------------------------------------------------------------------------
! Clauses with their verb forms (generated by GlobasaLexiTools/clause_rules_to_apertium.py: edit it there):
! subject (pronoun or noun) + tense particle (none / nun / le / xa / ger) + negation (no, or le no
! etc. as <neg>) + verb + pronoun object; modal + na + verb; the copula; the imperative (Am V!).
! The verb agrees with the subject; a pronoun object takes the object case.
"""
GERMANIC = """! German/Dutch: written in Globasa order; germanic-qgb-order.py (after this rtx) builds the verb
! bracket from the <vmove> marks: the infinitive (and the verbal nicht/niet) to the clause end, the
! finite verb to the end of a subordinate clause and before the subject after a fronted adverbial.
!---------------------------------------------------------------------------------------------
"""
FRENCH = """! French: ne ... pas around the finite verb (the auxiliary in the passé composé), the pronoun
! object as a clitic before it; future and conditional are the simple forms.
!---------------------------------------------------------------------------------------------
"""

def strip_old(s):
    """remove the generated block: from the dashes line before its own header to the example rule"""
    h = s.find("! Clauses with their verb forms")
    if h < 0:
        return s
    i = s.rfind("!----", 0, h)
    j = s.index("! Example rule:", i)
    return s[:i].rstrip("\n") + "\n\n" + s[j:]


if __name__ == "__main__":
    for lang in ("deu", "nld"):
        p = f"{ROOT}/apertium-qgb-{lang}/apertium-qgb-{lang}.qgb-{lang}.rtx"
        s = strip_old(open(p, encoding="utf-8").read())
        s = s.replace("! Example rule:", block(germanic(lang), TITLE + GERMANIC) + "\n! Example rule:", 1)
        open(p, "w", encoding="utf-8").write(s)
        print(lang, len(germanic(lang)), "rules")
    p = f"{ROOT}/apertium-qgb-fra/apertium-qgb-fra.qgb-fra.rtx"
    s = strip_old(open(p, encoding="utf-8").read())
    s = s.replace("! Example rule:", block(french(), TITLE + FRENCH) + "\n! Example rule:", 1)
    open(p, "w", encoding="utf-8").write(s)
    print("fra", len(french()), "rules")
