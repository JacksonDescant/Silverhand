"""Conservative fact extraction from the user's explicit statements, never the AI's replies.

Unrecognized details remain searchable episodes rather than being guessed into a profile.
"""
import hashlib
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Fact:
    key: str
    text: str | None  # None retracts an existing fact


def facts_from(text: str) -> list[Fact]:
    facts = []
    text = text.replace("’", "'")
    for sentence in re.split(r"(?<=[.!?])\s+|\n|\s+(?:and|but)\s+(?=I\b|my\b)", text, flags=re.I):
        sentence = sentence.strip().rstrip(".,! ")
        if not sentence or "?" in sentence or len(sentence) > 400:
            continue
        explicit = re.match(r"^(?:please\s+)?remember\s+(?:that\s+)?(.+)$", sentence, re.I)
        claim = explicit[1] if explicit else sentence
        # Spoken corrections commonly start with a discourse marker; it is not part of the fact.
        claim = re.sub(r"^(?:actually|correction|to correct that)[,:]?\s+", "", claim, flags=re.I)
        patterns = (
            (r"(?:my name is|call me) (.{1,80})", "name", "The user's name is {}."),
            (r"I (?:now )?(?:live in|am based in|moved to) (.{1,120})", "residence", "The user lives in {}."),
            (r"I work as (.{1,120})", "occupation", "The user works as {}."),
            (r"I work at (.{1,120})", "employer", "The user works at {}."),
            (r"I (?:am|'m) studying (.{1,120})", "studies", "The user is studying {}."),
        )
        matched = False
        if re.fullmatch(r"I (?:no longer|don't|do not) live in .+", claim, re.I):
            facts.append(Fact("residence", None)); continue
        for pattern, key, template in patterns:
            match = re.fullmatch(pattern, claim, re.I)
            if match:
                # Conditional, hypothetical and past-tense claims are left as episodes.
                if re.search(r"\b(if|might|maybe|used to|would|going to)\b", claim, re.I):
                    break
                facts.append(Fact(key, template.format(match[1].strip())))
                matched = True
                break
        preference = re.fullmatch(r"I (?:really )?(like|love|enjoy|prefer|dislike|hate|don't like|do not like) (.{1,120})", claim, re.I)
        pet = re.fullmatch(r"my (cat|dog|pet)'s name is (.{1,80})", claim, re.I)
        if pet:
            facts.append(Fact("pet:" + pet[1].lower(), f"The user's {pet[1].lower()} is named {pet[2].strip()}."))
            matched = True
        if preference and not re.search(r"\b(if|might|maybe|would)\b", claim, re.I):
            subject = re.sub(r"\s+(?:anymore|now|these days)$", "", preference[2].strip(), flags=re.I)
            key = "preference:" + re.sub(r"\W+", " ", subject.casefold()).strip()
            positive = preference[1].lower() in {"like", "love", "enjoy", "prefer"}
            facts.append(Fact(key, f"The user {'likes' if positive else 'dislikes'} {subject}."))
            matched = True
        if explicit and not matched:
            digest = hashlib.sha256(claim.casefold().encode()).hexdigest()[:24]
            facts.append(Fact("note:" + digest, "The user asked to remember: " + claim))
    return facts


def forget_request(text: str) -> str | None:
    match = re.fullmatch(r"\s*(?:please\s+)?forget\s+(.+?)[.!]?\s*", text, re.I)
    if not match:
        return None
    value = match[1].casefold().strip().rstrip(".! ")
    if value in {"everything", "everything about me", "everything you remember about me", "all my memories"}:
        return "*"
    return {"my name": "name", "where i live": "residence", "my address": "residence",
            "my job": "occupation", "my employer": "employer"}.get(value, value.removeprefix("about "))
