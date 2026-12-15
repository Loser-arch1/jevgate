"""CPU-only classifiers for the decision backend protocol."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from math import fsum, log, sqrt
import re

from jevgate.primitives import DecisionKind, DecisionRequest


_TEXT_PARTS = re.compile(r"[a-z]+|[\u3400-\u9fff]+")
_NUMBER = re.compile(r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?")


def _text_features(text: str) -> Counter[str]:
    tokens: Counter[str] = Counter()
    for part in _TEXT_PARTS.findall(text.casefold()):
        if part.isascii() or len(part) == 1:
            tokens[part] += 1
        else:
            tokens.update(part[index:index + 2] for index in range(len(part) - 1))
    return tokens


def _numbers(text: str) -> set[Decimal]:
    return {Decimal(token.replace(",", "")) for token in _NUMBER.findall(text)}


def _features(text: str, evidence: str | None) -> Counter[str]:
    features = _text_features(text)
    if evidence is None:
        return features

    evidence_tokens = _text_features(evidence)
    for token in tuple(features):
        relation = "match" if token in evidence_tokens else "missing"
        features[f"evidence:{relation}:{token}"] += 1

    claimed = _numbers(text)
    if claimed:
        feature = "numbers:supported" if claimed <= _numbers(evidence) else "numbers:missing"
        features[feature] += 1
    return features


@dataclass(frozen=True)
class TrainingExample:
    kind: DecisionKind
    text: str
    label: str
    evidence: str | None = None


@dataclass(frozen=True)
class _LabelModel:
    log_prior: float
    log_likelihoods: dict[str, float]
    unseen_log_likelihood: float


class LocalDiscriminativeBackend:
    """Train a multinomial naive Bayes classifier per decision kind."""

    def __init__(self, examples: Iterable[TrainingExample]) -> None:
        counts: dict[DecisionKind, Counter[str]] = defaultdict(Counter)
        features: dict[tuple[DecisionKind, str], Counter[str]] = defaultdict(Counter)
        vocabulary: dict[DecisionKind, set[str]] = defaultdict(set)
        for example in examples:
            if not example.text.strip() or not example.label.strip():
                raise ValueError("Training text and label must not be empty.")
            row_features = _features(example.text, example.evidence)
            counts[example.kind][example.label] += 1
            features[example.kind, example.label].update(row_features)
            vocabulary[example.kind].update(row_features)

        if not counts:
            raise ValueError("At least one training example is required.")

        self._vocabulary = dict(vocabulary)
        self._models: dict[DecisionKind, dict[str, _LabelModel]] = {}
        for kind, label_counts in counts.items():
            models = {}
            for label, count in label_counts.items():
                tokens = features[kind, label]
                denominator = tokens.total() + max(1, len(vocabulary[kind]))
                models[label] = _LabelModel(
                    log_prior=log(count / label_counts.total()),
                    log_likelihoods={
                        token: log((frequency + 1) / denominator)
                        for token, frequency in tokens.items()
                    },
                    unseen_log_likelihood=log(1 / denominator),
                )
            self._models[kind] = models

    def predict_logits(self, request: DecisionRequest) -> dict[str, float]:
        models = self._models.get(request.kind, {})
        missing = set(request.labels) - models.keys()
        if missing:
            raise ValueError(f"Untrained {request.kind.value} labels: {', '.join(sorted(missing))}")

        vocabulary = self._vocabulary[request.kind]
        tokens = {
            token: count
            for token, count in _features(request.text, request.evidence).items()
            if token in vocabulary
        }
        logits = {}
        for label in request.labels:
            model = models[label]
            logits[label] = model.log_prior + sum(
                count * model.log_likelihoods.get(token, model.unseen_log_likelihood)
                for token, count in tokens.items()
            )
        return logits


def _unit_tfidf(counts: Counter[str], idf: dict[str, float]) -> dict[str, float]:
    weights = {term: (1 + log(count)) * idf[term] for term, count in counts.items() if term in idf}
    norm = sqrt(fsum(weight * weight for weight in weights.values()))
    return {term: weight / norm for term, weight in weights.items()} if norm else {}


class SemanticRouterBackend:
    """Compare sparse TF-IDF vectors with labeled examples using cosine similarity."""

    def __init__(self, examples: Iterable[TrainingExample]) -> None:
        documents: dict[DecisionKind, list[tuple[str, Counter[str]]]] = defaultdict(list)
        for example in examples:
            if not example.text.strip() or not example.label.strip():
                raise ValueError("Training text and label must not be empty.")
            documents[example.kind].append((example.label, _features(example.text, example.evidence)))
        if not documents:
            raise ValueError("At least one training example is required.")

        self._idf: dict[DecisionKind, dict[str, float]] = {}
        self._examples: dict[DecisionKind, dict[str, list[dict[str, float]]]] = {}
        for kind, rows in documents.items():
            document_frequency: Counter[str] = Counter()
            for _, features in rows:
                document_frequency.update(features.keys())
            idf = {term: 1 + log((len(rows) + 1) / (count + 1)) for term, count in document_frequency.items()}
            by_label: dict[str, list[dict[str, float]]] = defaultdict(list)
            for label, features in rows:
                by_label[label].append(_unit_tfidf(features, idf))
            self._idf[kind] = idf
            self._examples[kind] = dict(by_label)

    def predict_logits(self, request: DecisionRequest) -> dict[str, float]:
        examples = self._examples.get(request.kind, {})
        missing = set(request.labels) - examples.keys()
        if missing:
            raise ValueError(f"Untrained {request.kind.value} labels: {', '.join(sorted(missing))}")
        query = _unit_tfidf(_features(request.text, request.evidence), self._idf[request.kind])
        if not query:
            return dict.fromkeys(request.labels, 0.0)

        logits = {}
        for label in request.labels:
            nearest = max(
                sum(weight * query.get(term, 0.0) for term, weight in document.items())
                for document in examples[label]
            )
            # Scale the cosine margin before the common softmax; this is not fitted calibration.
            logits[label] = 6.0 * nearest
        return logits
