"""The tools the concept search agent calls to explore the vocabularies.

- **Semantic search** over the vector index (ChromaDB or Pinecone) of a retriever, filtered by domain and
  vocabulary.
- **Lexical search**: concept names and synonyms containing every word of a query, in
  the local vocabulary database (``.aatm/omop.db``).
- **Code lookup**: a code in any vocabulary, with the standard concepts it maps to.
- **Concept details**: domain, standard status, synonyms, "Maps to" and, for LOINC,
  the axes of the code (component, property, time, system, scale, method).
- **Hierarchy**: the direct parents or children of a standard concept.

Every tool except concept details only returns standard concepts within the search
scope (domain and vocabularies), so whatever the agent picks from its results is a
valid answer.

**Source vocabularies.** With ``standard=False`` the tools return the valid concepts of
the given vocabularies instead, standard or not, e.g. ICD-10-CM codes for a
``*_source_concept_id`` column or a billing extract. Semantic search then returns the
in-scope concepts whose names were indexed (``aatm init`` indexes the names of
non-standard concepts that map to a standard one), then those that map to the standard
concepts it retrieves; hierarchy follows the vocabularies' own "Is a" and "Subsumes"
relationships.

**Incomplete lists.** Lexical search and hierarchy return a `CandidateList`, whose
``total`` says how many concepts there are when the list is cut off. ``offset`` reads
the rest of a hierarchy.

**Limiting the tools.** ``enabled_actions`` keeps only some of the tools, e.g. for an
ablation, and ``show_mappings=False`` hides mappings from what they return. Hiding is
not removing: source names in the index still affect which concepts are found. To take
mappings, names or concepts out of the data, build a vocabulary view
(`aatm.vocabulary_views`).
"""

from pathlib import Path
from typing import Any, Iterable, Literal, Optional, Sequence

from pydantic import BaseModel

from aatm.omop.coding import retriever_filter
from aatm.omop.vocabulary import DEFAULT_VOCABULARY_DB, Concept, SqliteConceptLookup

# LOINC "Has <axis>" relationships, in the order of a LOINC name.
LOINC_AXES = {
    "Has component": "component",
    "Has property": "property",
    "Has time aspect": "time",
    "Has system": "system",
    "Has scale type": "scale",
    "Has method": "method",
}


class Candidate(BaseModel):
    """A concept returned by a tool.

    Attributes:
        concept_id: The concept's id.
        concept_name: Its name.
        vocabulary_id: Its vocabulary.
        concept_code: Its code in that vocabulary.
        domain_id: Its domain.
        standard: Whether it is a standard concept.
        matched: The indexed text that matched a semantic search, when it is not the
            concept name (a synonym, or the name of a concept that maps to it).
    """

    concept_id: int
    concept_name: str
    vocabulary_id: str
    concept_code: str
    domain_id: str
    standard: Optional[bool] = None
    matched: Optional[str] = None

    @classmethod
    def from_concept(cls, concept: Concept) -> "Candidate":
        return cls(
            concept_id=concept.concept_id,
            concept_name=concept.concept_name,
            vocabulary_id=concept.vocabulary_id,
            concept_code=concept.concept_code,
            domain_id=concept.domain_id,
            standard=concept.is_standard,
        )

    def line(self) -> str:
        """One line for the agent's prompt."""
        text = (
            f"{self.concept_id} | {self.vocabulary_id} {self.concept_code} | "
            f"{self.concept_name} | {self.domain_id}"
        )
        if self.standard is False:
            text += " | non-standard"
        if self.matched and self.matched.casefold() != self.concept_name.casefold():
            text += f" | matched: {self.matched!r}"
        return text

    def short(self) -> str:
        """``id name``, for traces."""
        return f"{self.concept_id} {self.concept_name}"


class CandidateList(list[Candidate]):
    """A list of candidates that knows how many there were before it was cut off.

    Attributes:
        total: How many concepts matched, those left out included.
        offset: How many of them were skipped before the first one in the list.
        pageable: Whether the tool takes an ``offset`` to read the others.
    """

    def __init__(
        self,
        candidates: Iterable[Candidate] = (),
        total: Optional[int] = None,
        offset: int = 0,
        pageable: bool = False,
    ):
        super().__init__(candidates)
        self.total = offset + len(self) if total is None else total
        self.offset = offset
        self.pageable = pageable

    @property
    def complete(self) -> bool:
        """Whether the list holds every concept that matched."""
        return len(self) == self.total


class VocabularySearch(SqliteConceptLookup):
    """Searches in the SQLite vocabulary database built by ``aatm init``.

    Lookups by id or code, relationships and the hierarchy use the indexes
    ``aatm init`` creates (`aatm.omop.vocabulary.VOCABULARY_INDEXES`); searches by
    name scan the concept and synonym tables.
    """

    def __init__(self, path: str | Path = DEFAULT_VOCABULARY_DB):
        super().__init__(path)

    @staticmethod
    def _scope_sql(
        domain: Optional[str],
        vocabularies: Optional[Sequence[str]],
        alias: str = "c",
        standard: bool = True,
    ) -> tuple[str, list]:
        _check_scope(vocabularies, standard)
        sql = f" AND {alias}.invalid_reason IS NULL"
        if standard:
            sql += f" AND {alias}.standard_concept = 'S'"
        params: list = []
        if domain is not None:
            sql += f" AND {alias}.domain_id = ?"
            params.append(domain)
        if vocabularies:
            sql += (
                f" AND {alias}.vocabulary_id IN ({','.join('?' * len(vocabularies))})"
            )
            params.extend(vocabularies)
        return sql, params

    def search_names(
        self,
        query: str,
        domain: Optional[str] = None,
        vocabularies: Optional[Sequence[str]] = None,
        limit: int = 20,
        standard: bool = True,
    ) -> CandidateList:
        """Concepts whose name or a synonym contains every word of `query`.

        Standard concepts only, unless `standard` is ``False`` (see the module).

        Ranked by: exact name, name starting with the query, then shorter names, which
        are usually the more general concepts. At most `limit`: the list's ``total``
        is the number of concepts found.
        """
        words = [w for w in query.casefold().split() if w]
        if not words:
            return CandidateList()
        scope, scope_params = self._scope_sql(domain, vocabularies, standard=standard)
        like = " AND ".join("lower({col}) LIKE ?" for _ in words)
        like_params = [f"%{w}%" for w in words]
        rows = self._query(
            "SELECT c.concept_id, c.concept_name, c.domain_id, c.vocabulary_id, "
            "c.concept_code, c.standard_concept, c.invalid_reason, c.concept_name "
            f"FROM concept c WHERE {like.format(col='c.concept_name')}{scope} "
            "UNION "
            "SELECT c.concept_id, c.concept_name, c.domain_id, c.vocabulary_id, "
            "c.concept_code, c.standard_concept, c.invalid_reason, s.concept_synonym_name "
            "FROM concept_synonym s JOIN concept c ON c.concept_id = s.concept_id "
            f"WHERE {like.format(col='s.concept_synonym_name')}{scope}",
            [*like_params, *scope_params, *like_params, *scope_params],
        )
        q = query.casefold().strip()
        best: dict[int, tuple[tuple, Candidate]] = {}
        for row in rows:
            candidate = Candidate.from_concept(self._concept(row[:7]))
            matched = row[7] or candidate.concept_name
            candidate.matched = matched
            m = matched.casefold()
            rank = (0 if m == q else 1 if m.startswith(q) else 2, len(m), m)
            current = best.get(candidate.concept_id)
            if current is None or rank < current[0]:
                best[candidate.concept_id] = (rank, candidate)
        ordered = sorted(best.values(), key=lambda item: item[0])
        return CandidateList(
            (candidate for _, candidate in ordered[:limit]), total=len(ordered)
        )

    def search_code(self, code: str, valid_only: bool = False) -> list[Candidate]:
        """Concepts of any vocabulary whose code is `code`, ignoring case.

        Invalid concepts too, unless `valid_only`: a deprecated code can still map
        to a standard concept.
        """
        code = code.strip()
        if not code:
            return []
        rows = self._query(
            "SELECT concept_id, concept_name, domain_id, vocabulary_id, concept_code, "
            "standard_concept, invalid_reason FROM concept "
            "WHERE lower(concept_code) = ?"
            + (" AND invalid_reason IS NULL" if valid_only else ""),
            [code.lower()],
        )
        return [Candidate.from_concept(self._concept(row)) for row in rows]

    def relationships(self, concept_id: int) -> list[tuple[str, int]]:
        """Valid ``(relationship_id, concept_id_2)`` pairs of a concept."""
        rows = self._query(
            "SELECT relationship_id, concept_id_2 FROM concept_relationship "
            "WHERE concept_id_1 = ? AND invalid_reason IS NULL",
            [str(concept_id)],
        )
        return [(rel, int(target)) for rel, target in rows]

    def synonyms(self, concept_id: int, limit: int = 10) -> list[str]:
        rows = self._query(
            "SELECT concept_synonym_name FROM concept_synonym WHERE concept_id = ?",
            [str(concept_id)],
        )
        return sorted({r[0] for r in rows if r[0]})[:limit]

    def mapped_from(
        self,
        concept_ids: Sequence[int],
        domain: Optional[str],
        vocabularies: Sequence[str],
    ) -> list[Candidate]:
        """Concepts of `vocabularies` that map to any of `concept_ids` ("Maps to").

        In the order of `concept_ids`, then by code.
        """
        if not concept_ids:
            return []
        scope, scope_params = self._scope_sql(domain, vocabularies, standard=False)
        ids = [str(i) for i in concept_ids]
        marks = ",".join("?" * len(ids))
        rows = self._query(
            "SELECT r.concept_id_1, c.concept_id, c.concept_name, c.domain_id, "
            "c.vocabulary_id, c.concept_code, c.standard_concept, c.invalid_reason "
            "FROM concept_relationship r JOIN concept c ON c.concept_id = r.concept_id_2 "
            f"WHERE r.concept_id_1 IN ({marks}) AND r.relationship_id = 'Mapped from' "
            f"AND r.invalid_reason IS NULL{scope}",
            [*ids, *scope_params],
        )
        rank = {i: n for n, i in enumerate(ids)}
        rows.sort(key=lambda row: (rank[str(row[0])], row[5]))
        return [Candidate.from_concept(self._concept(row[1:])) for row in rows]

    def neighbours(
        self,
        concept_id: int,
        direction: Literal["parents", "children"],
        domain: Optional[str] = None,
        vocabularies: Optional[Sequence[str]] = None,
        limit: int = 25,
        standard: bool = True,
        offset: int = 0,
    ) -> CandidateList:
        """Direct parents or children of a concept.

        Of a standard concept, from ``concept_ancestor``. With `standard` ``False``,
        from the "Is a" (parents) and "Subsumes" (children) relationships, which
        source vocabularies such as ICD-10-CM have but ``concept_ancestor`` leaves out.

        Ordered by the length of the name, then by name and id, so pages are stable.
        Returns `limit` concepts after the first `offset`; the list's ``total`` is the
        number of parents or children in scope.

        Raises:
            ValueError: If `offset` is negative.
        """
        if offset < 0:
            raise ValueError(f"offset must be 0 or more, got {offset}")
        scope, scope_params = self._scope_sql(domain, vocabularies, standard=standard)
        if standard:
            this, other = (
                ("descendant", "ancestor")
                if direction == "parents"
                else ("ancestor", "descendant")
            )
            source = (
                f"FROM concept_ancestor a JOIN concept c ON c.concept_id = a.{other}_concept_id "
                f"WHERE a.{this}_concept_id = ? AND a.min_levels_of_separation = '1'"
            )
        else:
            relationship = "Is a" if direction == "parents" else "Subsumes"
            source = (
                "FROM concept_relationship r JOIN concept c ON c.concept_id = r.concept_id_2 "
                f"WHERE r.concept_id_1 = ? AND r.relationship_id = '{relationship}' "
                "AND r.invalid_reason IS NULL"
            )
        rows = self._query(
            "SELECT c.concept_id, c.concept_name, c.domain_id, c.vocabulary_id, "
            f"c.concept_code, c.standard_concept, c.invalid_reason {source}{scope}",
            [str(concept_id), *scope_params],
        )
        # One each: a relationship can be recorded twice, with other dates.
        unique = {
            c.concept_id: c
            for c in (Candidate.from_concept(self._concept(row)) for row in rows)
        }
        candidates = sorted(
            unique.values(),
            key=lambda c: (len(c.concept_name), c.concept_name, c.concept_id),
        )
        return CandidateList(
            candidates[offset : offset + limit],
            total=len(candidates),
            offset=offset,
            pageable=True,
        )


def _expression_candidate(expression: Any) -> Optional[Candidate]:
    """A `Candidate` from a retrieved expression (`RetrievedExpressionMetadata`)."""
    if not expression.std_concept_id:
        return None
    vocabulary = getattr(
        expression.std_vocabulary_id, "value", expression.std_vocabulary_id
    )
    return Candidate(
        concept_id=int(expression.std_concept_id),
        concept_name=expression.std_concept_name or "",
        vocabulary_id=vocabulary or "",
        concept_code=expression.std_vocabulary_code or "",
        domain_id=expression.std_domain_id or "",
        standard=True,
        matched=expression.expression,
    )


def candidates_from_expressions(
    expressions: Sequence[Any], show_mappings: bool = True
) -> list[Candidate]:
    """Retrieved expressions as candidates, one per standard concept, in rank order.

    Without `show_mappings`, ``matched`` is empty for the name of another concept,
    one that maps to the candidate.
    """
    seen: dict[int, Candidate] = {}
    for expression in expressions:
        candidate = _expression_candidate(expression)
        if candidate is not None and candidate.concept_id not in seen:
            if not show_mappings and (
                str(expression.expression_concept_id) != str(candidate.concept_id)
            ):
                candidate.matched = None
            seen[candidate.concept_id] = candidate
    return list(seen.values())


ACTIONS = (
    "semantic_search",
    "lexical_search",
    "code_lookup",
    "concept_details",
    "hierarchy",
)
"""The tools of `ConceptSearchTools`, by the name of their method."""


class ConceptSearchTools:
    """The agent's tools over a retriever and a vocabulary database.

    Args:
        retriever: A retriever with a ``retrieve(queries, where=..., top_k=...)``
            method, such as `aatm.retrievers.ChromaDBRetriever` or
            `aatm.retrievers.PineconeRetriever`, for semantic search.
        vocabulary: The vocabulary database, as a path or a `VocabularySearch`, for
            lexical search, code lookup, concept details and hierarchy. ``None``
            leaves only semantic search.
        top_k: Number of results per search.
        enabled_actions: The tools to keep, e.g. ``["lexical_search", "hierarchy"]``
            (see `ACTIONS`). The others are left out of the agent's prompt and
            refused when called. ``None`` keeps every tool the retriever and the
            vocabulary allow.
        show_mappings: ``False`` hides the mappings between concepts: concept
            details leave out "Maps to", a code lookup returns only the concepts
            with that code, and ``matched`` is empty when the text that matched is
            the name of another concept. This only hides text: if source names are
            in the index, they still affect which concepts are found. Vocabulary
            views remove them (see `aatm.vocabulary_views`).

    Raises:
        ValueError: Without a retriever and a vocabulary, or if `enabled_actions`
            has an unknown tool or one that needs the missing one.
    """

    def __init__(
        self,
        retriever: Any = None,
        vocabulary: VocabularySearch | str | Path | None = None,
        top_k: int = 10,
        enabled_actions: Optional[Sequence[str]] = None,
        show_mappings: bool = True,
    ):
        if retriever is None and vocabulary is None:
            raise ValueError(
                "The concept search needs a retriever, a vocabulary, or both"
            )
        self.retriever = retriever
        self.vocabulary = (
            VocabularySearch(vocabulary)
            if isinstance(vocabulary, (str, Path))
            else vocabulary
        )
        self.top_k = top_k
        self.show_mappings = show_mappings
        self.enabled_actions: Optional[list[str]] = None
        if enabled_actions is not None:
            if isinstance(enabled_actions, str):
                raise ValueError("enabled_actions must be a list of tool names")
            for action in enabled_actions:
                if action not in ACTIONS:
                    raise ValueError(
                        f"Unknown action {action!r}. Use some of: {', '.join(ACTIONS)}"
                    )
                if action not in self.actions:
                    needs = "retriever" if action == "semantic_search" else "vocabulary"
                    raise ValueError(f"The action {action!r} needs a {needs}")
            self.enabled_actions = [a for a in ACTIONS if a in enabled_actions]

    @property
    def actions(self) -> list[str]:
        """The tools available with this configuration."""
        actions = []
        if self.retriever is not None:
            actions.append("semantic_search")
        if self.vocabulary is not None:
            actions += ["lexical_search", "code_lookup", "concept_details", "hierarchy"]
        if self.enabled_actions is not None:
            actions = [a for a in actions if a in self.enabled_actions]
        return actions

    def _check_enabled(self, action: str) -> None:
        if self.enabled_actions is not None and action not in self.enabled_actions:
            raise ValueError(
                f"{action} is not enabled. Enabled: {self.enabled_actions}"
            )

    def semantic_search(
        self,
        query: str,
        domain: Optional[str] = None,
        vocabularies: Optional[Sequence[str]] = None,
        top_k: Optional[int] = None,
        standard: bool = True,
    ) -> list[Candidate]:
        self._check_enabled("semantic_search")
        if self.retriever is None:
            raise ValueError("semantic_search needs a retriever")
        k = top_k or self.top_k
        if not standard:
            return self._semantic_search_source(query, domain, vocabularies, k)
        # Several indexed expressions (synonyms) can point to the same concept:
        # retrieve more to return about k distinct concepts.
        results = self.retriever.retrieve(
            [query], where=retriever_filter(domain, vocabularies), top_k=k * 2
        )
        return candidates_from_expressions(results.results[0], self.show_mappings)[:k]

    def _semantic_search_source(
        self,
        query: str,
        domain: Optional[str],
        vocabularies: Optional[Sequence[str]],
        k: int,
    ) -> list[Candidate]:
        """Semantic search for concepts of source vocabularies (``standard=False``).

        The index records each name's own vocabulary and domain
        (``expression_vocabulary_id``, ``expression_domain_id``): the search is
        filtered on them, so it returns in-scope concepts ranked by their own names.

        An index built before they were recorded has no row that matches the filter.
        It is then searched unfiltered, for more results: indexed names of in-scope
        concepts come first, then the in-scope concepts that map to the standard
        concepts retrieved.
        """
        _check_scope(vocabularies, standard=False)
        assert vocabularies and self.retriever is not None
        if self.vocabulary is None:
            raise ValueError(
                "semantic_search of source vocabularies needs the vocabulary database"
            )
        expressions = self.retriever.retrieve(
            [query], where=source_filter(domain, vocabularies), top_k=k * 2
        ).results[0]
        if expressions:
            return self._named_candidates(expressions, domain, vocabularies)[:k]
        return self._semantic_search_source_unfiltered(query, domain, vocabularies, k)

    def _named_candidates(
        self,
        expressions: Sequence[Any],
        domain: Optional[str],
        vocabularies: Sequence[str],
    ) -> list[Candidate]:
        """The in-scope concepts whose names were retrieved, one each, in rank order."""
        assert self.vocabulary is not None
        named = self.vocabulary.by_id(
            int(e.expression_concept_id) for e in expressions if e.expression_concept_id
        )
        found: dict[int, Candidate] = {}
        for e in expressions:
            concept = (
                named.get(int(e.expression_concept_id))
                if e.expression_concept_id
                else None
            )
            if concept is not None and in_scope(
                concept, domain, vocabularies, standard=False
            ):
                candidate = Candidate.from_concept(concept)
                candidate.matched = e.expression
                found.setdefault(candidate.concept_id, candidate)
        return list(found.values())

    def _semantic_search_source_unfiltered(
        self,
        query: str,
        domain: Optional[str],
        vocabularies: Sequence[str],
        k: int,
    ) -> list[Candidate]:
        """`_semantic_search_source` on an index without ``expression_vocabulary_id``."""
        assert self.vocabulary is not None and self.retriever is not None
        expressions = self.retriever.retrieve([query], where=None, top_k=k * 5)
        expressions = expressions.results[0]
        found = {
            c.concept_id: c
            for c in self._named_candidates(expressions, domain, vocabularies)
        }
        if len(found) < k:
            standard_ids = list(
                dict.fromkeys(
                    int(e.std_concept_id) for e in expressions if e.std_concept_id
                )
            )
            for candidate in self.vocabulary.mapped_from(
                standard_ids[:k], domain, vocabularies
            ):
                found.setdefault(candidate.concept_id, candidate)
        return list(found.values())[:k]

    def lexical_search(
        self,
        query: str,
        domain: Optional[str] = None,
        vocabularies: Optional[Sequence[str]] = None,
        top_k: Optional[int] = None,
        standard: bool = True,
    ) -> CandidateList:
        """Concepts with a name containing every word of `query`, at most `top_k`."""
        self._check_enabled("lexical_search")
        assert self.vocabulary is not None
        return self.vocabulary.search_names(
            query, domain, vocabularies, limit=top_k or self.top_k, standard=standard
        )

    def code_lookup(
        self,
        code: str,
        domain: Optional[str] = None,
        vocabularies: Optional[Sequence[str]] = None,
        standard: bool = True,
    ) -> list[Candidate]:
        """The concepts with this code, and the in-scope standard concepts they map to.

        With `standard` ``False``, the valid in-scope concepts with this code. Without
        ``show_mappings``, only the concepts with this code either way.
        """
        self._check_enabled("code_lookup")
        assert self.vocabulary is not None
        found = self.vocabulary.search_code(code, valid_only=not standard)
        if not standard:
            return [
                c for c in found if in_scope(c, domain, vocabularies, standard=False)
            ]
        maps_to = (
            self.vocabulary.maps_to(c.concept_id for c in found if not c.standard)
            if self.show_mappings
            else {}
        )
        targets = self.vocabulary.by_id({t for ts in maps_to.values() for t in ts})
        results: list[Candidate] = []
        for candidate in found:
            results.append(candidate)
            for target_id in maps_to.get(candidate.concept_id, []):
                target = targets.get(target_id)
                if target is not None:
                    mapped = Candidate.from_concept(target)
                    mapped.matched = (
                        f"maps from {candidate.vocabulary_id} {candidate.concept_code}"
                    )
                    results.append(mapped)
        return [
            c for c in results if not c.standard or in_scope(c, domain, vocabularies)
        ]

    def concept_details(self, concept_id: int) -> str:
        self._check_enabled("concept_details")
        assert self.vocabulary is not None
        concept = self.vocabulary.by_id([concept_id]).get(concept_id)
        if concept is None:
            return f"No concept with id {concept_id}."
        lines = [
            f"concept_id: {concept.concept_id}",
            f"name: {concept.concept_name}",
            f"vocabulary: {concept.vocabulary_id} {concept.concept_code}",
            f"domain: {concept.domain_id}",
            f"standard: {'yes' if concept.is_standard else 'no'}",
        ]
        if concept.invalid_reason:
            lines.append(f"invalid_reason: {concept.invalid_reason}")
        synonyms = self.vocabulary.synonyms(concept_id)
        if synonyms:
            lines.append(f"synonyms: {'; '.join(synonyms)}")
        relationships = self.vocabulary.relationships(concept_id)
        related_ids = {
            target
            for rel, target in relationships
            if rel in LOINC_AXES or (rel == "Maps to" and self.show_mappings)
        }
        names = self.vocabulary.by_id(related_ids)
        axes = {
            LOINC_AXES[rel]: names[target].concept_name
            for rel, target in relationships
            if rel in LOINC_AXES and target in names
        }
        if axes:
            lines.append(
                "LOINC axes: "
                + "; ".join(
                    f"{axis}={axes[axis]}"
                    for axis in LOINC_AXES.values()
                    if axis in axes
                )
            )
        maps_to = [
            names[target]
            for rel, target in relationships
            if self.show_mappings
            and rel == "Maps to"
            and target in names
            and target != concept_id
        ]
        for target in maps_to:
            lines.append(f"maps to: {Candidate.from_concept(target).line()}")
        return "\n".join(lines)

    def hierarchy(
        self,
        concept_id: int,
        direction: Literal["parents", "children"],
        domain: Optional[str] = None,
        vocabularies: Optional[Sequence[str]] = None,
        top_k: Optional[int] = None,
        standard: bool = True,
        offset: int = 0,
    ) -> CandidateList:
        """The direct parents or children of a concept, at most twice `top_k`.

        `offset` skips the first ones, to read the rest of a list that was cut off.
        """
        self._check_enabled("hierarchy")
        assert self.vocabulary is not None
        return self.vocabulary.neighbours(
            concept_id,
            direction,
            domain,
            vocabularies,
            limit=(top_k or self.top_k) * 2,
            standard=standard,
            offset=offset,
        )


def source_filter(domain: Optional[str], vocabularies: Sequence[str]) -> dict[str, Any]:
    """The retriever filter on the vocabulary and domain of the indexed names themselves."""
    condition: dict[str, Any] = {
        "expression_vocabulary_id": {"$in": list(vocabularies)}
    }
    if domain is None:
        return condition
    return {"$and": [condition, {"expression_domain_id": domain}]}


def _check_scope(vocabularies: Optional[Sequence[str]], standard: bool) -> None:
    if not standard and not vocabularies:
        raise ValueError(
            "A search of non-standard concepts needs vocabularies, e.g. ['ICD10CM']"
        )


def in_scope(
    candidate: Candidate | Concept,
    domain: Optional[str],
    vocabularies: Optional[Sequence[str]],
    standard: bool = True,
) -> bool:
    """Whether a concept is a valid concept of the domain and vocabularies.

    A standard concept, unless `standard` is ``False``: then any valid concept of
    `vocabularies` (see the module).
    """
    _check_scope(vocabularies, standard)
    is_standard = (
        candidate.is_standard
        if isinstance(candidate, Concept)
        else bool(candidate.standard)
    )
    if standard and not is_standard:
        return False
    if isinstance(candidate, Concept) and candidate.invalid_reason:
        return False
    if domain is not None and candidate.domain_id != domain:
        return False
    if vocabularies and candidate.vocabulary_id not in vocabularies:
        return False
    return True
