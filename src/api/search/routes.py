import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from src.api.clients.models import ClientOutput
from src.api.dependencies import get_search_service
from src.api.documents.models import DocumentOutput
from src.api.search.models import (
    ClientSearchResult,
    DocumentSearchResult,
    ScoreDetailsOutput,
    SearchResult,
)
from src.models.search import ClientMatch, SearchMatch, SearchType
from src.services.search.service import SearchService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/search", tags=["search"])


def _to_result(match: SearchMatch) -> SearchResult:
    if isinstance(match, ClientMatch):
        return ClientSearchResult(
            score=match.score,
            matched_fields=match.matched_fields,
            client=ClientOutput.model_validate(match.client),
        )
    return DocumentSearchResult(
        score=match.score,
        score_details=ScoreDetailsOutput(
            semantic=match.details.semantic,
            keyword=match.details.keyword,
            synonyms=match.details.synonyms,
        ),
        matched_terms=match.matched_terms,
        passage=match.passage,
        document=DocumentOutput.model_validate(match.document),
    )


@router.get("", summary="Search clients and documents")
def search(
    service: Annotated[SearchService, Depends(get_search_service)],
    q: Annotated[
        str,
        Query(
            min_length=1,
            max_length=500,
            pattern=r"\S",
            description="Free-text query, e.g. `NevisWealth` or `address proof`.",
        ),
    ],
    type: Annotated[
        list[SearchType] | None,
        Query(description="Restrict results to these types (repeatable)."),
    ] = None,
    client_id: Annotated[
        str | None, Query(description="Only search this client's documents.")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> list[SearchResult]:
    """
    Searches clients (name, email, description) and documents
    (title, content), returning the best matches across both, most relevant
    first. Each result has a `type` discriminator (`client` or `document`).

    - Clients match on exact words, prefixes, substrings and close spellings,
      ignoring case and separators: `NevisWealth` finds
      `john.doe@neviswealth.com`.
    - Documents are found by hybrid search: meaning (embeddings of the query
      and of document passages), the query's own words, and related domain
      phrases: `address proof` also finds documents mentioning a
      `utility bill` or `bank statement`.

    No match returns `200` with an empty list.
    """
    matches = service.search(q, types=type, limit=limit, client_id=client_id)
    logger.info(f"Search {q!r} returned {len(matches)} result(s).")
    return [_to_result(m) for m in matches]
