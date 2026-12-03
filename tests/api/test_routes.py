import pytest
from fastapi import status

from src.models.errors import (
    ServiceUnavailableError,
    UpstreamError,
    UpstreamTimeoutError,
)

CLIENT = {
    "first_name": "John",
    "last_name": "Doe",
    "email": "john.doe@neviswealth.com",
    "description": "Entrepreneur relocating to Geneva.",
    "social_links": ["https://www.linkedin.com/in/johndoe"],
}
UTILITY_BILL = {
    "title": "Electricity invoice",
    "content": "Utility bill for 12 Rue du Lac, Geneva. Amount due CHF 84.20.",
}


@pytest.fixture
def created_client(api) -> dict:
    return api.post("/clients", json=CLIENT).json()


@pytest.fixture
def created_document(api, created_client) -> dict:
    return api.post(
        f"/clients/{created_client['id']}/documents", json=UTILITY_BILL
    ).json()


class TestClients:
    def test_create(self, api):
        response = api.post("/clients", json=CLIENT)
        body = response.json()
        assert response.status_code == status.HTTP_201_CREATED
        assert response.headers["location"] == f"/clients/{body['id']}"
        assert body == {"id": body["id"], **CLIENT}

    def test_create_minimal(self, api):
        response = api.post(
            "/clients", json={"first_name": "A", "last_name": "B", "email": "a@b.io"}
        )
        assert response.status_code == status.HTTP_201_CREATED
        assert response.json()["description"] is None
        assert response.json()["social_links"] == []

    def test_duplicate_email(self, api, created_client):
        response = api.post(
            "/clients", json={**CLIENT, "email": CLIENT["email"].upper()}
        )
        assert response.status_code == status.HTTP_409_CONFLICT
        assert "already exists" in response.json()["detail"]

    @pytest.mark.parametrize(
        "payload",
        [
            {**CLIENT, "email": "not-an-email"},
            {**CLIENT, "first_name": "   "},
            {k: v for k, v in CLIENT.items() if k != "last_name"},
            {**CLIENT, "social_links": "https://x.com/john"},
        ],
    )
    def test_invalid_payload(self, api, payload):
        response = api.post("/clients", json=payload)
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    def test_get(self, api, created_client):
        response = api.get(f"/clients/{created_client['id']}")
        assert response.status_code == status.HTTP_200_OK
        assert response.json() == created_client

    def test_get_unknown(self, api):
        response = api.get("/clients/missing")
        assert response.status_code == status.HTTP_404_NOT_FOUND
        assert response.json() == {"detail": "Client missing not found."}

    def test_list(self, api, created_client):
        assert api.get("/clients").json() == [created_client]


class TestDocuments:
    def test_create(self, api, created_client):
        response = api.post(
            f"/clients/{created_client['id']}/documents", json=UTILITY_BILL
        )
        body = response.json()
        assert response.status_code == status.HTTP_201_CREATED
        assert response.headers["location"] == f"/documents/{body['id']}"
        assert body["client_id"] == created_client["id"]
        assert body["title"] == UTILITY_BILL["title"]
        assert body["content"] == UTILITY_BILL["content"]
        assert body["created_at"]

    def test_create_for_unknown_client(self, api):
        response = api.post("/clients/missing/documents", json=UTILITY_BILL)
        assert response.status_code == status.HTTP_404_NOT_FOUND

    @pytest.mark.parametrize(
        "payload", [{"title": "T"}, {"content": "C"}, {"title": "", "content": "C"}, {}]
    )
    def test_invalid_payload(self, api, created_client, payload):
        response = api.post(f"/clients/{created_client['id']}/documents", json=payload)
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    def test_get_and_list(self, api, created_client, created_document):
        assert api.get(f"/documents/{created_document['id']}").json() == (
            created_document
        )
        assert api.get(f"/clients/{created_client['id']}/documents").json() == [
            created_document
        ]

    def test_get_unknown(self, api):
        assert api.get("/documents/missing").status_code == status.HTTP_404_NOT_FOUND

    def test_list_for_unknown_client(self, api):
        response = api.get("/clients/missing/documents")
        assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_summary(self, api, created_document, llm):
        url = f"/documents/{created_document['id']}/summary"
        response = api.get(url)
        assert response.status_code == status.HTTP_200_OK
        body = response.json()
        assert body["document_id"] == created_document["id"]
        assert body["summary"].startswith("Summary of: Utility bill")
        assert body["model"] == "fake-llm"
        assert body["created_at"]
        # The second request is served from storage.
        assert api.get(url).json() == body
        assert len(llm.calls) == 1

    def test_summary_unknown(self, api):
        response = api.get("/documents/missing/summary")
        assert response.status_code == status.HTTP_404_NOT_FOUND


class TestSummaryWithoutLLM:
    @pytest.fixture
    def llm(self):
        return None

    def test_summary_is_unavailable(self, api, created_document):
        response = api.get(f"/documents/{created_document['id']}/summary")
        assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        assert "no LLM endpoint is configured" in response.json()["detail"]
        assert "Retry-After" not in response.headers

    def test_rest_of_the_api_works(self, api, created_document):
        assert api.get(f"/documents/{created_document['id']}").status_code == 200
        assert api.get("/search", params={"q": "utility"}).status_code == 200
        assert api.get("/health").json() == {"status": True, "summaries": False}


class TestSummaryLLMFailures:
    @pytest.mark.parametrize(
        ("error", "code", "retry_after"),
        [
            (ServiceUnavailableError("rate-limited", retry_after=30), 503, "30"),
            (UpstreamError("bad gateway"), 502, None),
            (UpstreamTimeoutError("slow"), 504, None),
        ],
    )
    def test_error_mapping(self, api, created_document, llm, error, code, retry_after):
        llm.error = error
        response = api.get(f"/documents/{created_document['id']}/summary")
        assert response.status_code == code
        assert response.json() == {"detail": str(error)}
        assert response.headers.get("Retry-After") == retry_after


class TestSearch:
    def test_neviswealth_finds_client(self, api, created_client, created_document):
        response = api.get("/search", params={"q": "NevisWealth"})
        assert response.status_code == status.HTTP_200_OK
        [result] = response.json()
        assert result["type"] == "client"
        assert result["client"] == created_client
        assert result["matched_fields"] == ["email"]
        assert result["score"] == 1.0

    def test_address_proof_finds_utility_bill(
        self, api, created_client, created_document
    ):
        response = api.get("/search", params={"q": "address proof"})
        assert response.status_code == status.HTTP_200_OK
        [result] = response.json()
        assert result["type"] == "document"
        assert result["document"] == created_document
        assert result["matched_terms"] == ["utility bill"]
        assert result["passage"] == UTILITY_BILL["content"]
        assert result["score_details"]["keyword"] == 0
        assert result["score_details"]["synonyms"] > 0
        assert set(result["score_details"]) == {"semantic", "keyword", "synonyms"}
        assert "summary" not in result
        assert 0 < result["score"] <= 1

    def test_type_filter(self, api, created_client, created_document):
        response = api.get("/search", params={"q": "Geneva", "type": "document"})
        assert {r["type"] for r in response.json()} == {"document"}
        response = api.get(
            "/search",
            params=[("q", "Geneva"), ("type", "document"), ("type", "client")],
        )
        assert {r["type"] for r in response.json()} == {"client", "document"}

    def test_client_id_filter(self, api, created_client, created_document):
        other = api.post(
            "/clients", json={"first_name": "A", "last_name": "B", "email": "a@b.io"}
        ).json()
        response = api.get(
            "/search",
            params={"q": "utility bill", "type": "document", "client_id": other["id"]},
        )
        assert response.json() == []

    def test_no_results_is_empty_list(self, api, created_client):
        response = api.get("/search", params={"q": "cryptocurrency"})
        assert response.status_code == status.HTTP_200_OK
        assert response.json() == []

    def test_limit(self, api, created_client, created_document):
        response = api.get("/search", params={"q": "John Geneva", "limit": 1})
        assert len(response.json()) == 1

    @pytest.mark.parametrize(
        "params",
        [
            {},
            {"q": ""},
            {"q": "   "},
            {"q": "x" * 501},
            {"q": "john", "limit": 0},
            {"q": "john", "limit": 101},
            {"q": "john", "type": "invoice"},
        ],
    )
    def test_invalid_query(self, api, params):
        response = api.get("/search", params=params)
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_health(api):
    assert api.get("/health").json() == {"status": True, "summaries": True}


def test_openapi_documents_endpoints(api):
    paths = api.get("/openapi.json").json()["paths"]
    assert {"/clients", "/clients/{id}/documents", "/search"} <= set(paths)
    assert "404" in paths["/clients/{id}/documents"]["post"]["responses"]
    assert "409" in paths["/clients"]["post"]["responses"]
