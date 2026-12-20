import pytest
from django.test import override_settings
from llama_index.core.schema import TextNode
from rest_framework.test import APIClient

from documents.views import DocumentSelectionMixin
from paperless_ai.indexing import write_store
from paperless_testing.factories import DocumentFactory
from paperless_testing.factories import UserFactory
from paperless_testing.permissions import grant_global

pytestmark = pytest.mark.django_db


@override_settings(AI_ENABLED=True, LLM_EMBEDDING_BACKEND="ollama")
def test_semantic_results_and_bulk_selection(temp_llm_index_dir, mock_embed_model):
    user = UserFactory()
    grant_global(user, "view_document")
    client = APIClient()
    client.force_authenticate(user)
    best = DocumentFactory(owner=user, title="Z")
    second = DocumentFactory(owner=user, title="A")
    hidden = DocumentFactory(owner=UserFactory())
    excluded = DocumentFactory(owner=user)
    trashed = DocumentFactory(owner=user)
    trashed.delete()

    def passage(doc, vector):
        return TextNode(
            text="Indexed text should not be exposed as a snippet",
            metadata={"document_id": str(doc.pk)},
            embedding=vector,
        )

    close = [0.1] * 384
    with write_store() as store:
        # More out-of-scope chunks than the retrieval limit: filtering after
        # vector search alone would miss the second document entirely.
        store.add(
            [
                passage(doc, close)
                for doc in (hidden, excluded, trashed)
                for _ in range(40)
            ]
            + [
                passage(best, close),
                passage(best, [0.1] * 300 + [0.0] * 84),
                passage(second, [0.1] * 192 + [0.0] * 192),
            ],
        )

    filters = {
        "semantic_query": "proof of residence",
        "id__in": f"{best.pk},{second.pk},{hidden.pk},{trashed.pk}",
    }
    url = "/api/documents/"
    response = client.get(
        url,
        {**filters, "page_size": 1, "include_selection_data": "true"},
    )
    assert response.status_code == 200
    assert response.data["count"] == 2
    hit = response.data["results"][0]
    assert hit["id"] == best.pk
    assert hit["__search_hit__"]["score"] == pytest.approx(1.0, abs=1e-5)
    assert not hit["__search_hit__"]["highlights"]
    response = client.get(url, {**filters, "page_size": 1, "page": 2})
    assert response.data["results"][0]["id"] == second.pk
    response = client.get(url, {**filters, "ordering": "title"})
    assert [doc["id"] for doc in response.data["results"]] == [second.pk, best.pk]
    selected = DocumentSelectionMixin()._resolve_document_ids(
        user=user,
        validated_data={
            "all": True,
            "filters": filters,
            "excluded_documents": [best.pk],
        },
    )
    assert selected == [second.pk]


def test_semantic_search_unavailable(temp_llm_index_dir):
    user = UserFactory(superuser=True)
    DocumentFactory(owner=user)
    client = APIClient()
    client.force_authenticate(user)
    url = "/api/documents/"
    params = {"semantic_query": "proof of residence"}
    assert client.get(url, params).status_code == 400
    with override_settings(AI_ENABLED=True, LLM_EMBEDDING_BACKEND="ollama"):
        assert client.get(url, {"semantic_query": " "}).status_code == 400
        assert client.get(url, {**params, "text": "other"}).status_code == 400
        assert client.get(url, params).status_code == 503
