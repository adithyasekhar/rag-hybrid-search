from types import SimpleNamespace

import boto3
import pytest
from conftest import FakeGateway, make_index
from fastapi.testclient import TestClient
from moto import mock_aws

from rag.api import create_app
from rag.aws import download_prefix, parse_keys, read_secret
from rag.llm import BedrockClient, LLMError


@pytest.fixture
def aws_env(monkeypatch):
    for k, v in {"AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing", "AWS_DEFAULT_REGION": "us-east-2"
                 }.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("AWS_PROFILE", raising=False)


def test_api_requires_a_key_on_search_and_ask_but_not_healthz():
    gw = FakeGateway(answer="Submit receipts within five days [1].", verdicts='[{"claim": 1, "supported": true}]')
    idx = make_index()
    with TestClient(create_app(index=idx, llm=gw.client(), api_keys=["k-123"], auth="keys")) as c:
        assert c.get("/healthz").status_code == 200
        body = {"query": "taxi receipts", "k": 2}
        assert c.post("/search", json=body).status_code == 401
        assert c.post("/search", json=body, headers={"x-api-key": "wrong"}).status_code == 401
        assert c.post("/search", json=body, headers={"x-api-key": "k-123"}).status_code == 200
        assert c.post("/search", json=body, headers={"Authorization": "Bearer k-123"}).status_code == 200
        assert c.post("/ask", json={"question": "taxi receipts?"}).status_code == 401
    idx.close()


def test_api_refuses_to_start_without_keys(monkeypatch):
    monkeypatch.delenv("RAG_API_KEYS", raising=False)
    monkeypatch.delenv("RAG_API_KEYS_SECRET_ARN", raising=False)
    idx = make_index()
    with pytest.raises(RuntimeError, match="no API keys"):
        with TestClient(create_app(index=idx, llm=FakeGateway().client(), auth="keys")):
            pass
    with pytest.raises(ValueError):
        create_app(index=idx, auth="sometimes")
    idx.close()


def test_parse_keys():
    assert parse_keys('["a", " b ", ""]') == ["a", "b"]
    assert parse_keys("a, b,,") == ["a", "b"]


@mock_aws
def test_download_prefix_and_secret(tmp_path, aws_env):
    s3 = boto3.client("s3", region_name="us-east-2")
    s3.create_bucket(Bucket="idx", CreateBucketConfiguration={"LocationConstraint": "us-east-2"})
    s3.put_object(Bucket="idx", Key="v1/manifest.json", Body=b"{}")
    s3.put_object(Bucket="idx", Key="v1/qdrant/collection/data.bin", Body=b"x")
    s3.put_object(Bucket="idx", Key="other/manifest.json", Body=b"no")
    assert download_prefix("s3://idx/v1", tmp_path / "index", s3=s3) == 2
    assert (tmp_path / "index" / "qdrant" / "collection" / "data.bin").read_bytes() == b"x"

    s3.put_object(Bucket="idx", Key="v2/../../escape.txt", Body=b"x")
    with pytest.raises(ValueError, match="outside"):
        download_prefix("s3://idx/v2/", tmp_path / "index2", s3=s3)
    with pytest.raises(ValueError):
        download_prefix("https://idx/v1", tmp_path)

    sm = boto3.client("secretsmanager", region_name="us-east-2")
    arn = sm.create_secret(Name="rag/keys", SecretString='["k1","k2"]')["ARN"]
    assert parse_keys(read_secret(arn, sm=sm)) == ["k1", "k2"]


class StubMessages:
    def __init__(self, stop_reason="end_turn", fail=False):
        self.calls, self.stop_reason, self.fail = [], stop_reason, fail

    def create(self, **kw):
        if self.fail:
            raise RuntimeError("throttled")
        self.calls.append(kw)
        return SimpleNamespace(stop_reason=self.stop_reason,
                               content=[SimpleNamespace(type="text", text="An answer [1].")],
                               usage=SimpleNamespace(input_tokens=1000, output_tokens=100,
                                                     cache_creation_input_tokens=0, cache_read_input_tokens=0))


def test_bedrock_client_matches_gateway_contract(monkeypatch):
    monkeypatch.delenv("RAG_BEDROCK_ROUTES", raising=False)
    stub = StubMessages()
    c = BedrockClient(client=SimpleNamespace(messages=stub))
    r = c.chat("smart", [{"role": "system", "content": "rules"}, {"role": "user", "content": "q"}],
               max_tokens=400, temperature=0)
    req = stub.calls[0]
    assert req["model"] == "anthropic.claude-opus-5-5" and req["system"] == "rules"
    assert req["messages"] == [{"role": "user", "content": "q"}]
    assert req["max_tokens"] >= 8000 and "temperature" not in req
    assert r.text == "An answer [1]." and r.served_by == "bedrock/anthropic.claude-opus-5-5"
    assert r.cost_usd == pytest.approx((1000 * 4 + 100 * 20) / 1e6)

    monkeypatch.setenv("RAG_BEDROCK_ROUTES", "open-weights=anthropic.claude-sonnet-5-5")
    c2 = BedrockClient(client=SimpleNamespace(messages=stub))
    assert c2.routes["open-weights"] == "anthropic.claude-sonnet-5-5"

    with pytest.raises(LLMError, match="refusal"):
        BedrockClient(client=SimpleNamespace(messages=StubMessages(stop_reason="refusal"))).chat("smart", [
            {"role": "user", "content": "q"}])
    with pytest.raises(LLMError, match="throttled"):
        BedrockClient(client=SimpleNamespace(messages=StubMessages(fail=True))).chat("smart", [
            {"role": "user", "content": "q"}])
