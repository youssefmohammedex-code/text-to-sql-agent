from sqlagent.embed import OllamaEmbedder, cosine, rank


def test_cosine():
    assert cosine([1, 0], [2, 0]) == 1.0
    assert cosine([1, 0], [0, 3]) == 0.0
    assert cosine([0, 0], [1, 1]) == 0.0


def test_rank_orders_by_similarity_and_keeps_ties_in_order(fake_embedder):
    embedder = fake_embedder("beauty cosmetics")
    assert rank(embedder, "Cosmetics", ["Books", "Beauty", "Toys"]) == ["Beauty", "Books", "Toys"]
    assert rank(embedder, "x", []) == []


def test_ollama_embedder_embeds_each_text_once(monkeypatch):
    import ollama

    sent = []

    def fake_embed(model, input):
        sent.append(list(input))
        return {"embeddings": [[float(len(t))] for t in input]}

    monkeypatch.setattr(ollama, "embed", fake_embed)
    embedder = OllamaEmbedder()
    assert embedder.embed(["a", "bb", "a"]) == [[1.0], [2.0], [1.0]]
    assert embedder.embed(["bb", "ccc"]) == [[2.0], [3.0]]
    assert sent == [["a", "bb"], ["ccc"]]
