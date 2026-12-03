from scrydb import Index


def test_index_open_can_skip_extension(tmp_path):
    with Index.open(tmp_path / "idx.db", vec_ext_path=None) as index:
        index.index_documents([{"id": "1", "text": "hello world"}])
        assert [hit.id for hit in index.search("hello", mode="lexical")] == ["1"]
