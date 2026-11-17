import asyncio

from app.translation.glossary import invalidate_glossary_cache, load_glossary


class FakePool:
    async def fetch(self, query):
        if "FROM tbl_glossary_herb" in query:
            return [
                {
                    "id": "glossary-entry-id",
                    "herb_id": "herb-id",
                    "es": "ajo",
                    "nsy": "a'thus",
                }
            ]
        return []


def test_glossary_source_keeps_herb_id_separate_from_entry_id():
    invalidate_glossary_cache()
    try:
        snapshot = asyncio.run(load_glossary(FakePool()))
    finally:
        invalidate_glossary_cache()

    entry = snapshot.entries[0]
    assert entry.source_id == "glossary-entry-id"
    assert entry.herb_id == "herb-id"
