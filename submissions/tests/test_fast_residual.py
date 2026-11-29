import sqlite3
import tempfile
import unittest
from pathlib import Path
from src.ber.fast_residual import LexicalCache,numeric_candidates,fast_features
from src.ber.residual import channel_candidates,residual_features
from src.ber.slim_lexical import fields

class FastResidualTest(unittest.TestCase):
    def test_exact_candidates_and_features_for_batched_cached_numeric(self):
        blocks=sqlite3.connect(":memory:");lex=sqlite3.connect(":memory:")
        blocks.execute("CREATE TABLE records(entity_id TEXT,name TEXT,address TEXT,country TEXT)")
        for s in (2,3):
            lex.execute(f"CREATE TABLE records{s}(rowid INTEGER PRIMARY KEY,entity_id TEXT,country TEXT)")
            lex.execute(f"CREATE VIRTUAL TABLE fts{s} USING fts5(namegrams,addrgrams,combined,suffixgrams,translitgrams,rarewords,numericwords,content='')")
            for i in range(1,18):
                name="Acme trading" if i<15 else "Acme holdings"
                address=f"{12 if i<16 else 13} Market Road"
                eid=f"S{s}-{i}"
                blocks.execute("INSERT INTO records VALUES (?,?,?,?)",(eid,name,address,"India"))
                rid=lex.execute(f"INSERT INTO records{s}(entity_id,country) VALUES (?,?)",(eid,"India")).lastrowid
                lex.execute(f"INSERT INTO fts{s}(rowid,namegrams,addrgrams,combined,suffixgrams,translitgrams,rarewords,numericwords) VALUES (?,?,?,?,?,?,?,?)",(rid,*fields(name,address)))
        cached=LexicalCache(lex)
        for query in (("Acme trading","12 Market Road","India"),("Acme","","India"),("","13 Market Road","India")):
            original=channel_candidates(blocks,lex,query,"rare_numeric")
            optimized=numeric_candidates(blocks,cached,query)
            self.assertEqual(original,optimized)
            self.assertEqual([residual_features(query,x) for x in original],[fast_features(query,x) for x in optimized])
            self.assertEqual(optimized,numeric_candidates(blocks,cached,query))
        self.assertGreater(cached.cached.cache_info().hits,0)
        blocks.close();lex.close()

if __name__=="__main__":unittest.main()
