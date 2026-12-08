#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Database part of the M3 round-3 novelty check (lead rulings ``microbe_round3_lead_rulings.md`` M3; coordinator
instruction of 2026-12-07: use the free APIs of OpenAlex, Europe PMC, PubMed, Crossref and Semantic Scholar; Scopus
and Web of Science are unavailable and stated as a limitation).

Runs the fixed queries in ``QUERIES`` against each API once, and records for each call:
* the exact request URL;
* the UTC time;
* the hit count the API reports;
* the top ``N`` records (title, year, DOI or id, venue, and the abstract where the API returns one).

It then flags records whose title or abstract matches every one of three term groups (``SCREEN``), for manual
screening. Metadata only: no data file and no label of any kind is fetched. No contact details are sent; the
User-Agent is generic.

    python -B scripts/adhoc/microbe_novelty_api_search.py --out docs/novelty_checks/evidence/microbe_round3_api_search_20261207.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import time
import urllib.parse
import urllib.request

N = 25
UA = {"User-Agent": "sentinel-research-novelty-check/1.0"}
QUERIES = {
    "Q1_cross_network_transfer": '16S water chemistry prediction transfer between countries river stream lake',
    "Q2_ml_water_quality": 'bacterial community machine learning predict water quality river nitrate phosphorus',
    "Q3_asv_gbm": 'amplicon sequence variants random forest XGBoost predict nutrients river water',
    "Q4_biofilm_nitrate": 'river biofilm 16S rRNA nitrate machine learning indicator',
    "Q5_neon": 'NEON aquatic 16S surface water chemistry',
    "Q6_edna_spatial": 'metabarcoding bacteria water quality spatial validation transferability independent dataset',
}
PUBMED_TERMS = {
    "Q1_cross_network_transfer": '(16S[tiab]) AND (water chemistry[tiab] OR water quality[tiab] OR nitrate[tiab] OR phosphorus[tiab] OR conductivity[tiab]) AND (transfer*[tiab] OR independent dataset[tiab] OR another country[tiab] OR cross-region*[tiab]) AND (river*[tiab] OR stream*[tiab] OR lake*[tiab])',
    "Q2_ml_water_quality": '(bacterial community[tiab] OR microbial community[tiab] OR microbiome[tiab]) AND (machine learning[tiab] OR random forest[tiab] OR gradient boosting[tiab]) AND (water quality[tiab] OR nitrate[tiab] OR phosphorus[tiab]) AND (river*[tiab] OR stream*[tiab])',
    "Q3_asv_gbm": '(amplicon sequence variant*[tiab]) AND (random forest[tiab] OR XGBoost[tiab] OR gradient boosting[tiab]) AND (nutrient*[tiab] OR nitrate[tiab] OR water quality[tiab])',
    "Q4_biofilm_nitrate": '(biofilm*[tiab]) AND (16S[tiab]) AND (nitrate[tiab] OR nitrogen[tiab]) AND (machine learning[tiab] OR random forest[tiab] OR indicator*[tiab]) AND (river*[tiab] OR stream*[tiab])',
    "Q5_neon": '(NEON[tiab] OR National Ecological Observatory Network[tiab]) AND (16S[tiab]) AND (stream*[tiab] OR surface water[tiab] OR aquatic[tiab])',
    "Q6_edna_spatial": '(metabarcoding[tiab] OR eDNA[tiab]) AND (bacteri*[tiab]) AND (water quality[tiab]) AND (transferab*[tiab] OR spatial validation[tiab] OR independent dataset[tiab] OR leave-one*[tiab])',
}
SCREEN = (r"16s|bacteri|microbi|amplicon|metabarcod|edna",
          r"predict|machine learning|random forest|xgboost|boosting|model",
          r"nitrat|phosph|nitrogen|conductiv|chemi|water quality|nutrient|salin|ph\b")


def get(url: str, timeout=40):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _abs_openalex(inv):
    if not inv:
        return ""
    pos = sorted((p, w) for w, ps in inv.items() for p in ps)
    return " ".join(w for _, w in pos)


def openalex(q):
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode({"search": q, "per-page": N})
    d = get(url)
    recs = [{"title": w.get("title") or "", "year": w.get("publication_year"), "doi": w.get("doi") or w.get("id"),
             "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
             "abstract": _abs_openalex(w.get("abstract_inverted_index"))[:1500]} for w in d.get("results", [])]
    return url, d.get("meta", {}).get("count"), recs


def europepmc(q):
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
        {"query": q, "format": "json", "pageSize": N, "resultType": "core"})
    d = get(url)
    recs = [{"title": r.get("title") or "", "year": r.get("pubYear"), "doi": r.get("doi") or r.get("id"),
             "venue": r.get("journalTitle") or (r.get("journalInfo") or {}).get("journal", {}).get("title"),
             "abstract": (r.get("abstractText") or "")[:1500]} for r in d.get("resultList", {}).get("result", [])]
    return url, d.get("hitCount"), recs


def pubmed(term):
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urllib.parse.urlencode(
        {"db": "pubmed", "term": term, "retmax": N, "retmode": "json"})
    d = get(url)
    ids = d.get("esearchresult", {}).get("idlist", [])
    count = d.get("esearchresult", {}).get("count")
    recs = []
    if ids:
        time.sleep(0.5)
        s = get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?" + urllib.parse.urlencode(
            {"db": "pubmed", "id": ",".join(ids), "retmode": "json"}))
        for i in ids:
            r = s.get("result", {}).get(i, {})
            doi = next((a.get("value") for a in r.get("articleids", []) if a.get("idtype") == "doi"), None)
            recs.append({"title": r.get("title") or "", "year": (r.get("pubdate") or "")[:4], "doi": doi or f"PMID:{i}",
                         "venue": r.get("fulljournalname"), "abstract": ""})
    return url, count, recs


def crossref(q):
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode({"query.bibliographic": q, "rows": N})
    d = get(url)
    m = d.get("message", {})
    recs = [{"title": (it.get("title") or [""])[0], "year": ((it.get("issued") or {}).get("date-parts") or [[None]])[0][0],
             "doi": it.get("DOI"), "venue": (it.get("container-title") or [""])[0],
             "abstract": re.sub(r"<[^>]+>", " ", it.get("abstract") or "")[:1500]} for it in m.get("items", [])]
    return url, m.get("total-results"), recs


def semanticscholar(q):
    url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(
        {"query": q, "limit": N, "fields": "title,year,externalIds,venue,abstract"})
    d = get(url)
    recs = [{"title": p.get("title") or "", "year": p.get("year"),
             "doi": (p.get("externalIds") or {}).get("DOI") or p.get("paperId"), "venue": p.get("venue"),
             "abstract": (p.get("abstract") or "")[:1500]} for p in d.get("data", [])]
    return url, d.get("total"), recs


def flagged(rec) -> bool:
    text = f"{rec.get('title', '')} {rec.get('abstract', '')}".lower()
    return all(re.search(p, text) for p in SCREEN)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="run only these APIs (e.g. a retry of one API)")
    ap.add_argument("--sleep", type=float, default=0.4, help="seconds between calls")
    ap.add_argument("--retries", type=int, default=0, help="retries per call after an HTTP error, with backoff")
    a = ap.parse_args(argv)
    apis = {"openalex": openalex, "europepmc": europepmc, "pubmed": None, "crossref": crossref,
            "semanticscholar": semanticscholar}
    runs = []
    for key, q in QUERIES.items():
        for api, fn in apis.items():
            if a.only and api not in a.only:
                continue
            t = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
            query = PUBMED_TERMS[key] if api == "pubmed" else q
            err, attempts = None, 0
            while True:
                attempts += 1
                try:
                    url, count, recs = pubmed(query) if api == "pubmed" else fn(query)
                    err = None
                    break
                except Exception as e:      # recorded as a limitation, never silently dropped
                    url, count, recs, err = None, None, [], f"{type(e).__name__}: {e}"
                    if attempts > a.retries:
                        break
                    time.sleep(a.sleep * 2 ** attempts)
            for r in recs:
                r["flag"] = flagged(r)
            runs.append({"query_id": key, "api": api, "query": query, "utc": t, "url": url, "count": count,
                         "error": err, "attempts": attempts, "records": recs})
            time.sleep(max(a.sleep, 1.2) if api == "semanticscholar" else a.sleep)
    with open(a.out, "w") as fh:
        json.dump({"created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "n_per_call": N,
                   "screen": SCREEN, "runs": runs}, fh, indent=1)
    for r in runs:
        print(f"{r['query_id']:<26} {r['api']:<15} count={r['count']} kept={len(r['records'])} "
              f"flagged={sum(x['flag'] for x in r['records'])} err={r['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
