"""Build the event calendars in data/events/ from official sources only.

FOMC (federalreserve.gov)
    Downloads the FOMC calendar page (recent years) and the "historical materials" page for
    each earlier year. For every meeting or conference call that has a policy STATEMENT, the
    statement's press-release URL contains its release date (e.g. monetary20260128a.htm).
    That release date is the day markets learned the decision, so it is the event date.
    Meetings without a statement (cancelled meetings, most conference calls) are skipped.

CPI and jobs reports (bls.gov)
    bls.gov refuses scripted downloads (HTTP 403), so the archive pages
        https://www.bls.gov/bls/news-release/cpi.htm
        https://www.bls.gov/bls/news-release/empsit.htm
    were read in a browser on 2026-12-11. Each archived release's file name contains its
    release date (cpi_MMDDYYYY.htm). Those dates were saved to data/events/raw/*.txt and
    checked against a checksum computed in the browser. 13 releases (including the
    shutdown-delayed ones) were opened and the embargo date printed in each matched.
    This script turns those lists into CSVs with a source URL per row.
"""

from __future__ import annotations

import re
import sys
from datetime import date

import pandas as pd
import requests

from ycpca.config import EVENTS_DIR, RAW_DIR

FED = "https://www.federalreserve.gov"
FED_CURRENT = FED + "/monetarypolicy/fomccalendars.htm"
FED_HISTORICAL = FED + "/monetarypolicy/fomchistorical{year}.htm"
# Archived releases before Feb 2008 exist only as PDF (checked: the .htm URLs return 404).
BLS_ARCHIVE = "https://www.bls.gov/news.release/archives/{prefix}_{mmddyyyy}.{ext}"
BLS_HTM_FROM = "2008-02-01"
FIRST_YEAR = 2006
HEADERS = {"User-Agent": "Mozilla/5.0 (research script; ycpca)"}

# Matches statement press-release links in both old and new URL styles:
#   /newsevents/press/monetary/20080122b.htm   /newsevents/pressreleases/monetary20260128a.htm
STATEMENT_HREF = re.compile(r'href="(/newsevents/press(?:releases)?/monetary/?(\d{8})[a-z]\.htm)"')


def fetch(url: str, cache_name: str) -> str:
    path = RAW_DIR / "fed" / cache_name
    if path.exists():
        return path.read_text()
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(resp.text)
    return resp.text


def _statement_in(block: str) -> tuple[str, str] | None:
    """(release date YYYYMMDD, href) of the link labeled 'Statement' in an HTML block."""
    for m in STATEMENT_HREF.finditer(block):
        # Look at the link text right after the href: we want the policy statement itself.
        after = block[m.end() : m.end() + 40]
        before = block[max(0, m.start() - 200) : m.start()]
        if after.lstrip(">").startswith("Statement") or "Statement:" in before:
            return m.group(2), m.group(1)
    return None


def parse_historical(year: int) -> list[dict]:
    url = FED_HISTORICAL.format(year=year)
    html = fetch(url, f"fomchistorical{year}.htm")
    rows = []
    panels = re.split(r"<h5[^>]*>", html)[1:]
    for p in panels:
        title = re.sub(r"\s+", " ", p.split("</h5>")[0]).strip()
        if not re.search(r"(Meeting|Call)", title):
            continue
        st = _statement_in(p)
        if st is None:
            continue  # no policy statement -> no market event
        unscheduled = "Call" in title or "unscheduled" in title
        rows.append(_row(st, title, unscheduled, url))
    return rows


def parse_current() -> list[dict]:
    html = fetch(FED_CURRENT, "fomccalendars.htm")
    rows = []
    for year_block in re.split(r'<h4><a id="\d+">', html)[1:]:
        year = int(year_block[:4])
        for meeting in re.split(r'class="[^"]*row fomc-meeting"', year_block)[1:]:
            month = re.search(r"fomc-meeting__month[^>]*><strong>([^<]+)</strong>", meeting)
            days = re.search(r"fomc-meeting__date[^>]*>([^<]+)<", meeting)
            st = _statement_in(meeting)
            if not (month and days and st):
                continue
            title = f"{month.group(1).strip()} {days.group(1).strip()} Meeting - {year}"
            rows.append(_row(st, title, "unscheduled" in title.lower(), FED_CURRENT))
    return rows


def _row(statement, title, unscheduled, page_url) -> dict:
    ymd, href = statement
    return {
        "date": f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}",
        "event": "FOMC",
        "type": "notation vote"
        if "notation vote" in title.lower()
        else ("unscheduled" if unscheduled else "scheduled"),
        "notes": title,
        "source_url": FED + href,
        "calendar_url": page_url,
    }


def build_fomc() -> pd.DataFrame:
    rows = parse_current()
    first_current = min(int(r["date"][:4]) for r in rows)
    for y in range(FIRST_YEAR, first_current):
        rows += parse_historical(y)
    df = pd.DataFrame(rows).drop_duplicates("date").sort_values("date")
    return df[df["date"] <= date.today().isoformat()].reset_index(drop=True)


def build_bls(prefix: str, event: str, raw_name: str, archive_page: str) -> pd.DataFrame:
    dates = (EVENTS_DIR / "raw" / raw_name).read_text().strip().split(",")
    rows = []
    for d in dates:
        y, m, dd = d.split("-")
        rows.append(
            {
                "date": d,
                "event": event,
                "type": "scheduled",
                "notes": f"BLS {event} release (date from archived release file name)",
                "source_url": BLS_ARCHIVE.format(
                    prefix=prefix,
                    mmddyyyy=f"{m}{dd}{y}",
                    ext="htm" if d >= BLS_HTM_FROM else "pdf",
                ),
                "calendar_url": archive_page,
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    try:
        fomc = build_fomc()
    except requests.RequestException as exc:
        print(f"Could not download Fed calendar pages: {exc}. Stopping.", file=sys.stderr)
        return 1
    cpi = build_bls(
        "cpi", "CPI", "bls_cpi_archive_dates.txt", "https://www.bls.gov/bls/news-release/cpi.htm"
    )
    jobs = build_bls(
        "empsit",
        "Jobs",
        "bls_empsit_archive_dates.txt",
        "https://www.bls.gov/bls/news-release/empsit.htm",
    )
    EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    fomc.to_csv(EVENTS_DIR / "fomc_dates.csv", index=False)
    cpi.to_csv(EVENTS_DIR / "cpi_dates.csv", index=False)
    jobs.to_csv(EVENTS_DIR / "jobs_dates.csv", index=False)
    for name, df in (("FOMC", fomc), ("CPI", cpi), ("Jobs", jobs)):
        print(f"{name}: {len(df)} dates, {df.date.min()} to {df.date.max()}")
    print(fomc.groupby([fomc.date.str[:4], "type"]).size().unstack(fill_value=0).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
