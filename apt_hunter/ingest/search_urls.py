"""Generate ready-to-open saved-search URLs from memory/constraints.yaml."""

from __future__ import annotations

from typing import Any


def _slug(name: str) -> str:
    return "-".join(name.lower().replace("'", "").replace(".", "").split())


def generate_search_urls(constraints: dict[str, Any]) -> list[dict[str, str]]:
    budget = constraints.get("budget", {})
    size = constraints.get("size", {})
    location = constraints.get("location", {})

    min_rent = int(budget.get("min_monthly") or 0)
    max_rent = int(budget.get("max_monthly") or 5000)
    no_fee = bool(budget.get("no_fee_only"))
    min_beds = int(size.get("min_beds") if size.get("min_beds") is not None else 1)
    max_beds = int(size.get("max_beds") if size.get("max_beds") is not None else 2)
    neighborhoods = list(location.get("neighborhoods") or [])
    boroughs = list(location.get("boroughs") or ["Manhattan", "Brooklyn"])

    # StreetEasy filter slug
    se_parts = [f"price:{min_rent or ''}-{max_rent}"]
    if neighborhoods:
        se_parts.append("area:" + ",".join(_slug(n) for n in neighborhoods))
    se_parts.append(f"beds:{min_beds}-{max_beds}")
    if no_fee:
        se_parts.append("no_fee:1")
    streeteasy_url = f"https://streeteasy.com/for-rent/nyc/{'|'.join(se_parts)}"

    # RentHop
    rh_params = [
        f"min_price={min_rent}",
        f"max_price={max_rent}",
        "sort=hopscore",
    ]
    for b in range(min_beds, max_beds + 1):
        rh_params.append(f"bedrooms[]={b}")
    if no_fee:
        rh_params.append("no_fee=1")
    renthop_url = "https://www.renthop.com/search/nyc?" + "&".join(rh_params)

    # Zillow NYC
    zillow_url = f"https://www.zillow.com/new-york-ny/rentals/{min_beds}-{max_beds}_beds/{min_rent}-{max_rent}_mp/"

    # Apartments.com
    apt_bed = f"{min_beds}-bedrooms" if min_beds > 0 else "studios"
    apartments_url = f"https://www.apartments.com/new-york-ny/{apt_bed}-{min_rent}-to-{max_rent}/"

    # Leasebreak (great for NYC lease takeovers and short-to-long-term deals)
    leasebreak_url = (
        f"https://www.leasebreak.com/search?min_price={min_rent}&max_price={max_rent}"
        f"&min_beds={min_beds}&max_beds={max_beds}"
    )

    # Craigslist NYC
    cl_url = (
        f"https://newyork.craigslist.org/search/apa?min_price={min_rent}&max_price={max_rent}"
        f"&min_bedrooms={min_beds}&max_bedrooms={max_beds}"
    )

    # Listings Project (weekly Wednesday email newsletter for vetted direct-from-owner/sublet NYC rentals)
    lp_url = "https://www.listingsproject.com/real-estate/new-york-city"

    return [
        {
            "portal": "StreetEasy",
            "url": streeteasy_url,
            "tip": "Highest-volume NYC database. Click 'Save Search' -> Instant email alerts.",
        },
        {
            "portal": "Zillow",
            "url": zillow_url,
            "tip": "Catches owner-listed rentals not always syndicated to StreetEasy. Enable instant alerts.",
        },
        {
            "portal": "RentHop",
            "url": renthop_url,
            "tip": "Strong broker coverage & responsiveness scores. Save search with daily/instant alerts.",
        },
        {
            "portal": "Leasebreak",
            "url": leasebreak_url,
            "tip": "Best for NYC lease assignments (often no-fee & below market). Subscribe to alerts.",
        },
        {
            "portal": "Listings Project",
            "url": lp_url,
            "tip": "Weekly Wednesday email digest of vetted direct-from-owner NYC rentals & lease takeovers.",
        },
        {
            "portal": "Apartments.com",
            "url": apartments_url,
            "tip": "Strong for larger managed buildings. Refine neighborhoods in the UI and save search.",
        },
        {
            "portal": "Craigslist NYC",
            "url": cl_url,
            "tip": f"Occasional hidden gems in {', '.join(boroughs)}. Watch closely for scam pricing below ${min_rent:,}.",
        },
    ]
