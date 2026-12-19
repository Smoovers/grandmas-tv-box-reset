"""Optional, READ-ONLY Kalshi portfolio sync.

Active only when the repo secrets KALSHI_KEY_ID and KALSHI_PRIVATE_KEY exist.
Only ever sends GET requests (positions + fills). It never places or cancels orders.
"""
import base64
import json
import os
import re
import textwrap
import time
import urllib.parse
import urllib.request

HOST = "https://api.elections.kalshi.com"
PREFIX = "/trade-api/v2"


def configured():
    return bool(os.environ.get("KALSHI_KEY_ID") and os.environ.get("KALSHI_PRIVATE_KEY"))


def load_key(raw):
    """Load an RSA private key from a pasted secret in almost any shape: proper PEM, collapsed
    newlines, quotes, literal \\n, odd dashes, or just the base64 body with no header lines."""
    from cryptography.hazmat.primitives import serialization

    text = raw.strip().strip("\"'")
    found = re.search(r"BEGIN\s+([A-Z ]*?PRIVATE KEY)", text)
    labels = [found.group(1)] if found else ["PRIVATE KEY", "RSA PRIVATE KEY"]
    text = re.sub(r"[-\u2010-\u2015]*\s*(?:BEGIN|END)\s+[A-Z ]*?PRIVATE KEY\s*[-\u2010-\u2015]*", "", text)
    body = re.sub(r"[^A-Za-z0-9+/=]", "", text.replace("\\n", ""))
    for label in labels:
        pem = (f"-----BEGIN {label}-----\n" + "\n".join(textwrap.wrap(body, 64))
               + f"\n-----END {label}-----\n").encode()
        try:
            return serialization.load_pem_private_key(pem, password=None)
        except Exception:
            continue
    raise ValueError(f"KALSHI_PRIVATE_KEY could not be read (length {len(raw)}, "
                     f"has BEGIN: {'BEGIN' in raw}, has END: {'END' in raw}, "
                     f"base64 chars: {len(body)})")


def _headers(method, path):
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding

    key = load_key(os.environ["KALSHI_PRIVATE_KEY"])
    ts = str(int(time.time() * 1000))
    sig = key.sign(
        (ts + method + path).encode(),
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
        hashes.SHA256())
    return {"KALSHI-ACCESS-KEY": os.environ["KALSHI_KEY_ID"],
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
            "KALSHI-ACCESS-TIMESTAMP": ts, "User-Agent": "kalshi-scanner"}


def _get(path, params=None):
    full = PREFIX + path  # the signature covers the path without the query string
    url = HOST + full + ("?" + urllib.parse.urlencode(params) if params else "")
    req = urllib.request.Request(url, headers=_headers("GET", full), method="GET")
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.load(r)


def _f(d, *keys):
    for k in keys:
        if d.get(k) is not None:
            try:
                return float(d[k])
            except (TypeError, ValueError):
                pass
    return None


def _dollars(d, base):
    v = _f(d, base + "_dollars")
    if v is not None:
        return v
    v = _f(d, base)
    return None if v is None else (v / 100 if v > 1 else v)


def open_yes_positions(prefixes=("KXNFLGAME-",)):
    """{ticker: {"contracts": int, "avg": float|None}} for game-winner YES positions you hold
    in the given series (ticker prefixes)."""
    d = _get("/portfolio/positions", {"limit": 1000, "count_filter": "position"})
    out = {}
    for p in d.get("market_positions", []):
        t = p.get("ticker", "")
        pos = _f(p, "position", "position_fp")
        if t.startswith(tuple(prefixes)) and pos and pos > 0:
            out[t] = {"contracts": int(pos), "avg": None}
    for t in out:
        fills = _get("/portfolio/fills", {"ticker": t, "limit": 200}).get("fills", [])
        n = cost = 0.0
        for x in fills:
            if x.get("side") == "yes" and x.get("action") == "buy":
                c, pr = _f(x, "count", "count_fp"), _dollars(x, "yes_price")
                if c and pr is not None:
                    n += c
                    cost += c * pr
        out[t]["avg"] = round(cost / n, 4) if n else None
    return out
