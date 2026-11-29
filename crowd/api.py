import json
import os
import ssl
import urllib.error
import urllib.parse
import urllib.request


BASE = "https://tasks.yandex.ru/api/v1"


class Error(Exception):
    pass


class APIError(Error):
    def __init__(self, status, detail=""):
        self.status = status
        super().__init__(f"API HTTP {status}: {detail[:1000]}")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Client:
    def __init__(self):
        self._token = os.environ.get("YATASKS_TOKEN", "")
        if not self._token or any(c.isspace() for c in self._token):
            raise Error("Set a single-line YATASKS_TOKEN; no token arguments or files are accepted")
        self.opener = urllib.request.build_opener(
            NoRedirect(), urllib.request.HTTPSHandler(context=ssl.create_default_context())
        )

    def clean(self, value):
        if isinstance(value, str):
            return value.replace(self._token, "[REDACTED]")
        if isinstance(value, dict):
            return {self.clean(str(k)): self.clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.clean(v) for v in value]
        return value

    def request(self, method, path, payload=None, params=None):
        if not path.startswith("/") or path.startswith("//") or ".." in path:
            raise Error("Invalid relative API path")
        url = ("https://tasks.yandex.ru" if path.startswith("/api/new/") else BASE) + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        headers = {"Authorization": "OAuth " + self._token, "Accept": "application/json"}
        raw = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
        if raw is not None:
            headers["Content-Type"] = "application/json"
        try:
            with self.opener.open(urllib.request.Request(url, raw, headers, method=method), timeout=60) as r:
                raw = r.read(20_000_001)
            if len(raw) > 20_000_000:
                raise Error("Oversized API response")
            return self.clean(json.loads(raw)) if raw else {}
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                body = json.loads(e.read(8000))
                detail = str(body.get("code", ""))
                fields = body.get("payload", body.get("validation_errors", {}))
                if isinstance(fields, dict):
                    detail += "; fields=" + ",".join(str(k) for k in fields)
            except (ValueError, TypeError):
                pass
            raise APIError(e.code, self.clean(detail)) from None
        except (urllib.error.URLError, OSError, ValueError):
            raise Error(
                "Network/TLS/response error; mutation outcome may be unknown. Reconcile before retrying"
            ) from None


def pages(client, path, **params):
    result = []
    seen = set()
    cursor = None
    for _ in range(10000):
        q = dict(params, sort="id", limit=100)
        if cursor:
            q["id_gt"] = cursor
        body = client.request("GET", path, params=q)
        batch = body.get("items")
        if not isinstance(batch, list):
            raise Error("Invalid paginated response")
        for item in batch:
            ident = str(item.get("id", ""))
            if not ident or ident in seen:
                raise Error("Duplicate/nonadvancing pagination")
            seen.add(ident)
            result.append(item)
        if not body.get("has_more"):
            return result
        if not batch or str(batch[-1]["id"]) == cursor:
            raise Error("Nonadvancing pagination")
        cursor = str(batch[-1]["id"])
    raise Error("Pagination limit exceeded")


def subset(want, actual):
    if isinstance(want, dict):
        return isinstance(actual, dict) and all(k in actual and subset(v, actual[k]) for k, v in want.items())
    if isinstance(want, list):
        return (
            isinstance(actual, list)
            and len(want) == len(actual)
            and all(subset(a, b) for a, b in zip(want, actual))
        )
    return (
        want == actual
        or isinstance(want, str)
        and isinstance(actual, str)
        and want.rstrip("Z") == actual.rstrip("Z")
    )
