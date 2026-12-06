"""Limit public HTTP fixture access to actual read-only resource paths in the official tests."""
import json, os, io
try:
    from urllib.parse import urlsplit,parse_qs
except ImportError:
    from urlparse import urlsplit,parse_qs
def install():
    if os.environ.get("VERIFIED_FIXED_WEB")!="1":return
    try:
        from requests.adapters import HTTPAdapter
        from requests.exceptions import ConnectionError
    except ImportError:return
    with io.open("/run/verified_web_config.json",encoding="utf8") as f:cfg=json.load(f)
    targets={(x["host"],x["port"]):set(x["paths"]) for x in cfg["endpoints"]}
    orig=HTTPAdapter.send
    def send(self,req,*args,**kw):
        u=urlsplit(req.url);hp=(u.hostname,u.port or (443 if u.scheme=="https" else 80))
        if hp in targets:
            path=(u.path or "/")+("?"+u.query if u.query else "")
            ps=parse_qs(u.query)
            google_redirect=(u.hostname=="www.google.com.hk" and u.path=="/url" and ps.get("sa")==["p"] and ps.get("pref")==["hkredirect"] and ps.get("q")==["https://www.google.com.hk/"] and set(ps)<=set(("sa","hl","pref","pval","q","ust","usg")))
            if req.method not in ("GET","HEAD") or req.body is not None or (path not in targets[hp] and not google_redirect):
                raise ConnectionError("Not a published read-only resource for this fixture")
            for h in ("Authorization","Cookie","Proxy-Authorization"):req.headers.pop(h,None)
            if cfg.get("public_ca_bundle") and u.scheme=="https" and kw.get("verify",True) is True and len(args)<3:
                kw["verify"]=cfg["public_ca_bundle"]
        return orig(self,req,*args,**kw)
    HTTPAdapter.send=send
install()

if os.environ.get("VERIFIED_FIXED_WEB")=="1":
    try:
        import urllib.request as urlreq
        from urllib.error import URLError
    except ImportError:
        import urllib2 as urlreq
        from urllib2 import URLError
    with io.open("/run/verified_web_config.json",encoding="utf8") as f:
        matrix=json.load(f)
    allowed={(x["host"],x["port"]):set(x["paths"]) for x in matrix["endpoints"]}
    original_open=urlreq.OpenerDirector.open
    def guarded_open(self,fullurl,data=None,*args,**kwargs):
        req=fullurl if isinstance(fullurl,urlreq.Request) else urlreq.Request(fullurl,data=data)
        uri=urlsplit(req.get_full_url());hp=(uri.hostname,uri.port or (443 if uri.scheme=="https" else 80))
        if hp not in allowed:return original_open(self,fullurl,data,*args,**kwargs)
        if hp in allowed:
            if req.get_method() not in ("GET","HEAD") or data is not None or getattr(req,"data",None) is not None or (uri.path or "/")+("?"+uri.query if uri.query else "") not in allowed[hp]:
                raise URLError("Not an approved public read fixture")
            for k in ("Authorization","Proxy-Authorization","Cookie"):
                if hasattr(req,"remove_header"):req.remove_header(k)
                else:
                    req.headers.pop(k,None);req.unredirected_hdrs.pop(k,None)
        return original_open(self,req,data,*args,**kwargs)
    urlreq.OpenerDirector.open=guarded_open
