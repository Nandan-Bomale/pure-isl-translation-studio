import urllib.request
import re

url = "https://data.mendeley.com/datasets/kcmpdxky7p/1"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})

try:
    with urllib.request.urlopen(req, timeout=10) as resp:
        html = resp.read().decode("utf-8")
        links = re.findall(r'href=[\'"]([^\'"]+)[\'"]', html)
        downloads = [l for l in links if any(k in l.lower() for k in ["download", "zip", "tar", "api"])]
        print("Found links:")
        for d in set(downloads):
            print(" ", d)
except Exception as e:
    print("Error:", e)
