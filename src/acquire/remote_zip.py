"""Read members of a remote zip archive with HTTP range requests, without downloading it.

Zenodo serves byte ranges, so the central directory and single members of a multi-GB
archive can be fetched on their own. Used for the Maxwell et al. 2023 mangrove map and
the Maxwell et al. 2024 tidal-marsh map, which are distributed only as zipped tiles."""
import io, time, zipfile, urllib.request


class HTTPRange(io.RawIOBase):
    def __init__(self, url):
        self.url = url; self.p = 0
        head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=120)
        self.n = int(head.headers["Content-Length"])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.p

    def seek(self, off, whence=0):
        self.p = {0: off, 1: self.p + off, 2: self.n + off}[whence]; return self.p

    def readinto(self, b):
        if self.p >= self.n:
            return 0
        end = min(self.p + len(b), self.n) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.p}-{end}"})
        for attempt in range(6):                    # Zenodo drops long reads now and then
            try:
                d = urllib.request.urlopen(req, timeout=300).read()
                if len(d) == end - self.p + 1:
                    break
            except Exception:
                if attempt == 5:
                    raise
            time.sleep(5 * (attempt + 1))
        b[:len(d)] = d; self.p += len(d); return len(d)


def open_zip(url):
    return zipfile.ZipFile(io.BufferedReader(HTTPRange(url), buffer_size=1 << 20))
