import requests
import tarfile
import os
try:
    import zstandard as zstd  # for .zst streaming
except Exception:
    zstd = None

class _PrependStream:
    def __init__(self, head: bytes, tail):
        self._head = memoryview(head)
        self._pos = 0
        self._tail = tail
    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            prefix = self._head[self._pos:].tobytes()
            self._pos = len(self._head)
            rest = self._tail.read()
            return prefix + (rest or b"")
        remaining = len(self._head) - self._pos
        if remaining > 0:
            take = min(n, remaining)
            start = self._pos
            self._pos += take
            prefix = self._head[start:self._pos].tobytes()
            if take == n:
                return prefix
            rest = self._tail.read(n - take)
            return prefix + (rest or b"")
        return self._tail.read(n)
    def readable(self):
        return True
    def close(self):
        try:
            self._tail.close()
        except Exception:
            pass

def _open_tar_stream(response):
    """Return a tarfile object in streaming mode from an HTTP response.

    Sniffs zstd magic bytes to decide decompression.
    """
    head = response.raw.read(4)
    stream = _PrependStream(head, response.raw)
    is_zst = ((head == b"\x28\xb5\x2f\xfd") or 
             ('zstd' in response.headers.get('Content-Type', '').lower()) or 
             ('zstd' in response.headers.get('Content-Encoding', '').lower()))
    if is_zst:
        if zstd is None:
            raise RuntimeError("zstandard is required for .zst archives. Install with: pip install zstandard")
        dctx = zstd.ZstdDecompressor()
        reader = dctx.stream_reader(stream)
        return tarfile.open(fileobj=reader, mode="r|")
    return tarfile.open(fileobj=stream, mode="r|*")


def extract_folder_from_tar(url, folder_name, output_dir):
    """
    Stream a .tar or .tar.gz file from the internet and extract only a target folder.
    Processes members as they're streamed, without downloading the entire file first.

    Args:
        url (str): URL of the .tar or .tar.gz file
        folder_name (str): Folder (prefix) inside the tar to extract
        output_dir (str): Local output directory to extract to
    """
    # Normalize prefix
    if not folder_name.endswith('/'):
        folder_name = folder_name + '/'
    
    print(f"Streaming tar file from {url}...")
    response = requests.get(url, stream=True)
    response.raise_for_status()
    print("Opening tar archive in streaming mode...")
    with _open_tar_stream(response) as tar:
        extracted = 0
        for member in tar:
            if member.name.startswith(folder_name):
                # Extract this member immediately
                tar.extract(member, path=output_dir)
                extracted += 1
                if extracted % 10 == 0:
                    print(f"  Extracted {extracted} files...")
        
        if extracted == 0:
            print(f"❌ Folder '{folder_name}' not found in tar.")
        else:
            print(f"✅ Extracted {extracted} files to: {os.path.abspath(output_dir)}")


# Support extracting multiple folders (prefixes)
def extract_folders_from_tar(url, folder_names, output_dir):
    """
    Stream a .tar or .tar.gz file from the internet and extract only target folders.
    Processes members as they're streamed, without downloading the entire file first.

    Args:
        url (str): URL of the .tar or .tar.gz file
        folder_names (list[str]): List of folder prefixes inside the tar to extract
        output_dir (str): Local output directory to extract to
    """
    # Normalize prefixes to ensure they end with '/'
    normalized = []
    for p in folder_names:
        if not p.endswith('/'):
            p = p + '/'
        normalized.append(p)
    
    print(f"Streaming tar file from {url}...")
    response = requests.get(url, stream=True)
    response.raise_for_status()
    print("Opening tar archive in streaming mode...")
    with _open_tar_stream(response) as tar:
        extracted = 0
        for member in tar:
            name = member.name
            # Check if this member matches any of our prefixes
            for pref in normalized:
                if name.startswith(pref):
                    # Extract this member immediately
                    tar.extract(member, path=output_dir)
                    extracted += 1
                    if extracted % 10 == 0:
                        print(f"  Extracted {extracted} files...")
                    break  # Move to next member
        
        if extracted == 0:
            print(f"❌ None of the requested {len(normalized)} folder(s) were found in the tar.")
        else:
            print(f"✅ Extracted {extracted} files from {len(normalized)} folder(s) to: {os.path.abspath(output_dir)}")


# Example usage
if __name__ == "__main__":
    url = "https://zenodo.org/records/10891137/files/BigEarthNet-S2.tar.zst?download=1"
    output_dir = "./output"
    os.makedirs(output_dir, exist_ok=True)

    # Single folder example
    # folder_name = "BigEarthNet-S2/S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP/S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_50_42"
    # extract_folder_from_tar(url, folder_name, output_dir)

    # Multiple folders example
    folder_list = [
        "BigEarthNet-S2/S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP/S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_50_42",
        "BigEarthNet-S2/S2A_MSIL2A_20170818T103021_N9999_R108_T32TMT/S2A_MSIL2A_20170818T103021_N9999_R108_T32TMT_15_59",
    ]
    extract_folders_from_tar(url, folder_list, output_dir)
