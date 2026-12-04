"""Reconstruct bounded-pressure stdout frames from normal platform log output."""
import argparse
import base64
import gzip
import hashlib
import html
import json
from pathlib import Path


def log_lines(value):
    if isinstance(value,str):
        for line in value.splitlines():
            try:parsed=json.loads(line)
            except ValueError:
                yield line
                continue
            if isinstance(parsed,(dict,list)):
                yield from log_lines(parsed)
            else:
                yield line
    elif isinstance(value,list):
        for part in value:yield from log_lines(part)
    elif isinstance(value,dict):
        for key,part in value.items():
            if key in("log","message","content","lines","data","logs","items","packs"):
                yield from log_lines(part)


def reconstruct(text, selected_sha=None):
    try:source=json.loads(text)
    except ValueError:source=text
    manifests={};frames={}
    for line in log_lines(source):
        for marker,target in(("NAVI_CACHE_PRESSURE_RAW_MANIFEST=",manifests),("NAVI_CACHE_PRESSURE_RAW_PART=",frames)):
            offset=line.find(marker)
            if offset<0:continue
            value,_=json.JSONDecoder().raw_decode(line[offset+len(marker):])
            sha=value["raw_sha256"]
            if marker.endswith("MANIFEST="):
                if sha in manifests and manifests[sha]!=value:raise ValueError("conflicting_manifest")
                manifests[sha]=value
            else:
                parts=frames.setdefault(sha,{})
                index=value["index"]
                if index in parts and parts[index]!=value:raise ValueError("conflicting_frame")
                parts[index]=value
    if selected_sha is None:
        if len(manifests)!=1:raise ValueError("select_one_report_sha")
        selected_sha=next(iter(manifests))
    manifest=manifests[selected_sha];parts=frames.get(selected_sha,{})
    if set(parts)!=set(range(manifest["parts"])):raise ValueError("missing_frames")
    compressed=base64.b64decode("".join(parts[i]["data"]for i in range(manifest["parts"])),validate=True)
    if hashlib.sha256(compressed).hexdigest()!=manifest["gzip_sha256"]:raise ValueError("gzip_sha256_mismatch")
    raw=gzip.decompress(compressed)
    if len(raw)!=manifest["raw_bytes"]or hashlib.sha256(raw).hexdigest()!=selected_sha:raise ValueError("raw_sha256_mismatch")
    return json.loads(raw),manifest


def reconstruct_pages(pages, selected_sha=None):
    """Official descending file pages. Reject gaps before rebuilding raw frames."""
    records={};total=None
    for page in pages:
        response=page.get("response",page)
        if response.get("success") is False:raise ValueError("page_request_failed")
        value=response["data"]
        current=int(value["currentPage"]);count=int(value["total"])
        if not 1<=count<=128 or not 1<=current<=count:raise ValueError("page_bounds")
        if total is not None and total!=count:raise ValueError("file_changed_during_paging")
        total=count
        if not isinstance(value["lines"],str):raise ValueError("page_content_type")
        if current in records and records[current]!=value["lines"]:raise ValueError("conflicting_page")
        records[current]=value["lines"]
    if total is None or set(records)!=set(range(1,total+1)):raise ValueError("missing_pages")
    # Descending pages split file bytes, not JSONL records. Do not add separators.
    chunks=[records[i]for i in range(total,0,-1)]
    sizes={int(p["request"]["fsize"])for p in pages if "request"in p and "fsize"in p["request"]}
    if len(sizes)>1:raise ValueError("file_size_changed_during_paging")
    if sizes:
        expected=next(iter(sizes));observed=sum(len(c.encode())for c in chunks)
        if observed==expected+total-1 and total>1:
            # The official file API uses inclusive endpoints: each older page
            # repeats exactly the first byte of the following page. Require
            # exact matches and the original file size, then verify frame SHA.
            if any(not a or not b or a[-1]!=b[0] or ord(a[-1])>127 for a,b in zip(chunks,chunks[1:])):
                raise ValueError("official_page_overlap_mismatch")
            chunks=[c[:-1]for c in chunks[:-1]]+chunks[-1:]
        if sum(len(c.encode())for c in chunks)!=expected:raise ValueError("official_file_size_mismatch")
    text=html.unescape("".join(chunks))
    if len(text.encode())>32*1024*1024:raise ValueError("log_size_bound")
    return reconstruct(text,selected_sha)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("input",type=Path);parser.add_argument("output",type=Path);parser.add_argument("--sha256")
    args=parser.parse_args();report,manifest=reconstruct(args.input.read_text(),args.sha256)
    args.output.write_text(json.dumps(report,indent=2)+"\n");args.output.chmod(0o600)
    print(json.dumps(dict(status="RAW_RECONSTRUCTED_SHA256_VERIFIED",report_status=report["status"],raw_sha256=manifest["raw_sha256"],parts=manifest["parts"])))


if __name__=="__main__":main()
