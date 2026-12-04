"""Reconstruct bounded-pressure stdout frames from normal platform log output."""
import argparse
import base64
import gzip
import hashlib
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


def main():
    parser=argparse.ArgumentParser();parser.add_argument("input",type=Path);parser.add_argument("output",type=Path);parser.add_argument("--sha256")
    args=parser.parse_args();report,manifest=reconstruct(args.input.read_text(),args.sha256)
    args.output.write_text(json.dumps(report,indent=2)+"\n");args.output.chmod(0o600)
    print(json.dumps(dict(status="RAW_RECONSTRUCTED_SHA256_VERIFIED",report_status=report["status"],raw_sha256=manifest["raw_sha256"],parts=manifest["parts"])))


if __name__=="__main__":main()
