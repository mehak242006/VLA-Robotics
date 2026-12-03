"""Inspect one official LIBERO demonstration without downloading the full shard."""
import argparse
import io
import json
from pathlib import Path
import re

URL = ("https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/main/libero_spatial/"
       "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5")
SIZE = 508779600
BLOCK = 65536
BUDGET = 16 * 1024 * 1024

class RangeFile(io.RawIOBase):
    """Bounded seekable HTTP reader that refuses full-file responses."""
    def __init__(self, session):
        self.session, self.offset, self.blocks, self.downloaded = session, 0, {}, 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.offset

    def seek(self, position, whence=0):
        self.offset = (0,self.offset,SIZE)[whence]+position
        return self.offset

    def read(self, size=-1):
        size = min(size if size>=0 else SIZE, SIZE-self.offset)
        chunks = []
        while size>0:
            index, offset = divmod(self.offset,BLOCK)
            if index not in self.blocks:
                lo,hi=index*BLOCK,min((index+1)*BLOCK,SIZE)-1
                if self.downloaded+hi-lo+1 > BUDGET:
                    raise OSError("sample byte budget exceeded")
                with self.session.get(URL, params={"download":"true","block":str(index)},
                                      headers={"Range":f"bytes={lo}-{hi}"},stream=True,timeout=15) as resp:
                    if resp.status_code!=206 or not resp.headers.get("Content-Range","").startswith(f"bytes {lo}-{hi}/"):
                        raise OSError(f"Server did not honor requested byte range (HTTP {resp.status_code})")
                    self.blocks[index]=resp.raw.read(hi-lo+1)
                    if len(self.blocks[index])!=hi-lo+1:
                        raise OSError("Incomplete byte range")
                self.downloaded+=hi-lo+1
            n=min(size,len(self.blocks[index])-offset)
            chunks.append(self.blocks[index][offset:offset+n])
            size-=n
            self.offset+=n
        return b"".join(chunks)

    def readinto(self, b):
        data=self.read(len(b))
        b[:len(data)]=data
        return len(data)

def main():
    import h5py
    import requests
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("outputs/libero-sample.json"))
    args=parser.parse_args()
    with requests.Session() as session:
        remote=RangeFile(session)
        with h5py.File(remote,"r") as h:
            root=h["data"]
            name=sorted(root)[0]
            demo=root[name]
            fields={}
            demo.visititems(lambda name,obj: fields.update({name:{"shape":obj.shape,"dtype":str(obj.dtype)}})
                            if isinstance(obj,h5py.Dataset) else None)
            report={"source":URL,"shard_bytes":SIZE,"downloaded_bytes":remote.downloaded,
                    "episode_count":len(root),"episode":name,"fields":fields,
                    "root_attribute_names":list(root.attrs),"episode_attribute_names":list(demo.attrs),
                    "initial_action":demo["actions"][0].tolist(),
                    "task_language_from_filename":"pick up the black bowl between the plate and the ramekin and place it on the plate"}
            report["downloaded_bytes"]=remote.downloaded
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
