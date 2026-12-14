"""Drain legacy controller log pipes until their existing server exits.

Used only to repair the currently running pre-fix server without restarting
controllers. New launches send output straight to /dev/null instead.
"""
import os
from pathlib import Path
import select
import sys


def main(pid, descriptors):
    process=Path('/proc')/str(pid)
    identity=(process/'stat').read_text().rsplit(')',1)[1].split()[19]
    opened=[os.open(str(process/'fd'/str(fd)),os.O_RDONLY|os.O_NONBLOCK) for fd in descriptors]
    try:
        while opened and process.exists():
            try:
                if (process/'stat').read_text().rsplit(')',1)[1].split()[19]!=identity:break
            except FileNotFoundError:break
            ready,_,_=select.select(opened,[],[],.5)
            for fd in ready:
                try:
                    if not os.read(fd,65536):
                        opened.remove(fd);os.close(fd)
                except BlockingIOError:pass
    finally:
        for fd in opened:os.close(fd)


if __name__=='__main__':main(int(sys.argv[1]),[int(value) for value in sys.argv[2:]])
