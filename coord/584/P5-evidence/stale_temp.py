"""P5: atomic.rs's temp naming, `.{name}.tmp{pid}-{seq}` with seq from 0 in each
process, created O_EXCL. A process of a fixed pid (pid 1 in a container) killed
mid-save leaves its temporary; the next process's first save meets it and
passes over it (2.0.0's File::create truncated and reused it). Count what is
left after N restarts, and the try at which create gives up (TEMP_TRIES=1024)."""
import os, tempfile
d = tempfile.mkdtemp(prefix="p5-tmp-")
PID, TEMP_TRIES = 1, 1024
def create(dest):
    name = os.path.basename(dest); seq = 0; tries = 0
    while True:
        tmp = os.path.join(d, f".{name}.tmp{PID}-{seq}"); seq += 1
        try:
            return os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            if tries >= TEMP_TRIES: raise
            tries += 1
dest = os.path.join(d, "bank.state")
n = 0
try:
    while True:
        os.close(create(dest))   # the process is killed before commit: the temp stays
        n += 1
except FileExistsError:
    pass
print("restarts killed mid-save before every later save fails with AlreadyExists:", n)
print("temporaries left beside the destination:", len(os.listdir(d)))
for f in os.listdir(d): os.remove(os.path.join(d, f))
os.rmdir(d)
