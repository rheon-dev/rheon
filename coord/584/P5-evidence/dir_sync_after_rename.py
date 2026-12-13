"""P5: the syscalls of atomic.rs's commit_durable, in order, on a directory the
process may write and search but not read (mode 0o300).

commit():   open(tmp, O_WRONLY) + fsync; rename(tmp, dest)
sync_dir(): open(dir, O_RDONLY) + fsync      <- after the rename
"""
import os, tempfile, errno

root = tempfile.mkdtemp(prefix="p5-dirsync-")
d = os.path.join(root, "state")
os.mkdir(d)
dest = os.path.join(d, "run.checkpoint")
with open(dest, "wb") as f:
    f.write(b"OLD")
os.chmod(d, 0o300)  # write + search, no read
try:
    tmp = os.path.join(d, ".run.checkpoint.tmp1-0")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.write(fd, b"NEW")
    os.fsync(fd)
    os.close(fd)
    os.rename(tmp, dest)
    print("rename: ok")
    try:
        dfd = os.open(d, os.O_RDONLY)
        os.fsync(dfd)
        os.close(dfd)
        print("sync_dir: ok")
    except OSError as e:
        print("sync_dir: FAILED", errno.errorcode[e.errno], "-> save_checkpoint returns Err")
    with open(dest, "rb") as f:
        print("destination now holds:", f.read())
finally:
    os.chmod(d, 0o700)
    for n in os.listdir(d):
        os.remove(os.path.join(d, n))
    os.rmdir(d)
    os.rmdir(root)
