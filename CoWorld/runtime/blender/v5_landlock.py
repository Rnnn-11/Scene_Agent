"""Linux x86-64 launcher for hosts without user namespaces. Never imports scene code."""

import ctypes as c
import errno
import os
import platform
import sys
import termios


class PathRule(c.Structure):
    _pack_ = 1
    _fields_ = [('access', c.c_uint64), ('fd', c.c_int32)]


class Argument(c.Structure):
    _fields_ = [('arg', c.c_uint), ('op', c.c_uint), ('mask', c.c_uint64), ('value', c.c_uint64)]


def checked(result):
    if result < 0:
        code = c.get_errno() if result == -1 else -result
        raise OSError(code, os.strerror(code))
    return result


def confine_files(executable, worker, inputs, outputs, scratch, resources, *, gpu_capture=False):
    if sys.platform != 'linux' or platform.machine() != 'x86_64':
        raise RuntimeError('V5 Landlock launcher requires Linux x86-64')
    libc = c.CDLL(None, use_errno=True)
    checked(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
    create, add, restrict = 444, 445, 446
    abi = checked(libc.syscall(create, 0, 0, 1))
    if abi < 1:
        raise RuntimeError('Landlock unavailable')
    # Handle every filesystem right up through TRUNCATE and IOCTL_DEV when available.
    bits = 13 + int(abi >= 2) + int(abi >= 3) + int(abi >= 5)
    ruleset = c.c_uint64((1 << bits) - 1)
    fd = checked(libc.syscall(create, c.byref(ruleset), c.sizeof(ruleset), 0))

    def allow(path, rights):
        handle = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            checked(libc.syscall(add, fd, 1, c.byref(PathRule(rights, handle)), 0))
        finally:
            os.close(handle)

    execute, write, read, listing = 1, 2, 4, 8
    allow(executable, read | execute)
    allow('/lib64/ld-linux-x86-64.so.2', read | execute)
    allow(worker, read)
    allow(inputs, read | listing)
    # Regular files and directories only. No device nodes, symlinks or cross-directory links.
    writable = read | listing | write | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8)
    if abi >= 3:
        writable |= 1 << 14
    for folder in (outputs, scratch):
        allow(folder, writable)
    for folder in resources:
        allow(folder, read | listing)
    for filename in ('/etc/ld.so.cache', '/dev/urandom', '/dev/random'):
        if os.path.isfile(filename) or filename.startswith('/dev/'):
            allow(filename, read)
    allow('/dev/null', read | write)
    if gpu_capture:
        import glob as _glob

        trunc = (1 << 14) if abi >= 3 else 0
        dev_rights = read | write | ((1 << 15) if abi >= 5 else 0)
        for pat in (
            '/dev/nvidia[0-9]*',
            '/dev/nvidiactl',
            '/dev/nvidia-uvm',
            '/dev/nvidia-uvm-tools',
            '/dev/nvidia-modeset',
            '/dev/nvidia-caps/*',
            '/dev/dri/*',
        ):
            for dev in _glob.glob(pat):
                if os.path.exists(dev):
                    allow(dev, dev_rights)
        for folder in (
            '/dev/nvidia-caps',
            '/dev/dri',
            '/proc/driver/nvidia',
            '/sys/bus/pci',
            '/sys/devices',
            '/sys/module/nvidia',
            '/sys/module/nvidia_uvm',
            '/etc/OpenCL',
        ):
            if os.path.isdir(folder):
                allow(folder, read | listing)
        # libcuda sets internal worker thread names via /proc/self/task/<tid>/comm.
        # Confine /proc access to our own PID plus static system info files (never whole /proc or /dev/shm).
        own_proc = f'/proc/{os.getpid()}'
        if os.path.isdir(own_proc):
            allow(own_proc, read | listing | write | trunc)
        for pfile in ('/proc/cpuinfo', '/proc/meminfo', '/proc/stat', '/proc/filesystems'):
            if os.path.isfile(pfile):
                allow(pfile, read)
    checked(libc.syscall(restrict, fd, 0))
    os.close(fd)


def confine_syscalls(*, gpu_capture=False):
    # Deny by default. No network, new processes, namespace operations, signals to
    # other processes, tracing, metadata changes or alternate I/O interfaces.
    lib = c.CDLL('libseccomp.so.2', use_errno=True)
    lib.seccomp_init.restype = c.c_void_p
    lib.seccomp_rule_add_array.argtypes = [
        c.c_void_p,
        c.c_uint32,
        c.c_int,
        c.c_uint,
        c.POINTER(Argument),
    ]
    lib.seccomp_load.argtypes = [c.c_void_p]
    deny, allow = 0x00050000, 0x7FFF0000
    ctx = lib.seccomp_init(deny | errno.EPERM)
    if not ctx:
        raise RuntimeError('seccomp_init failed')

    def rule(name, action=allow, arg=None):
        number = lib.seccomp_syscall_resolve_name(name.encode())
        if number < 0:
            if name == 'clone3':
                number = 435
            else:
                return
        checked(
            lib.seccomp_rule_add_array(
                ctx, action, number, int(arg is not None), c.byref(arg) if arg is not None else None
            )
        )

    for name in """
        read write close lseek pread64 pwrite64 readv writev preadv pwritev
        mmap mprotect munmap brk mremap madvise msync mincore mlock munlock
        rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack rt_sigtimedwait
        stat fstat lstat newfstatat statx statfs fstatfs getdents getdents64
        access faccessat faccessat2 readlink readlinkat getcwd chdir fchdir
        mkdir mkdirat rmdir unlink unlinkat rename renameat renameat2
        ftruncate fsync fdatasync fadvise64 flock fcntl dup dup2 dup3
        pipe pipe2 poll ppoll select pselect6 epoll_create1 epoll_ctl epoll_wait
        eventfd2 futex futex_waitv set_tid_address set_robust_list rseq
        sched_getaffinity sched_yield sched_getparam sched_getscheduler
        sched_get_priority_max sched_get_priority_min getcpu get_mempolicy
        getpid getppid gettid getuid geteuid getgid getegid getgroups
        getpgrp getrlimit getrusage times sysinfo uname arch_prctl
        getrandom clock_gettime clock_getres gettimeofday time nanosleep
        clock_nanosleep restart_syscall umask exit exit_group execve
    """.split():
        rule(name)
    # glibc retries clone with explicit flags when clone3 is unavailable.
    rule('clone3', deny | errno.ENOSYS)
    rule('clone', arg=Argument(0, 7, 0x10000, 0x10000))  # CLONE_THREAD
    rule('prlimit64', arg=Argument(0, 4, 0, 0))  # own process only
    if gpu_capture:
        # Trusted render-only capture with CUDA/OptiX requires NVIDIA driver ioctl and
        # an abstract AF_UNIX cuda-uvmfd socket (no AF_INET/AF_INET6 networking, no SysV SHM).
        for name in ('ioctl', 'prctl', 'sched_setaffinity'):
            rule(name)
        rule('socket', arg=Argument(0, 4, 1, 0))  # AF_UNIX only
        for name in (
            'bind', 'listen', 'accept', 'accept4', 'connect', 'shutdown',
            'getsockopt', 'setsockopt', 'getsockname', 'sendmsg', 'recvmsg', 'sendto', 'recvfrom',
        ):
            rule(name)
    else:
        rule('ioctl', arg=Argument(1, 4, termios.FIOCLEX, 0))
    for name, index in (('open', 1), ('openat', 2)):
        # On older kernels Landlock does not check truncation on read-only opens.
        rule(name, arg=Argument(index, 7, os.O_TRUNC, 0))
        for mode in (os.O_WRONLY, os.O_RDWR):
            rule(name, arg=Argument(index, 7, os.O_ACCMODE, mode))
    checked(lib.seccomp_load(ctx))


if __name__ == '__main__':
    exe, worker, inputs, outputs, scratch, action, *resources = sys.argv[1:]
    print('[V5] applying Landlock and seccomp', flush=True)
    os.chdir(inputs)
    os.umask(0o077)
    # Load the trusted filter library before applying the file policy.
    seccomp = c.CDLL('libseccomp.so.2')
    gpu_capture = action == 'capture' and os.environ.get('COWORLD_LANDLOCK_GPU') == '1'
    confine_files(exe, worker, inputs, outputs, scratch, resources, gpu_capture=gpu_capture)
    confine_syscalls(gpu_capture=gpu_capture)
    print('[V5] sandbox ready, starting Blender', flush=True)
    os.environ['COWORLD_LANDLOCK_WORKER'] = '1'
    try:
        threads = max(1, min(16, int(os.environ.get('COWORLD_BLENDER_THREADS', '4'))))
    except (TypeError, ValueError):
        threads = 4
    os.execv(
        exe,
        [
            exe,
            '-b',
            '-noaudio',
            '-t',
            str(threads),
            '--factory-startup',
            '--disable-autoexec',
            '--python-exit-code',
            '1',
            '--python',
            worker,
            '--',
            inputs,
            outputs,
            action,
        ],
    )
