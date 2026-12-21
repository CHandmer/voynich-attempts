"""Emulation of the Java runtime behaviour the generator depends on.

- JavaRandom: java.util.Random (48-bit LCG), all public draw methods.
- string_hash: java.lang.String.hashCode().
- JHashMap / JHashSet: java.util.HashMap (JDK 8+) iteration order, including
  table sizing (tableSizeFor), resize with lo/hi split, clear() keeping the table,
  first-key-wins on re-put, and the treeifyBin() resize for small tables.
- f32: round a Python float to IEEE single precision (Java float).
"""
import struct
from decimal import Decimal, ROUND_HALF_EVEN

MASK48 = (1 << 48) - 1
MULT = 0x5DEECE66D
ADDEND = 0xB


def to_int32(x):
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x & 0x80000000 else x


def to_int64(x):
    x &= 0xFFFFFFFFFFFFFFFF
    return x - (1 << 64) if x & 0x8000000000000000 else x


class JavaRandom:
    """Bit-exact java.util.Random."""

    def __init__(self, seed):
        self.set_seed(seed)
        self.calls = 0  # number of next() calls, for debugging

    def set_seed(self, seed):
        self.seed = (seed ^ MULT) & MASK48

    def next(self, bits):
        self.calls += 1
        self.seed = (self.seed * MULT + ADDEND) & MASK48
        return to_int32(self.seed >> (48 - bits))

    def next_int(self, bound=None):
        if bound is None:
            return self.next(32)
        if bound <= 0:
            raise ValueError("bound must be positive")
        r = self.next(31)
        m = bound - 1
        if (bound & m) == 0:  # power of two
            return to_int32((bound * r) >> 31)
        u = r
        while True:
            r = u % bound
            if to_int32(u - r + m) >= 0:
                return r
            u = self.next(31)

    def next_long(self):
        return to_int64((self.next(32) << 32) + self.next(32))

    def next_boolean(self):
        return self.next(1) != 0

    def next_double(self):
        return ((self.next(26) << 27) + self.next(27)) * (1.0 / (1 << 53))

    def next_float(self):
        return self.next(24) / float(1 << 24)


def string_hash(s):
    h = 0
    for ch in s:
        h = (31 * h + ord(ch)) & 0xFFFFFFFF
    return to_int32(h)


def spread(h):
    """HashMap.hash(): h ^ (h >>> 16)."""
    u = h & 0xFFFFFFFF
    return u ^ (u >> 16)


def table_size_for(cap):
    n = 1
    while n < cap:
        n <<= 1
    return min(max(n, 1), 1 << 30)


TREEIFY_EVENTS = []  # non-empty if a bin would have become a red-black tree (order then unverified)


class JHashMap:
    """java.util.HashMap with faithful iteration order.

    Keys must provide java_hash() (an int32) and Python equality matching Java equals().
    Plain str keys are also accepted (String.hashCode is used).
    """

    TREEIFY_THRESHOLD = 8
    MIN_TREEIFY_CAPACITY = 64

    __slots__ = ("table", "size", "threshold", "_init_cap", "_index", "treeified", "_keys")

    def __init__(self, initial_capacity=None):
        self.table = None
        self.size = 0
        if initial_capacity is None:
            self._init_cap = 0  # default: 16 on first put
            self.threshold = 0
        else:
            self._init_cap = table_size_for(initial_capacity) if initial_capacity > 0 else 1
            self.threshold = self._init_cap
        self._index = {}  # key -> [key, value] (fast lookup)
        self.treeified = False
        self._keys = None  # cached iteration order

    @staticmethod
    def _hash(key):
        h = key.java_hash() if hasattr(key, "java_hash") else string_hash(key)
        return spread(h)

    def _resize(self):
        old = self.table
        old_cap = 0 if old is None else len(old)
        old_thr = self.threshold
        if old_cap > 0:
            new_cap = old_cap << 1
            new_thr = old_thr << 1 if old_cap >= 16 else int(new_cap * 0.75)
        elif old_thr > 0:
            new_cap = old_thr
            new_thr = int(new_cap * 0.75)
        else:
            new_cap = 16
            new_thr = 12
        if old_cap > 0 and old_cap < 16:
            new_thr = int(new_cap * 0.75)
        self.threshold = new_thr
        new_tab = [None] * new_cap
        if old is not None:
            for j, b in enumerate(old):
                if not b:
                    continue
                lo, hi = [], []
                for e in b:
                    (hi if (e[2] & old_cap) else lo).append(e)
                if lo:
                    new_tab[j] = lo
                if hi:
                    new_tab[j + old_cap] = hi
        self.table = new_tab

    def put(self, key, value):
        ent = self._index.get(key)
        if ent is not None:
            ent[1] = value  # Java keeps the original key object
            return
        h = self._hash(key)
        if self.table is None or len(self.table) == 0:
            self._resize()
        tab = self.table
        i = (len(tab) - 1) & h
        e = [key, value, h]
        b = tab[i]
        if b is None:
            tab[i] = [e]
        else:
            b.append(e)
            if len(b) >= self.TREEIFY_THRESHOLD + 1:  # binCount >= TREEIFY_THRESHOLD - 1
                if len(tab) < self.MIN_TREEIFY_CAPACITY:
                    self._resize()
                else:
                    # A real tree bin would alter iteration order of later inserts.
                    self.treeified = True
                    TREEIFY_EVENTS.append(len(tab))
        self._index[key] = e
        self._keys = None
        self.size += 1
        if self.size > self.threshold:
            self._resize()

    def get(self, key, default=None):
        ent = self._index.get(key)
        return default if ent is None else ent[1]

    def __contains__(self, key):
        return key in self._index

    def __len__(self):
        return self.size

    def clear(self):
        if self.table is not None and self.size > 0:
            self.table = [None] * len(self.table)
        self.size = 0
        self._index.clear()
        self._keys = None

    def entries(self):
        if self.table is None:
            return
        for b in self.table:
            if b:
                for e in b:
                    yield e[0], e[1]

    def keys(self):
        """Iteration order of keySet() (a cached list; do not mutate)."""
        if self._keys is None:
            self._keys = [k for k, _ in self.entries()]
        return self._keys

    def key_for(self, key):
        """Return the stored key object equal to `key` (Java keeps the first one)."""
        ent = self._index.get(key)
        return None if ent is None else ent[0]


class JHashSet:
    """java.util.HashSet (backed by HashMap)."""

    def __init__(self, initial_capacity=None):
        if initial_capacity is None:
            self.map = JHashMap()
        else:
            self.map = JHashMap(initial_capacity)

    def add(self, key):
        if key in self.map:
            return False
        self.map.put(key, True)
        return True

    def __contains__(self, key):
        return key in self.map

    def __len__(self):
        return len(self.map)

    def clear(self):
        self.map.clear()

    def __iter__(self):
        return iter(self.map.keys())


def hashmap_key_order(keys, initial_capacity=None):
    """Iteration order of HashMap<String,...> built by putting `keys` in order."""
    m = JHashMap(initial_capacity)
    for k in keys:
        m.put(k, True)
    return m.keys()


_F = struct.Struct("f")


def f32(x):
    return _F.unpack(_F.pack(x))[0]


def f32_div(a, b):
    """(float) a / (float) b for ints a, b (Java semantics incl. NaN/inf)."""
    fa, fb = f32(float(a)), f32(float(b))
    if fb == 0.0:
        if fa == 0.0 or fa != fa:
            return float("nan")
        return float("inf") if fa > 0 else float("-inf")
    return f32(fa / fb)


def java_number_format(x, max_frac=3):
    """NumberFormat.getNumberInstance(Locale.ENGLISH).format(double): HALF_EVEN, grouping."""
    if x != x:
        return "NaN"  # Java prints U+FFFD for NaN; not reached in practice
    if x in (float("inf"), float("-inf")):
        return "∞" if x > 0 else "-∞"
    d = Decimal(x).quantize(Decimal(1).scaleb(-max_frac), rounding=ROUND_HALF_EVEN)
    neg = d < 0
    d = abs(d)
    s = format(d, "f")
    if "." in s:
        ip, fp = s.split(".")
        fp = fp.rstrip("0")
    else:
        ip, fp = s, ""
    ip = f"{int(ip):,}"
    out = ip + ("." + fp if fp else "")
    if neg and out.strip("0.,") != "":
        out = "-" + out
    return out
