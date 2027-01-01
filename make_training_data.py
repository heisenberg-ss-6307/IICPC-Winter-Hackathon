"""Original synthetic code-to-question examples. No candidate data is used.

Covers Python, JavaScript and Go across understanding, design_reasoning,
ownership and job_fit, including edge cases, error handling, state and
concurrency, complexity, security/validation and data pipelines.
"""
import json
import re
import textwrap
from collections import Counter
from pathlib import Path

AREAS = ('understanding', 'design_reasoning', 'ownership', 'job_fit')


def code(text):
    return textwrap.dedent(text).strip()


examples = [
    # ---------------- understanding (13) ----------------
    ('parse_port', code('''
        def parse_port(raw):
            try:
                port = int(raw)
            except (TypeError, ValueError):
                return 8080
            if not 1 <= port <= 65535:
                raise ValueError("port out of range")
            return port
    '''), 'understanding', 'How does parse_port handle non-numeric input versus an out-of-range port?'),
    ('merge_intervals', code('''
        def merge_intervals(intervals):
            if not intervals:
                return []
            ordered = sorted(intervals)
            merged = [list(ordered[0])]
            for start, end in ordered[1:]:
                if start <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], end)
                else:
                    merged.append([start, end])
            return merged
    '''), 'understanding', 'How does merge_intervals combine overlapping intervals after sorting?'),
    ('TokenBucket', code('''
        import threading
        import time

        class TokenBucket:
            def __init__(self, rate, capacity):
                self.rate = rate
                self.capacity = capacity
                self.tokens = capacity
                self.updated = time.monotonic()
                self.lock = threading.Lock()

            def allow(self, cost=1):
                with self.lock:
                    now = time.monotonic()
                    self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
                    self.updated = now
                    if self.tokens < cost:
                        return False
                    self.tokens -= cost
                    return True
    '''), 'understanding', 'How does TokenBucket.allow refill tokens and protect shared state?'),
    ('read_jsonl', code('''
        import json

        def read_jsonl(path):
            records = []
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    records.append(json.loads(line))
            return records
    '''), 'understanding', 'How does read_jsonl treat blank lines while parsing each record?'),
    ('hash_password', code('''
        import hashlib

        def hash_password(password, salt, iterations=600000):
            return hashlib.pbkdf2_hmac(
                "sha256", password.encode("utf-8"), salt, iterations
            ).hex()
    '''), 'understanding', 'How does hash_password use the salt and iteration count in PBKDF2?'),
    ('chunked', code('''
        def chunked(items, size):
            if size <= 0:
                raise ValueError("size must be positive")
            for start in range(0, len(items), size):
                yield items[start:start + size]
    '''), 'understanding', 'How does chunked handle an invalid size and yield successive slices?'),
    ('sum_positive', code('''
        def sum_positive(values):
            total = 0
            for value in values:
                if value > 0:
                    total += value
            return total
    '''), 'understanding', 'How does sum_positive filter values before adding them to total?'),
    ('debounce', code('''
        function debounce(fn, wait) {
          let timer = null;
          return (...args) => {
            clearTimeout(timer);
            timer = setTimeout(() => fn(...args), wait);
          };
        }
    '''), 'understanding', 'How does debounce use the timer variable when it is called repeatedly?'),
    ('parseConfig', code('''
        function parseConfig(raw) {
          let data;
          try {
            data = JSON.parse(raw);
          } catch (err) {
            throw new Error("invalid config JSON");
          }
          if (!data.name) throw new Error("missing name");
          return data;
        }
    '''), 'understanding', 'How does parseConfig respond to malformed JSON and a missing name field?'),
    ('groupBy', code('''
        function groupBy(items, keyFn) {
          const groups = new Map();
          for (const item of items) {
            const key = keyFn(item);
            if (!groups.has(key)) groups.set(key, []);
            groups.get(key).push(item);
          }
          return groups;
        }
    '''), 'understanding', 'How does groupBy build its Map using the keyFn result?'),
    ('dedupeIds', code('''
        function dedupeIds(ids) {
          const seen = new Set();
          const out = [];
          for (const id of ids) {
            const key = String(id).trim();
            if (!seen.has(key)) {
              seen.add(key);
              out.push(id);
            }
          }
          return out;
        }
    '''), 'understanding', 'How does dedupeIds use the seen Set while preserving the first occurrence?'),
    ('SafeCache', code('''
        type SafeCache struct {
            mu   sync.RWMutex
            data map[string]string
        }

        func (c *SafeCache) Get(key string) (string, bool) {
            c.mu.RLock()
            defer c.mu.RUnlock()
            value, ok := c.data[key]
            return value, ok
        }

        func (c *SafeCache) Set(key, value string) {
            c.mu.Lock()
            defer c.mu.Unlock()
            c.data[key] = value
        }
    '''), 'understanding', 'How does SafeCache use RWMutex in Get and Set?'),
    ('ReadLines', code('''
        func ReadLines(path string) ([]string, error) {
            file, err := os.Open(path)
            if err != nil {
                return nil, err
            }
            defer file.Close()
            var lines []string
            scanner := bufio.NewScanner(file)
            for scanner.Scan() {
                lines = append(lines, scanner.Text())
            }
            if err := scanner.Err(); err != nil {
                return nil, err
            }
            return lines, nil
        }
    '''), 'understanding', 'How does ReadLines handle file-open errors and scanner errors?'),

    # ---------------- design_reasoning (13) ----------------
    ('retry_with_backoff', code('''
        import time

        def retry_with_backoff(fn, attempts=3, base=0.5):
            last_error = None
            for attempt in range(attempts):
                try:
                    return fn()
                except Exception as exc:
                    last_error = exc
                    time.sleep(base * (2 ** attempt))
            raise last_error
    '''), 'design_reasoning', 'Why does retry_with_backoff increase the sleep delay exponentially and re-raise last_error?'),
    ('unique_in_order', code('''
        def unique_in_order(items):
            return list(dict.fromkeys(items))
    '''), 'design_reasoning', 'Why does unique_in_order use dict.fromkeys instead of a plain set?'),
    ('paginate', code('''
        def paginate(items, page, size):
            if page < 1 or size < 1:
                return []
            start = (page - 1) * size
            return items[start:start + size]
    '''), 'design_reasoning', 'Why does paginate return an empty list when page or size is below one?'),
    ('safe_divide', code('''
        def safe_divide(numerator, denominator):
            if denominator == 0:
                return None
            return numerator / denominator
    '''), 'design_reasoning', 'Why does safe_divide return None instead of raising on a zero denominator?'),
    ('TTLCache', code('''
        import time

        class TTLCache:
            def __init__(self, ttl):
                self.ttl = ttl
                self.items = {}

            def get(self, key):
                entry = self.items.get(key)
                if entry is None:
                    return None
                value, expires = entry
                if time.monotonic() >= expires:
                    del self.items[key]
                    return None
                return value

            def set(self, key, value):
                self.items[key] = (value, time.monotonic() + self.ttl)
    '''), 'design_reasoning', 'Why does TTLCache expire entries using time.monotonic instead of time.time?'),
    ('stream_rows', code('''
        import csv

        def stream_rows(path):
            with open(path, newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    yield row
    '''), 'design_reasoning', 'Why does stream_rows yield rows from a generator instead of returning a list?'),
    ('valid_email', code('''
        import re

        EMAIL = re.compile(r"^[^@\\s]+@[^@\\s]+\\.[^@\\s]+$")

        def valid_email(value):
            if not isinstance(value, str) or len(value) > 254:
                return False
            return EMAIL.fullmatch(value.strip()) is not None
    '''), 'design_reasoning', 'Why does valid_email enforce a length cap and use fullmatch on the regex?'),
    ('cloneDeep', code('''
        function cloneDeep(value) {
          if (typeof structuredClone === "function") {
            return structuredClone(value);
          }
          return JSON.parse(JSON.stringify(value));
        }
    '''), 'design_reasoning', 'Why does cloneDeep prefer structuredClone with a JSON fallback?'),
    ('fetchWithTimeout', code('''
        async function fetchWithTimeout(url, ms) {
          const controller = new AbortController();
          const timer = setTimeout(() => controller.abort(), ms);
          try {
            const response = await fetch(url, { signal: controller.signal });
            return response;
          } finally {
            clearTimeout(timer);
          }
        }
    '''), 'design_reasoning', 'Why does fetchWithTimeout pass an AbortController signal and clear the timer in finally?'),
    ('memoize', code('''
        function memoize(fn) {
          const cache = new Map();
          return (arg) => {
            const key = JSON.stringify(arg);
            if (!cache.has(key)) {
              cache.set(key, fn(arg));
            }
            return cache.get(key);
          };
        }
    '''), 'design_reasoning', 'Why does memoize serialize arguments with JSON.stringify before using the Map?'),
    ('normalizeId', code('''
        function normalizeId(id) {
          const cleaned = String(id).trim().toLowerCase();
          if (!/^[a-z0-9_-]{1,32}$/.test(cleaned)) {
            throw new Error("invalid id");
          }
          return cleaned;
        }
    '''), 'design_reasoning', 'Why does normalizeId trim and lowercase the id before running the validation regex?'),
    ('NewWorkerPool', code('''
        type WorkerPool struct {
            jobs chan func()
            wg   sync.WaitGroup
        }

        func NewWorkerPool(size int) *WorkerPool {
            pool := &WorkerPool{jobs: make(chan func(), size)}
            pool.wg.Add(size)
            for i := 0; i < size; i++ {
                go func() {
                    defer pool.wg.Done()
                    for job := range pool.jobs {
                        job()
                    }
                }()
            }
            return pool
        }
    '''), 'design_reasoning', 'Why does NewWorkerPool use a buffered jobs channel and a WaitGroup per worker?'),
    ('AtomicCounter', code('''
        type AtomicCounter struct {
            value atomic.Int64
        }

        func (c *AtomicCounter) Inc() int64 {
            return c.value.Add(1)
        }

        func (c *AtomicCounter) Load() int64 {
            return c.value.Load()
        }
    '''), 'design_reasoning', 'Why does AtomicCounter use atomic.Int64 instead of a mutex around a plain int64?'),

    # ---------------- ownership (13) ----------------
    ('dedupe_events', code('''
        def dedupe_events(events):
            seen = set()
            result = []
            for event in events:
                key = (event.get("type"), event.get("id"))
                if key not in seen:
                    seen.add(key)
                    result.append(event)
            return result
    '''), 'ownership', 'Which part of dedupe_events did you implement, especially how the seen key is built?'),
    ('load_config', code('''
        import json
        import os

        def load_config(path):
            with open(path, encoding="utf-8") as handle:
                config = json.load(handle)
            for key in ("HOST", "PORT"):
                if key in os.environ:
                    config[key.lower()] = os.environ[key]
            return config
    '''), 'ownership', 'Which portion of load_config did you write, particularly the environment overrides?'),
    ('RateLimiter', code('''
        import time

        class RateLimiter:
            def __init__(self, limit, window):
                self.limit = limit
                self.window = window
                self.hits = []

            def allow(self, now=None):
                now = time.monotonic() if now is None else now
                cutoff = now - self.window
                self.hits = [t for t in self.hits if t > cutoff]
                if len(self.hits) >= self.limit:
                    return False
                self.hits.append(now)
                return True
    '''), 'ownership', 'Which methods of RateLimiter did you personally implement, and how did you test allow?'),
    ('parse_filters', code('''
        def parse_filters(raw):
            filters = {}
            for part in raw.split(","):
                part = part.strip()
                if not part:
                    continue
                if "=" not in part:
                    raise ValueError("expected key=value")
                key, value = part.split("=", 1)
                if not key.isidentifier():
                    raise ValueError("invalid key")
                filters[key] = value
            return filters
    '''), 'ownership', 'Which validation checks in parse_filters did you add yourself?'),
    ('transaction', code('''
        from contextlib import contextmanager

        @contextmanager
        def transaction(conn):
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
    '''), 'ownership', 'Which parts of the transaction context manager did you implement around commit and rollback?'),
    ('createRouter', code('''
        function createRouter(routes) {
          const compiled = routes.map(([method, pattern, handler]) => ({
            method,
            regex: new RegExp("^" + pattern.replace(/:\\w+/g, "([^/]+)") + "$"),
            handler,
          }));
          return (method, path) => {
            for (const route of compiled) {
              if (route.method !== method) continue;
              const match = route.regex.exec(path);
              if (match) return route.handler(match.slice(1));
            }
            return null;
          };
        }
    '''), 'ownership', 'Which parts of createRouter did you implement, especially compiling the route patterns?'),
    ('validateForm', code('''
        function validateForm(values) {
          const errors = {};
          if (!values.email || !values.email.includes("@")) {
            errors.email = "invalid email";
          }
          if (!values.password || values.password.length < 8) {
            errors.password = "password too short";
          }
          if (values.age !== undefined && Number(values.age) < 18) {
            errors.age = "must be 18 or older";
          }
          return errors;
        }
    '''), 'ownership', 'Which validation branches in validateForm did you write yourself?'),
    ('retryAsync', code('''
        async function retryAsync(fn, retries = 3, delayMs = 200) {
          let lastError;
          for (let attempt = 0; attempt < retries; attempt++) {
            try {
              return await fn();
            } catch (err) {
              lastError = err;
              await new Promise((resolve) => setTimeout(resolve, delayMs * (attempt + 1)));
            }
          }
          throw lastError;
        }
    '''), 'ownership', 'Which portion of retryAsync did you contribute, such as the delay or error handling?'),
    ('EventBus', code('''
        class EventBus {
          constructor() {
            this.listeners = new Map();
          }

          on(event, handler) {
            const list = this.listeners.get(event) || [];
            list.push(handler);
            this.listeners.set(event, list);
            return () => this.off(event, handler);
          }

          off(event, handler) {
            const list = this.listeners.get(event) || [];
            this.listeners.set(event, list.filter((h) => h !== handler));
          }

          emit(event, payload) {
            for (const handler of this.listeners.get(event) || []) handler(payload);
          }
        }
    '''), 'ownership', 'Which methods of EventBus did you implement, particularly on and off?'),
    ('NewServer', code('''
        func NewServer(cfg Config) *http.Server {
            mux := http.NewServeMux()
            mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
                w.WriteHeader(http.StatusOK)
                w.Write([]byte("ok"))
            })
            return &http.Server{
                Addr:        cfg.Addr,
                Handler:     mux,
                ReadTimeout: cfg.Timeout,
            }
        }
    '''), 'ownership', 'Which parts of NewServer did you contribute, especially the health handler and timeouts?'),
    ('ValidateOrder', code('''
        func ValidateOrder(order Order) error {
            if order.ID == "" {
                return errors.New("missing id")
            }
            if len(order.Items) == 0 {
                return errors.New("empty order")
            }
            if order.Total <= 0 {
                return errors.New("invalid total")
            }
            return nil
        }
    '''), 'ownership', 'Which checks in ValidateOrder did you write yourself?'),
    ('FanOut', code('''
        func FanOut(ctx context.Context, jobs []int, workers int) <-chan int {
            out := make(chan int)
            var wg sync.WaitGroup
            input := make(chan int)
            for i := 0; i < workers; i++ {
                wg.Add(1)
                go func() {
                    defer wg.Done()
                    for job := range input {
                        select {
                        case out <- job * 2:
                        case <-ctx.Done():
                            return
                        }
                    }
                }()
            }
            go func() {
                defer close(input)
                for _, job := range jobs {
                    select {
                    case input <- job:
                    case <-ctx.Done():
                        return
                    }
                }
            }()
            go func() {
                wg.Wait()
                close(out)
            }()
            return out
        }
    '''), 'ownership', 'Which part of FanOut did you implement, particularly the context cancellation handling?'),
    ('ParseFlags', code('''
        func ParseFlags(args []string) (map[string]string, error) {
            flags := map[string]string{}
            for _, arg := range args {
                if arg == "--verbose" {
                    flags["verbose"] = "true"
                    continue
                }
                if !strings.HasPrefix(arg, "--") {
                    return nil, fmt.Errorf("unexpected arg: %s", arg)
                }
                parts := strings.SplitN(strings.TrimPrefix(arg, "--"), "=", 2)
                if len(parts) != 2 {
                    return nil, fmt.Errorf("missing value: %s", arg)
                }
                flags[parts[0]] = parts[1]
            }
            return flags, nil
        }
    '''), 'ownership', 'Which branches of ParseFlags did you contribute, especially handling malformed arguments?'),

    # ---------------- job_fit (13) ----------------
    ('aggregate_sales', code('''
        from collections import defaultdict

        def aggregate_sales(rows):
            totals = defaultdict(float)
            for row in rows:
                totals[row["region"]] += row["amount"]
            return dict(totals)
    '''), 'job_fit', 'How does aggregate_sales support the Python data pipeline requirement?'),
    ('validate_record', code('''
        def validate_record(record, required):
            missing = [key for key in required if key not in record]
            if missing:
                raise ValueError("missing fields: " + ", ".join(missing))
            return True
    '''), 'job_fit', 'How does validate_record address the input validation requirement?'),
    ('signed_token', code('''
        import hashlib
        import hmac

        def signed_token(payload, secret):
            signature = hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
            return payload + "." + signature
    '''), 'job_fit', 'How does signed_token relate to the security requirement?'),
    ('batch_insert', code('''
        def batch_insert(conn, rows):
            if not rows:
                return 0
            with conn:
                conn.executemany("INSERT INTO events (name, value) VALUES (?, ?)", rows)
            return len(rows)
    '''), 'job_fit', 'How does batch_insert meet the database reliability requirement?'),
    ('run_job', code('''
        import logging
        import time

        logger = logging.getLogger(__name__)

        def run_job(name, fn):
            started = time.monotonic()
            try:
                result = fn()
                logger.info("%s succeeded in %.2fs", name, time.monotonic() - started)
                return result
            except Exception:
                logger.exception("%s failed", name)
                raise
    '''), 'job_fit', 'How does run_job address the observability requirement?'),
    ('sanitizeHtml', code('''
        function sanitizeHtml(input) {
          return String(input)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");
        }
    '''), 'job_fit', 'How does sanitizeHtml address the security requirement?'),
    ('pipeAsync', code('''
        function pipeAsync(tasks, input) {
          return tasks.reduce(
            (promise, task) => promise.then(task),
            Promise.resolve(input)
          );
        }
    '''), 'job_fit', 'How does pipeAsync relate to the data-processing requirement?'),
    ('throttle', code('''
        function throttle(fn, limit) {
          let last = 0;
          return (...args) => {
            const now = Date.now();
            if (now - last >= limit) {
              last = now;
              return fn(...args);
            }
          };
        }
    '''), 'job_fit', 'How does throttle support the API performance requirement?'),
    ('validatePayload', code('''
        function validatePayload(body) {
          if (!body || typeof body !== "object") return false;
          if (typeof body.title !== "string" || !body.title.trim()) return false;
          if (!Number.isInteger(body.count) || body.count < 0) return false;
          return true;
        }
    '''), 'job_fit', 'How does validatePayload map to the API validation requirement?'),
    ('HandleUpload', code('''
        func HandleUpload(w http.ResponseWriter, r *http.Request) {
            r.Body = http.MaxBytesReader(w, r.Body, 5<<20)
            if err := r.ParseMultipartForm(5 << 20); err != nil {
                http.Error(w, "file too large or malformed", http.StatusBadRequest)
                return
            }
            file, _, err := r.FormFile("file")
            if err != nil {
                http.Error(w, "missing file", http.StatusBadRequest)
                return
            }
            defer file.Close()
            w.WriteHeader(http.StatusAccepted)
        }
    '''), 'job_fit', 'How does HandleUpload meet the file validation requirement?'),
    ('ParallelFetch', code('''
        func ParallelFetch(urls []string) []string {
            results := make([]string, len(urls))
            var wg sync.WaitGroup
            for i, url := range urls {
                wg.Add(1)
                go func(i int, url string) {
                    defer wg.Done()
                    resp, err := http.Get(url)
                    if err != nil {
                        results[i] = "error"
                        return
                    }
                    defer resp.Body.Close()
                    results[i] = resp.Status
                }(i, url)
            }
            wg.Wait()
            return results
        }
    '''), 'job_fit', 'How does ParallelFetch address the concurrency requirement?'),
    ('ParseAmount', code('''
        func ParseAmount(raw string) (int64, error) {
            raw = strings.TrimSpace(raw)
            if raw == "" {
                return 0, errors.New("empty amount")
            }
            cents, err := strconv.ParseInt(strings.ReplaceAll(raw, ".", ""), 10, 64)
            if err != nil || cents < 0 {
                return 0, errors.New("invalid amount")
            }
            return cents, nil
        }
    '''), 'job_fit', 'How does ParseAmount relate to the financial calculation requirement?'),
    ('WithRecovery', code('''
        func WithRecovery(next http.Handler) http.Handler {
            return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
                defer func() {
                    if rec := recover(); rec != nil {
                        http.Error(w, "internal error", http.StatusInternalServerError)
                    }
                }()
                next.ServeHTTP(w, r)
            })
        }
    '''), 'job_fit', 'How does WithRecovery address the service reliability requirement?'),
]

validation = [
    # ---------------- understanding (4) ----------------
    ('decode_frame', code('''
        def decode_frame(raw):
            if len(raw) < 4:
                raise ValueError("truncated header")
            length = int.from_bytes(raw[:4], "big")
            if length != len(raw) - 4:
                raise ValueError("length mismatch")
            return raw[4:].decode("utf-8", errors="replace")
    '''), 'understanding', 'How does decode_frame validate the length prefix before decoding the payload?'),
    ('paginateResults', code('''
        function paginateResults(items, cursor, limit) {
          const start = Math.max(0, parseInt(cursor, 10) || 0);
          const size = Math.min(Math.max(1, limit || 10), 100);
          const page = items.slice(start, start + size);
          const next = start + page.length < items.length ? String(start + size) : null;
          return { page, next };
        }
    '''), 'understanding', 'How does paginateResults clamp the cursor and limit when building the next cursor?'),
    ('MergeMaps', code('''
        func MergeMaps(base, override map[string]string) map[string]string {
            merged := make(map[string]string, len(base)+len(override))
            for key, value := range base {
                merged[key] = value
            }
            for key, value := range override {
                merged[key] = value
            }
            return merged
        }
    '''), 'understanding', 'How does MergeMaps copy base and then apply override entries?'),
    ('window_average', code('''
        from collections import deque

        def window_average(values, window):
            if window <= 0:
                raise ValueError("window must be positive")
            queue = deque()
            total = 0.0
            averages = []
            for value in values:
                queue.append(value)
                total += value
                if len(queue) > window:
                    total -= queue.popleft()
                if len(queue) == window:
                    averages.append(total / window)
            return averages
    '''), 'understanding', 'How does window_average maintain the rolling total with a deque?'),

    # ---------------- design_reasoning (4) ----------------
    ('LRUCache', code('''
        from collections import OrderedDict

        class LRUCache:
            def __init__(self, capacity):
                self.capacity = capacity
                self.items = OrderedDict()

            def get(self, key):
                if key not in self.items:
                    return None
                self.items.move_to_end(key)
                return self.items[key]

            def put(self, key, value):
                self.items[key] = value
                self.items.move_to_end(key)
                if len(self.items) > self.capacity:
                    self.items.popitem(last=False)
    '''), 'design_reasoning', 'Why does LRUCache call move_to_end on reads before evicting with popitem(last=False)?'),
    ('runSequential', code('''
        async function runSequential(tasks) {
          const results = [];
          for (const task of tasks) {
            results.push(await task());
          }
          return results;
        }
    '''), 'design_reasoning', 'Why does runSequential await each task in a loop instead of using Promise.all?'),
    ('timeoutDo', code('''
        func timeoutDo(ctx context.Context, fn func() error) error {
            result := make(chan error, 1)
            go func() {
                result <- fn()
            }()
            select {
            case err := <-result:
                return err
            case <-ctx.Done():
                return ctx.Err()
            }
        }
    '''), 'design_reasoning', 'Why does timeoutDo use a buffered result channel and select on ctx.Done?'),
    ('atomic_write', code('''
        import os
        import tempfile

        def atomic_write(path, text):
            directory = os.path.dirname(path) or "."
            fd, temp_path = tempfile.mkstemp(dir=directory)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(text)
                os.replace(temp_path, path)
            except Exception:
                os.unlink(temp_path)
                raise
    '''), 'design_reasoning', 'Why does atomic_write use a temporary file and os.replace before cleanup?'),

    # ---------------- ownership (4) ----------------
    ('BatchWriter', code('''
        class BatchWriter:
            def __init__(self, conn, batch_size=100):
                self.conn = conn
                self.batch_size = batch_size
                self.buffer = []

            def add(self, row):
                self.buffer.append(row)
                if len(self.buffer) >= self.batch_size:
                    self.flush()

            def flush(self):
                if not self.buffer:
                    return
                self.conn.executemany("INSERT INTO items VALUES (?)", self.buffer)
                self.buffer.clear()
    '''), 'ownership', 'Which part of BatchWriter.flush did you implement, particularly partial failure handling?'),
    ('FormValidator', code('''
        class FormValidator {
          validateField(name, value) {
            if (name === "email") {
              return !value || !value.includes("@") ? "invalid email" : null;
            }
            if (name === "age") {
              const age = Number(value);
              return Number.isInteger(age) && age >= 18 ? null : "must be 18+";
            }
            return null;
          }
        }
    '''), 'ownership', 'Which validation rules in FormValidator.validateField did you contribute yourself?'),
    ('WorkerPool.Submit', code('''
        func (p *WorkerPool) Submit(ctx context.Context, job func()) error {
            select {
            case p.jobs <- job:
                return nil
            case <-ctx.Done():
                return ctx.Err()
            case <-p.closed:
                return errors.New("pool closed")
            }
        }
    '''), 'ownership', 'Which part of WorkerPool.Submit did you write, especially the cancellation and closed cases?'),
    ('PaymentClient.charge', code('''
        class PaymentClient:
            def charge(self, amount, idempotency_key):
                if amount <= 0:
                    raise ValueError("amount must be positive")
                existing = self.store.get(idempotency_key)
                if existing is not None:
                    return existing
                response = self.gateway.charge(amount)
                self.store[idempotency_key] = response
                return response
    '''), 'ownership', 'Which portion of PaymentClient.charge did you implement, particularly the idempotency check?'),

    # ---------------- job_fit (4) ----------------
    ('parse_csv_stream', code('''
        import csv

        def parse_csv_stream(lines):
            reader = csv.DictReader(lines)
            rows = []
            for row in reader:
                rows.append({key.strip(): value.strip() for key, value in row.items()})
            return rows
    '''), 'job_fit', 'How does parse_csv_stream support the data ingestion requirement?'),
    ('authMiddleware', code('''
        function authMiddleware(req, res, next) {
          const header = req.headers.authorization || "";
          const token = header.startsWith("Bearer ") ? header.slice(7) : null;
          if (!token) {
            return res.status(401).json({ error: "missing token" });
          }
          try {
            req.user = verifyToken(token);
            return next();
          } catch (err) {
            return res.status(401).json({ error: "invalid token" });
          }
        }
    '''), 'job_fit', 'How does authMiddleware address the API security requirement?'),
    ('HealthCheck', code('''
        func HealthCheck(ctx context.Context, deps map[string]func() error) map[string]string {
            results := make(map[string]string)
            var mu sync.Mutex
            var wg sync.WaitGroup
            for name, check := range deps {
                wg.Add(1)
                go func(name string, check func() error) {
                    defer wg.Done()
                    done := make(chan error, 1)
                    go func() { done <- check() }()
                    status := "ok"
                    select {
                    case err := <-done:
                        if err != nil {
                            status = "error"
                        }
                    case <-ctx.Done():
                        status = "timeout"
                    }
                    mu.Lock()
                    results[name] = status
                    mu.Unlock()
                }(name, check)
            }
            wg.Wait()
            return results
        }
    '''), 'job_fit', 'How does HealthCheck support the reliability requirement with timeouts and synchronized results?'),
    ('build_report', code('''
        from collections import Counter

        def build_report(rows):
            counts = Counter(row["status"] for row in rows)
            total = sum(counts.values())
            lines = [f"status={status} count={count} share={count / total:.2f}"
                     for status, count in sorted(counts.items())]
            return "\\n".join(lines)
    '''), 'job_fit', 'How does build_report relate to the reporting requirement?'),
]


TRAINING_ADDITIONS = [
    # ---------------- understanding (5 Python, 2 JS, 4 Go) ----------------
    ('flatten_tree', code('''
        def flatten_tree(node):
            values = []
            stack = [node]
            while stack:
                current = stack.pop()
                if isinstance(current, list):
                    stack.extend(reversed(current))
                else:
                    values.append(current)
            return values
    '''), 'understanding', 'How does flatten_tree preserve ordering while recursing into nested children?',
     'Verify flatten_tree ordering across nested children.'),
    ('parse_duration', code('''
        import re

        def parse_duration(text):
            match = re.fullmatch(r"(?:(\\d+)h)?(?:(\\d+)m)?", text)
            if not match:
                raise ValueError("bad duration")
            hours = int(match.group(1) or 0)
            minutes = int(match.group(2) or 0)
            if minutes >= 60:
                raise ValueError("minutes out of range")
            return hours * 3600 + minutes * 60
    '''), 'understanding', 'How does parse_duration combine hours and minutes while rejecting malformed units?',
     'Check parse_duration unit parsing and validation.'),
    ('topological_order', code('''
        from collections import defaultdict, deque

        def topological_order(graph):
            indegree = defaultdict(int)
            for node, edges in graph.items():
                indegree[node] += 0
                for edge in edges:
                    indegree[edge] += 1
            queue = deque(node for node in indegree if indegree[node] == 0)
            order = []
            while queue:
                node = queue.popleft()
                order.append(node)
                for edge in graph.get(node, ()):
                    indegree[edge] -= 1
                    if indegree[edge] == 0:
                        queue.append(edge)
            return order if len(order) == len(indegree) else None
    '''), 'understanding', 'How does topological_order detect cycles while building the dependency order?',
     'Probe cycle detection in topological_order.'),
    ('normalize_path', code('''
        def normalize_path(path):
            parts = []
            for part in path.split("/"):
                if not part or part == ".":
                    continue
                if part == "..":
                    if parts:
                        parts.pop()
                    continue
                parts.append(part)
            return "/" + "/".join(parts)
    '''), 'understanding', 'How does normalize_path handle parent segments without touching the filesystem?',
     'Check normalize_path parent segment stack.'),
    ('parse_query_string', code('''
        from urllib.parse import unquote_plus

        def parse_query_string(query):
            result = {}
            for pair in query.split("&"):
                if not pair:
                    continue
                key, sep, value = pair.partition("=")
                key = unquote_plus(key)
                if key in result:
                    result[key].append(unquote_plus(value) if sep else "")
                else:
                    result[key] = [unquote_plus(value) if sep else ""]
            return result
    '''), 'understanding', 'How does parse_query_string handle repeated keys and missing values?',
     'Verify parse_query_string repeated key handling.'),
    ('collectKeys', code('''
        function collectKeys(value, seen = new WeakSet(), keys = []) {
          if (value === null || typeof value !== "object") {
            return keys;
          }
          if (seen.has(value)) {
            return keys;
          }
          seen.add(value);
          for (const key of Object.keys(value)) {
            keys.push(key);
            collectKeys(value[key], seen, keys);
          }
          return keys;
        }
    '''), 'understanding', 'How does collectKeys avoid revisiting shared objects while walking nested data?',
     'Check collectKeys shared object guard.'),
    ('parsePathSegments', code('''
        function parsePathSegments(path) {
          const parts = [];
          for (const segment of path.split("/")) {
            if (!segment || segment === ".") continue;
            if (segment === "..") {
              parts.pop();
            } else {
              parts.push(segment);
            }
          }
          return parts;
        }
    '''), 'understanding', 'How does parsePathSegments resolve parent segments during a single pass?',
     'Verify parsePathSegments stack updates.'),
    ('NormalizeTags', code('''
        func NormalizeTags(raw []string) []string {
            seen := make(map[string]bool)
            result := make([]string, 0, len(raw))
            for _, item := range raw {
                tag := strings.ToLower(strings.TrimSpace(item))
                if tag == "" || seen[tag] {
                    continue
                }
                seen[tag] = true
                result = append(result, tag)
            }
            return result
        }
    '''), 'understanding', 'How does NormalizeTags remove duplicates while preserving input order?',
     'Check NormalizeTags order-preserving deduplication.'),
    ('CountWords', code('''
        func CountWords(text string) map[string]int {
            counts := make(map[string]int)
            for _, word := range strings.Fields(strings.ToLower(text)) {
                word = strings.Trim(word, ".,!?;:")
                if word != "" {
                    counts[word]++
                }
            }
            return counts
        }
    '''), 'understanding', 'How does CountWords aggregate tokens without storing every word occurrence?',
     'Verify CountWords map aggregation flow.'),
    ('ClampRange', code('''
        func ClampRange(value, low, high int) (int, error) {
            if low > high {
                return 0, fmt.Errorf("invalid range: %d > %d", low, high)
            }
            if value < low {
                return low, nil
            }
            if value > high {
                return high, nil
            }
            return value, nil
        }
    '''), 'understanding', 'How does ClampRange handle inverted bounds and out-of-range values?',
     'Check ClampRange boundary conditions.'),
    ('ParseHexColor', code('''
        func ParseHexColor(raw string) (int, int, int, error) {
            if len(raw) != 6 {
                return 0, 0, 0, errors.New("expected six hex digits")
            }
            value, err := strconv.ParseUint(raw, 16, 32)
            if err != nil {
                return 0, 0, 0, err
            }
            return int(value >> 16), int((value >> 8) & 0xff), int(value & 0xff), nil
        }
    '''), 'understanding', 'How does ParseHexColor reject malformed input before decoding channels?',
     'Check ParseHexColor validation ordering.'),

    # ---------------- design_reasoning (5 Python, 2 JS, 4 Go) ----------------
    ('is_palindrome_two_pointer', code('''
        def is_palindrome_two_pointer(text):
            left, right = 0, len(text) - 1
            while left < right:
                if text[left] != text[right]:
                    return False
                left += 1
                right -= 1
            return True
    '''), 'design_reasoning', 'Why does is_palindrome_two_pointer use two indices instead of allocating a reversed copy?',
     'Probe is_palindrome_two_pointer memory trade-off.'),
    ('memoized_fib', code('''
        def memoized_fib(n, cache=None):
            if cache is None:
                cache = {}
            if n in cache:
                return cache[n]
            if n < 2:
                return n
            cache[n] = memoized_fib(n - 1, cache) + memoized_fib(n - 2, cache)
            return cache[n]
    '''), 'design_reasoning', 'Why does memoized_fib cache results in a dict instead of using a fixed list?',
     'Compare memoized_fib dictionary and list trade-offs.'),
    ('ring_buffer', code('''
        from collections import deque

        class RingBuffer:
            def __init__(self, capacity):
                self.capacity = capacity
                self.items = deque(maxlen=capacity)

            def append(self, item):
                self.items.append(item)

            def snapshot(self):
                return list(self.items)
    '''), 'design_reasoning', 'Why does RingBuffer rely on deque maxlen instead of slicing on every append?',
     'Probe RingBuffer O(1) eviction rationale.'),
    ('strict_decoder', code('''
        def strict_decoder(document, allowed):
            unknown = set(document) - set(allowed)
            if unknown:
                raise ValueError("unknown fields: " + ", ".join(sorted(unknown)))
            return {key: document[key] for key in allowed if key in document}
    '''), 'design_reasoning', 'Why does strict_decoder reject unknown keys instead of silently dropping them?',
     'Discuss strict_decoder forward-compatibility trade-off.'),
    ('single_flight', code('''
        import threading

        class SingleFlight:
            def __init__(self):
                self.lock = threading.Lock()
                self.pending = {}

            def run(self, key, loader):
                with self.lock:
                    entry = self.pending.get(key)
                    if entry is None:
                        event = threading.Event()
                        entry = {"event": event, "value": None, "error": None}
                        self.pending[key] = entry
                        owner = True
                    else:
                        owner = False
                        event = entry["event"]
                if owner:
                    try:
                        entry["value"] = loader(key)
                    except Exception as exc:
                        entry["error"] = exc
                    finally:
                        event.set()
                        with self.lock:
                            self.pending.pop(key, None)
                else:
                    event.wait()
                if entry["error"] is not None:
                    raise entry["error"]
                return entry["value"]
    '''), 'design_reasoning', 'Why does SingleFlight release its lock before calling the loader?',
     'Probe SingleFlight lock scope rationale.'),
    ('batchUpdates', code('''
        function batchUpdates(ids, flush) {
          const pending = new Set(ids);
          let scheduled = false;
          if (!scheduled) {
            scheduled = true;
            queueMicrotask(() => {
              const values = Array.from(pending);
              pending.clear();
              scheduled = false;
              flush(values);
            });
          }
          return () => pending.size;
        }
    '''), 'design_reasoning', 'Why does batchUpdates coalesce pending ids before invoking the flush callback?',
     'Probe batchUpdates coalescing trade-off.'),
    ('deepFreeze', code('''
        function deepFreeze(value, seen = new WeakSet()) {
          if (value === null || typeof value !== "object" || seen.has(value)) {
            return value;
          }
          seen.add(value);
          for (const key of Object.keys(value)) {
            deepFreeze(value[key], seen);
          }
          return Object.freeze(value);
        }
    '''), 'design_reasoning', 'Why does deepFreeze track visited objects with a WeakSet?',
     'Discuss deepFreeze cycle and mutation guard.'),
    ('NewBoundedQueue', code('''
        type BoundedQueue struct {
            items chan int
        }

        func NewBoundedQueue(capacity int) *BoundedQueue {
            return &BoundedQueue{items: make(chan int, capacity)}
        }

        func (q *BoundedQueue) Push(value int) error {
            select {
            case q.items <- value:
                return nil
            default:
                return errors.New("queue full")
            }
        }
    '''), 'design_reasoning', 'Why does NewBoundedQueue use a buffered channel instead of a slice with a mutex?',
     'Probe NewBoundedQueue backpressure trade-off.'),
    ('PooledBuffer', code('''
        var bufferPool = sync.Pool{
            New: func() any { return new(bytes.Buffer) },
        }

        func EncodeLine(value string) []byte {
            buffer := bufferPool.Get().(*bytes.Buffer)
            buffer.Reset()
            buffer.WriteString(value)
            result := append([]byte(nil), buffer.Bytes()...)
            bufferPool.Put(buffer)
            return result
        }
    '''), 'design_reasoning', 'Why does EncodeLine reset the pooled buffer and copy its bytes before returning it?',
     'Discuss PooledBuffer reuse and stale data risk.'),
    ('GracefulServer', code('''
        func (s *Server) Shutdown(ctx context.Context, listener net.Listener) error {
            listener.Close()
            if err := s.Wait(ctx); err != nil {
                return err
            }
            return s.CloseConnections()
        }
    '''), 'design_reasoning', 'Why does Shutdown wait for in-flight work before closing active connections?',
     'Probe GracefulServer shutdown ordering rationale.'),
    ('CopySlice', code('''
        func CopySlice(input []int) []int {
            output := make([]int, len(input))
            copy(output, input)
            return output
        }
    '''), 'design_reasoning', 'Why does CopySlice allocate a fresh backing array instead of reusing the input?',
     'Discuss CopySlice aliasing trade-off.'),

    # ---------------- ownership (7 Python, 2 JS, 2 Go) ----------------
    ('ConnectionPool.borrow', code('''
        import threading

        class ConnectionPool:
            def __init__(self, factory, size):
                self.lock = threading.Condition()
                self.available = [factory() for _ in range(size)]

            def borrow(self, timeout):
                with self.lock:
                    while not self.available:
                        if not self.lock.wait(timeout):
                            raise TimeoutError("no connection")
                    return self.available.pop()

            def release(self, connection):
                with self.lock:
                    self.available.append(connection)
                    self.lock.notify()
    '''), 'ownership', 'Which parts of ConnectionPool.borrow and release did you write, especially the lock and wait path?',
     'Clarify ownership of ConnectionPool.borrow locking.'),
    ('encode_cursor', code('''
        import base64
        import hmac

        def encode_cursor(offset, secret):
            payload = str(offset).encode("utf-8")
            signature = hmac.new(secret, payload, "sha256").hexdigest()[:12]
            return base64.urlsafe_b64encode(payload).decode() + "." + signature

        def decode_cursor(token, secret):
            raw, _, signature = token.partition(".")
            payload = base64.urlsafe_b64decode(raw.encode()).decode()
            expected = hmac.new(secret, payload.encode(), "sha256").hexdigest()[:12]
            if not hmac.compare_digest(signature, expected):
                raise ValueError("bad cursor")
            return int(payload)
    '''), 'ownership', 'Which branches of encode_cursor and decode_cursor did you design, particularly the tamper check?',
     'Pin down encode_cursor signature check ownership.'),
    ('merge_config', code('''
        def merge_config(defaults, overrides):
            merged = {}
            for key, value in defaults.items():
                if isinstance(value, dict) and isinstance(overrides.get(key), dict):
                    merged[key] = merge_config(value, overrides[key])
                else:
                    merged[key] = overrides.get(key, value)
            for key, value in overrides.items():
                if key not in merged:
                    merged[key] = value
            return merged
    '''), 'ownership', 'Which lines of merge_config did you implement for nested dictionary overrides?',
     'Confirm merge_config nested override ownership.'),
    ('JobQueue.claim', code('''
        import time

        class JobQueue:
            def __init__(self):
                self.pending = []
                self.inflight = {}

            def claim(self, worker, visibility=30):
                now = time.monotonic()
                for job in self.pending:
                    if job["visible_at"] <= now:
                        self.pending.remove(job)
                        self.inflight[job["id"]] = (worker, now + visibility)
                        return job
                return None

            def complete(self, job_id):
                self.inflight.pop(job_id, None)
    '''), 'ownership', 'Which portions of JobQueue.claim did you write, especially the visibility timeout?',
     'Clarify JobQueue.claim timeout ownership.'),
    ('QueryBuilder.where', code('''
        class QueryBuilder:
            def __init__(self, table):
                self.table = table
                self.clauses = []
                self.params = []

            def where(self, column, value):
                if column not in {"id", "status", "owner"}:
                    raise ValueError("unknown column")
                self.clauses.append(f"{column} = ?")
                self.params.append(value)
                return self

            def sql(self):
                query = f"SELECT * FROM {self.table}"
                if self.clauses:
                    query += " WHERE " + " AND ".join(self.clauses)
                return query, tuple(self.params)
    '''), 'ownership', 'Which parts of QueryBuilder.where did you add for parameter binding and column checks?',
     'Separate QueryBuilder.where contribution from scaffolding.'),
    ('AuditLog.append', code('''
        import json
        import os
        import threading

        class AuditLog:
            def __init__(self, path):
                self.path = path
                self.lock = threading.Lock()

            def append(self, event):
                line = json.dumps(event, sort_keys=True) + "\\n"
                with self.lock:
                    with open(self.path, "a", encoding="utf-8") as handle:
                        handle.write(line)
                        handle.flush()
                        os.fsync(handle.fileno())
    '''), 'ownership', 'Which decisions in AuditLog.append did you own, such as locking and fsync?',
     'Check AuditLog.append durability ownership.'),
    ('FlagStore.is_enabled', code('''
        class FlagStore:
            def __init__(self, rules):
                self.rules = rules

            def is_enabled(self, flag, user_id):
                rule = self.rules.get(flag)
                if not rule:
                    return False
                if not rule.get("enabled"):
                    return False
                bucket = int(user_id.split("-")[-1]) % 100
                return bucket < rule.get("rollout", 0)
    '''), 'ownership', 'Which branches of FlagStore.is_enabled did you contribute for percentage rollout and user bucketing?',
     'Clarify FlagStore rollout logic ownership.'),
    ('CacheStore.get', code('''
        class CacheStore {
          constructor(ttlMs) {
            this.ttlMs = ttlMs;
            this.entries = new Map();
          }

          get(key) {
            const entry = this.entries.get(key);
            if (!entry) return null;
            if (Date.now() > entry.expiresAt) {
              this.entries.delete(key);
              return null;
            }
            return entry.value;
          }
        }
    '''), 'ownership', 'Which parts of CacheStore.get did you write, particularly expired-entry cleanup?',
     'Clarify CacheStore.get cleanup ownership.'),
    ('UploadQueue.drain', code('''
        class UploadQueue {
          constructor(limit) {
            this.limit = limit;
            this.pending = [];
            this.active = 0;
          }

          async drain(upload) {
            while (this.active < this.limit && this.pending.length > 0) {
              const item = this.pending.shift();
              this.active += 1;
              try {
                await upload(item);
              } finally {
                this.active -= 1;
              }
            }
          }
        }
    '''), 'ownership', 'Which parts of UploadQueue.drain did you implement for concurrency and retry handling?',
     'Separate UploadQueue.drain contribution details.'),
    ('ConnLimiter.Acquire', code('''
        func (l *ConnLimiter) Acquire(ctx context.Context) error {
            select {
            case l.slots <- struct{}{}:
                return nil
            case <-ctx.Done():
                return ctx.Err()
            }
        }

        func (l *ConnLimiter) Release() {
            <-l.slots
        }
    '''), 'ownership', 'Which branches of ConnLimiter.Acquire did you implement for context cancellation?',
     'Clarify ConnLimiter.Acquire cancellation ownership.'),
    ('DedupeQueue.Push', code('''
        func (q *DedupeQueue) Push(id string, item any) bool {
            q.mu.Lock()
            defer q.mu.Unlock()
            if q.seen[id] {
                return false
            }
            q.seen[id] = struct{}{}
            q.items = append(q.items, item)
            return true
        }
    '''), 'ownership', 'Which parts of DedupeQueue.Push did you write, particularly the duplicate check?',
     'Confirm DedupeQueue.Push contribution scope.'),

    # ---------------- job_fit (7 Python, 2 JS, 2 Go) ----------------
    ('stream_ndjson', code('''
        import json

        def stream_ndjson(lines):
            records = []
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
            return records
    '''), 'job_fit', 'How does stream_ndjson support the data pipeline ingestion requirement?',
     'Map stream_ndjson to ingestion requirement.'),
    ('verify_webhook', code('''
        import hashlib
        import hmac

        def verify_webhook(body, signature, secret):
            expected = hmac.new(secret, body.encode("utf-8"), hashlib.sha256).hexdigest()
            return hmac.compare_digest(expected, signature or "")
    '''), 'job_fit', 'How does verify_webhook address the API security requirement?',
     'Connect verify_webhook to security requirement.'),
    ('pooled_session', code('''
        import requests

        def pooled_session(retries=2):
            session = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=4, max_retries=retries)
            session.mount("https://", adapter)
            return session
    '''), 'job_fit', 'How does pooled_session support the reliable API integration requirement?',
     'Relate pooled_session to integration reliability.'),
    ('permission_check', code('''
        def permission_check(user, action, rules):
            roles = user.get("roles", [])
            for role in roles:
                allowed = rules.get(role, ())
                if action in allowed:
                    return True
            return False
    '''), 'job_fit', 'How does permission_check demonstrate the authorization requirement?',
     'Tie permission_check to authorization requirement.'),
    ('metric_summary', code('''
        def metric_summary(samples):
            if not samples:
                return {"count": 0, "min": None, "max": None}
            ordered = sorted(samples)
            middle = len(ordered) // 2
            median = (ordered[middle] if len(ordered) % 2 else
                      (ordered[middle - 1] + ordered[middle]) / 2)
            return {"count": len(ordered), "min": ordered[0], "max": ordered[-1],
                    "median": median}
    '''), 'job_fit', 'How does metric_summary support the observability reporting requirement?',
     'Connect metric_summary to reporting requirement.'),
    ('validate_schema', code('''
        def validate_schema(record, required):
            missing = [field for field in required if field not in record]
            if missing:
                raise ValueError("missing fields: " + ", ".join(missing))
            if not isinstance(record.get("id"), str) or not record["id"].strip():
                raise ValueError("id must be nonempty text")
            return record
    '''), 'job_fit', 'How does validate_schema address the input validation requirement?',
     'Map validate_schema to validation requirement.'),
    ('migrate_table', code('''
        def migrate_table(cursor, statements):
            migrated = []
            for statement in statements:
                cursor.execute(statement)
                migrated.append(statement)
            return migrated
    '''), 'job_fit', 'How does migrate_table support the database migration requirement?',
     'Relate migrate_table to migration requirement.'),
    ('rateLimitMiddleware', code('''
        function rateLimitMiddleware(limit, windowMs) {
          const hits = new Map();
          return function (req, res, next) {
            const now = Date.now();
            const key = req.ip;
            const recent = (hits.get(key) || []).filter((t) => now - t < windowMs);
            if (recent.length >= limit) {
              return res.status(429).json({ error: "rate limited" });
            }
            recent.push(now);
            hits.set(key, recent);
            next();
          };
        }
    '''), 'job_fit', 'How does rateLimitMiddleware support the traffic control requirement?',
     'Connect rateLimitMiddleware to traffic requirement.'),
    ('trackEvent', code('''
        function trackEvent(client, name, properties) {
          const payload = {
            event: name,
            timestamp: new Date().toISOString(),
            properties: properties || {},
          };
          if (!name || typeof name !== "string") {
            throw new Error("event name required");
          }
          client.send(payload);
          return payload;
        }
    '''), 'job_fit', 'How does trackEvent support the product analytics requirement?',
     'Relate trackEvent to analytics requirement.'),
    ('PublishOrder', code('''
        func PublishOrder(ctx context.Context, queue chan<- string, order string) error {
            select {
            case queue <- order:
                return nil
            case <-ctx.Done():
                return ctx.Err()
            }
        }
    '''), 'job_fit', 'How does PublishOrder support the event pipeline requirement?',
     'Map PublishOrder to pipeline requirement.'),
    ('CacheGet', code('''
        func CacheGet(cache map[string]string, mu *sync.RWMutex, key string) (string, bool) {
            mu.RLock()
            defer mu.RUnlock()
            value, ok := cache[key]
            return value, ok
        }
    '''), 'job_fit', 'How does CacheGet support the low-latency cache requirement?',
     'Tie CacheGet to caching requirement.'),
]

VALIDATION_ADDITIONS = [
    # ---------------- understanding (2 Python, 1 JS, 1 Go) ----------------
    ('parse_size_bytes', code('''
        import re

        def parse_size_bytes(text):
            match = re.fullmatch(r"(\\d+)(KB|MB|GB)?", text.strip().upper())
            if not match:
                raise ValueError("bad size")
            value = int(match.group(1))
            unit = match.group(2) or "B"
            scale = {"B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3}[unit]
            return value * scale
    '''), 'understanding', 'How does parse_size_bytes convert units while rejecting malformed sizes?',
     'Verify parse_size_bytes unit and bounds handling.'),
    ('binary_search_left', code('''
        def binary_search_left(items, target):
            low, high = 0, len(items)
            while low < high:
                middle = (low + high) // 2
                if items[middle] < target:
                    low = middle + 1
                else:
                    high = middle
            return low if low < len(items) and items[low] == target else -1
    '''), 'understanding', 'How does binary_search_left maintain the first-match invariant on duplicate values?',
     'Check binary_search_left duplicate boundary logic.'),
    ('parseCookieHeader', code('''
        function parseCookieHeader(header) {
          const cookies = {};
          for (const part of (header || "").split(";")) {
            const index = part.indexOf("=");
            if (index <= 0) continue;
            const key = part.slice(0, index).trim();
            if (!key) continue;
            cookies[key] = decodeURIComponent(part.slice(index + 1).trim());
          }
          return cookies;
        }
    '''), 'understanding', 'How does parseCookieHeader handle malformed pairs without losing valid cookies?',
     'Verify parseCookieHeader malformed pair handling.'),
    ('NormalizeEmail', code('''
        func NormalizeEmail(raw string) string {
            email := strings.TrimSpace(raw)
            parts := strings.SplitN(email, "@", 2)
            if len(parts) != 2 {
                return strings.ToLower(email)
            }
            return strings.ToLower(parts[0]) + "@" + strings.ToLower(parts[1])
        }
    '''), 'understanding', 'How does NormalizeEmail handle trimming and domain case folding?',
     'Check NormalizeEmail normalization steps.'),

    # ---------------- design_reasoning (2 Python, 1 JS, 1 Go) ----------------
    ('BufferedWriter', code('''
        class BufferedWriter:
            def __init__(self, sink, limit=100):
                self.sink = sink
                self.limit = limit
                self.buffer = []

            def write(self, item):
                self.buffer.append(item)
                if len(self.buffer) >= self.limit:
                    self.flush()

            def flush(self):
                if self.buffer:
                    self.sink(self.buffer)
                    self.buffer = []
    '''), 'design_reasoning', 'Why does BufferedWriter batch items until the limit instead of writing each item immediately?',
     'Probe BufferedWriter batching trade-off.'),
    ('with_retry', code('''
        import functools

        def with_retry(attempts=3):
            def decorator(function):
                @functools.wraps(function)
                def wrapper(*args, **kwargs):
                    last_error = None
                    for _ in range(attempts):
                        try:
                            return function(*args, **kwargs)
                        except Exception as exc:
                            last_error = exc
                    raise last_error
                return wrapper
            return decorator
    '''), 'design_reasoning', 'Why does with_retry preserve the wrapped function metadata with functools.wraps?',
     'Discuss with_retry metadata preservation rationale.'),
    ('poolLimit', code('''
        async function poolLimit(tasks, limit) {
          const results = [];
          const running = new Set();
          for (const task of tasks) {
            const promise = task().then((value) => {
              running.delete(promise);
              return value;
            });
            running.add(promise);
            results.push(promise);
            if (running.size >= limit) {
              await Promise.race(running);
            }
          }
          return Promise.all(results);
        }
    '''), 'design_reasoning', 'Why does poolLimit wait for a running task before starting more work?',
     'Probe poolLimit concurrency cap rationale.'),
    ('Debouncer', code('''
        type Debouncer struct {
            mu    sync.Mutex
            timer *time.Timer
            wait  time.Duration
        }

        func (d *Debouncer) Trigger(fn func()) {
            d.mu.Lock()
            defer d.mu.Unlock()
            if d.timer != nil {
                d.timer.Stop()
            }
            d.timer = time.AfterFunc(d.wait, fn)
        }
    '''), 'design_reasoning', 'Why does Debouncer reset one timer instead of spawning a goroutine per call?',
     'Discuss Debouncer timer reuse trade-off.'),

    # ---------------- ownership (2 Python, 1 JS, 1 Go) ----------------
    ('InventoryService.reserve', code('''
        class InventoryService:
            def __init__(self):
                self.levels = {}

            def reserve(self, sku, quantity):
                available = self.levels.get(sku, 0)
                if quantity <= 0 or quantity > available:
                    raise ValueError("insufficient stock")
                self.levels[sku] = available - quantity
                return {"sku": sku, "remaining": self.levels[sku]}

            def release(self, sku, quantity):
                self.levels[sku] = self.levels.get(sku, 0) + quantity
    '''), 'ownership', 'Which parts of InventoryService.reserve did you write, specifically the stock check and rollback path?',
     'Clarify InventoryService.reserve ownership.'),
    ('ReportExporter.to_csv', code('''
        import csv
        import io

        class ReportExporter:
            def __init__(self, rows):
                self.rows = rows

            def to_csv(self, columns):
                output = io.StringIO()
                writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
                writer.writeheader()
                for row in self.rows:
                    writer.writerow({column: row.get(column, "") for column in columns})
                return output.getvalue()
    '''), 'ownership', 'Which branches of ReportExporter.to_csv did you contribute for escaping and streaming?',
     'Separate ReportExporter.to_csv contribution scope.'),
    ('ModalController.close', code('''
        class ModalController {
          constructor(modal, opener) {
            this.modal = modal;
            this.opener = opener;
          }

          open() {
            this.modal.hidden = false;
            this.modal.querySelector("button").focus();
          }

          close() {
            this.modal.hidden = true;
            if (this.opener && typeof this.opener.focus === "function") {
              this.opener.focus();
            }
          }
        }
    '''), 'ownership', 'Which parts of ModalController.close did you implement for focus restoration?',
     'Clarify ModalController.close ownership.'),
    ('JobRunner.Run', code('''
        func (r *JobRunner) Run(ctx context.Context, job func() error) error {
            done := make(chan error, 1)
            go func() {
                done <- job()
            }()
            select {
            case err := <-done:
                return err
            case <-ctx.Done():
                return ctx.Err()
            }
        }
    '''), 'ownership', 'Which cases in JobRunner.Run did you add for timeout and cleanup?',
     'Pin down JobRunner.Run ownership.'),

    # ---------------- job_fit (2 Python, 1 JS, 1 Go) ----------------
    ('load_environment', code('''
        import os

        def load_environment(prefix, defaults):
            values = dict(defaults)
            for key in list(defaults):
                env_key = f"{prefix}_{key.upper()}"
                if env_key in os.environ:
                    values[key] = os.environ[env_key]
            return values
    '''), 'job_fit', 'How does load_environment support the deployment configuration requirement?',
     'Relate load_environment to config requirement.'),
    ('send_with_backoff', code('''
        import time

        def send_with_backoff(sender, payload, attempts=3, delay=0.1):
            last_error = None
            for attempt in range(attempts):
                try:
                    return sender(payload)
                except Exception as exc:
                    last_error = exc
                    time.sleep(delay * (2 ** attempt))
            raise last_error
    '''), 'job_fit', 'How does send_with_backoff support the resilient integration requirement?',
     'Connect send_with_backoff to reliability requirement.'),
    ('formatCurrency', code('''
        function formatCurrency(amount, locale = "en-US", currency = "USD") {
          if (!Number.isFinite(amount)) {
            throw new TypeError("amount must be finite");
          }
          return new Intl.NumberFormat(locale, {
            style: "currency",
            currency,
          }).format(amount);
        }
    '''), 'job_fit', 'How does formatCurrency support the localization requirement?',
     'Tie formatCurrency to localization requirement.'),
    ('WriteAudit', code('''
        func WriteAudit(logger *log.Logger, actor, action string) {
            entry := map[string]string{
                "actor": actor,
                "action": action,
                "time": time.Now().UTC().Format(time.RFC3339),
            }
            encoded, err := json.Marshal(entry)
            if err != nil {
                return
            }
            logger.Println(string(encoded))
        }
    '''), 'job_fit', 'How does WriteAudit support the audit logging requirement?',
     'Map WriteAudit to audit requirement.'),
]


def _detect_language(source):
    if (re.search(r'^\s*func\s', source, re.M) or ':=' in source or
            re.search(r'\btype\s+\w+\s+struct\b', source)):
        return 'Go'
    if (re.search(r'^\s*(?:async\s+)?def\s+\w+\s*\(', source, re.M) or
            re.search(r'^\s*class\s+\w+(?:\([^)]*\))?\s*:', source, re.M)):
        return 'Python'
    if (re.search(r'\bfunction\b', source) or '=>' in source or
            re.search(r'\bclass\s+\w+\s*\{', source) or
            re.search(r'\b(?:const|let)\s+\w+\s*=', source)):
        return 'JavaScript'
    return 'Python'


def _derive_reason(name, area, question, index):
    stem = re.sub(r'^(?:how|why|what|which|in what way)\s+(?:does|do|did|is|are|can|would|should)\s+',
                  '', question.strip().rstrip('?'), flags=re.I)
    stem = stem.replace(name, ' ')
    if area == 'ownership':
        focus = re.search(r'(?:particularly|especially|specifically)\s+(.+)', stem, re.I)
        if focus:
            stem = focus.group(1)
    requirement = re.search(r'(?:the\s+)?([A-Za-z0-9 -]{3,40}?)\s+requirement', stem, re.I)
    if area == 'job_fit' and requirement:
        topic_words = requirement.group(1).split()[-3:]
    else:
        words = re.findall(r'[A-Za-z0-9_-]+', stem)
        stop = {'the', 'a', 'an', 'and', 'or', 'to', 'of', 'in', 'on', 'for', 'with', 'by',
                'from', 'its', 'this', 'that', 'versus', 'than', 'into', 'over', 'after',
                'before', 'when', 'while', 'is', 'are', 'be', 'not'}
        topic_words = [word for word in words if word.lower() not in stop][:3]
    topic = ' '.join(topic_words) if topic_words else 'core flow'
    options = {
        'understanding': [f"Check {name}: {topic}.", f"Verify how {name} handles {topic}.",
                          f"Trace {name} through {topic}."],
        'design_reasoning': [f"Probe {name}'s {topic} trade-off.", f"Ask why {name} chooses {topic}.",
                             f"Discuss {name}'s {topic} design choice."],
        'ownership': [f"Clarify {name} ownership for {topic}.", f"Confirm {name} contribution: {topic}.",
                      f"Separate {name} work from scaffolding around {topic}."],
        'job_fit': [f"Link {name} to the {topic} requirement.", f"Connect {name} with {topic} needs.",
                    f"Map {name} to the role's {topic} needs."],
    }[area]
    reason = ' '.join(options[index % len(options)].split())[:120].strip()
    words = reason.split()
    if len(words) > 12:
        reason = ' '.join(words[:12]).rstrip('.,;:') + '.'
    return reason


def _base_rows(entries):
    rows = []
    for index, entry in enumerate(entries):
        if len(entry) == 5:
            name, snippet, area, question, reason = entry
        else:
            name, snippet, area, question = entry
            reason = _derive_reason(name, area, question, index)
        language = _detect_language(snippet)
        rows.append({'name': name, 'code': snippet, 'area': area, 'question': question,
                     'reason': reason, 'language': language})
    return rows


def _with_multi_excerpts(rows):
    built = []
    for index, row in enumerate(rows):
        language = row['language']
        same = [item for position, item in enumerate(rows)
                if position != index and item['language'] == language]
        other = [item for position, item in enumerate(rows)
                 if position != index and item['language'] != language]
        pool = same + other
        offset = (index * 3) % len(pool) if pool else 0
        distractors = (pool[offset:] + pool[:offset])[:3]
        if len(distractors) < 3:
            raise ValueError('Need at least three distractor excerpts per example')
        evidence_id = index % 4
        slots = []
        distractor_iter = iter(distractors)
        for slot in range(4):
            source = row if slot == evidence_id else next(distractor_iter)
            slots.append({'name': source['name'], 'code': source['code'],
                          'language': source['language']})
        built.append({
            'name': row['name'],
            'area': row['area'],
            'question': row['question'],
            'reason': row['reason'],
            'evidence_id': evidence_id,
            'evidence': slots,
        })
    return built


def build_dataset():
    train_rows = _with_multi_excerpts(_base_rows(list(examples) + list(TRAINING_ADDITIONS)))
    val_rows = _with_multi_excerpts(_base_rows(list(validation) + list(VALIDATION_ADDITIONS)))
    validate_dataset(train_rows, val_rows)
    return train_rows, val_rows


def validate_dataset(train, val):
    if not 80 <= len(train):
        raise ValueError('Expected at least 80 training examples')
    if not 32 <= len(val) <= 40:
        raise ValueError('Expected 32-40 validation examples')
    if len({row['name'] for row in train} & {row['name'] for row in val}):
        raise ValueError('Train and validation names must be distinct')
    if len({row['question'] for row in train} & {row['question'] for row in val}):
        raise ValueError('Train and validation questions must be distinct')
    target_codes = {}
    for split_name, rows in (('train', train), ('validation', val)):
        names = [row.get('name') for row in rows]
        questions = [row.get('question') for row in rows]
        if len(names) != len(set(names)):
            raise ValueError(f'{split_name}: duplicate example names')
        if len(questions) != len(set(questions)):
            raise ValueError(f'{split_name}: duplicate questions')
        ids = []
        reasons = []
        for row in rows:
            name = row.get('name')
            if row.get('area') not in AREAS:
                raise ValueError(f'{name}: unknown area {row.get("area")}')
            question, reason = row.get('question'), row.get('reason')
            if not name or not question or not reason:
                raise ValueError(f'{name}: empty field')
            if len(reason.split()) > 12:
                raise ValueError(f'{name}: reason exceeds 12 words: {reason!r}')
            reasons.append(reason)
            evidence = row.get('evidence')
            if not isinstance(evidence, list) or not 3 <= len(evidence) <= 4:
                raise ValueError(f'{name}: expected 3-4 evidence excerpts')
            evidence_names = [item.get('name') for item in evidence]
            evidence_codes = [item.get('code') for item in evidence]
            if len(set(evidence_names)) != len(evidence) or len(set(evidence_codes)) != len(evidence):
                raise ValueError(f'{name}: duplicate evidence excerpts')
            for item in evidence:
                if not item.get('name') or not item.get('code'):
                    raise ValueError(f'{name}: empty evidence excerpt')
                if item.get('language') not in ('Python', 'JavaScript', 'Go'):
                    raise ValueError(f'{name}: unsupported evidence language')
            evidence_id = row.get('evidence_id')
            if type(evidence_id) is not int or not 0 <= evidence_id < len(evidence):
                raise ValueError(f'{name}: invalid evidence_id')
            if evidence[evidence_id]['name'] != name:
                raise ValueError(f'{name}: target evidence name mismatch')
            ids.append(evidence_id)
            code = evidence[evidence_id]['code']
            if code in target_codes:
                raise ValueError(f'{name}: target code duplicates {target_codes[code]}')
            target_codes[code] = f'{split_name}:{name}'
            if row['area'] == 'ownership':
                lowered = question.casefold()
                if 'which method did you implement' in lowered or name.casefold() not in lowered:
                    raise ValueError(f'{name}: ownership question must name a concrete symbol')
        counts = Counter(row['area'] for row in rows)
        if any(counts[area] != len(rows) // len(AREAS) for area in AREAS):
            raise ValueError(f'{split_name}: examples must be balanced across areas')
        if set(ids) != {0, 1, 2, 3}:
            raise ValueError(f'{split_name}: evidence_id must vary across 0, 1, 2, 3')
        for area in AREAS:
            area_rows = [row for row in rows if row['area'] == area]
            area_languages = Counter(item['language']
                                     for row in area_rows
                                     for item in [row['evidence'][row['evidence_id']]])
            if any(area_languages[language] == 0 for language in ('Python', 'JavaScript', 'Go')):
                raise ValueError(f'{split_name}: missing language in area {area}')
            if max(area_languages.values()) > 2 * min(area_languages.values()):
                raise ValueError(f'{split_name}: languages unbalanced in area {area}')
            area_ids = [row['evidence_id'] for row in area_rows]
            if set(area_ids) != {0, 1, 2, 3}:
                raise ValueError(f'{split_name}: evidence_id must vary within area {area}')
        if len(set(reasons)) < len(reasons) // 2:
            raise ValueError(f'{split_name}: reasons must be varied')
        if len(set(ids)) <= 1:
            raise ValueError(f'{split_name}: evidence_id must not be constant')
    return Counter(row['area'] for row in train), Counter(row['area'] for row in val)


if __name__ == '__main__':
    train_rows, val_rows = build_dataset()
    train_counts, val_counts = validate_dataset(train_rows, val_rows)
    for split, rows in [('train', train_rows), ('validation', val_rows)]:
        path = Path(__file__).parent / 'training_data' / (split + '.jsonl')
        path.parent.mkdir(exist_ok=True)
        with path.open('w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'Wrote {len(train_rows)} training examples: {dict(train_counts)}')
    print(f'Wrote {len(val_rows)} validation examples: {dict(val_counts)}')
